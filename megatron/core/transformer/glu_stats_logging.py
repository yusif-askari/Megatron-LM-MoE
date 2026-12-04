# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Per-layer MXFP4 block statistics of the GLU activations (--glu-stats-log-interval).

For a gated MLP the fc1 output is split into the gate input z2 and the value z1, and

    h = f(z2) * z1        (the input of fc2, f = config.activation_func, or the learnable
                          --exp-gate gate with the coefficients of the token's expert)
    dz2 = dL/dz2          (the gate half of the fc1 output gradient)

Both are what an MXFP4 recipe quantizes. h is the fc2 forward operand, dz2 the gate half of
the fc1 dgrad operand. MXFP4 splits each row into blocks of 32 consecutive hidden units and
stores every block as FP4 (E2M1) values times one power-of-two scale 2^e. On sampled steps
this module measures, for h and dz2 of every MLP:

  rms                   sqrt(sum x^2 / number of elements)
  blk32_kurtosis        mean over blocks of  kappa = mean(x^4) / mean(x^2)^2  of each 32-value
                        block. Moments are about 0 (not the block mean) because the FP4 scale
                        is set by the block absmax. 1 <= kappa <= 32; a Gaussian block gives
                        about 2.8; one non-zero value in a block gives 32. All-zero blocks are
                        skipped.
  blk32_frac_kurt_gtK   fraction of blocks with kappa > K, K in KURTOSIS_THRESHOLDS
  blk32_frac_maxmed_gtR fraction of blocks with max|x| / median|x| > R, R in
                        MAX_OVER_MEDIAN_THRESHOLDS (median = mean of the 16th and 17th smallest
                        |x|). Round-to-nearest flushes |x| <= T to 0 with T between max/28
                        and max/14 (it depends on where the scaled block max falls in [3.5, 7)),
                        so above R = 28 the block's median element is always flushed, and above
                        R = 16 it is flushed at least when the scaled block max is at most 4.
  mxfp4alto_rn_flush    share of non-zero elements that round-to-nearest (RN) sends to 0
  mxfp4alto_rn_relerr   sqrt( sum (Q_RN(x) - x)^2 / sum x^2 )
  mxfp4alto_sr_zero_prob  mean probability that stochastic rounding (SR) sends a non-zero
                        element to 0
  mxfp4alto_sr_relerr   sqrt( E[sum (Q_SR(x) - x)^2] / sum x^2 )

and, from the slope s = f'(z2) (which multiplies the gradient on its way to dz2):

  deadzone_fp4blk_rn    share of non-zero slopes that RN would flush to 0, each 32-value block
                        quantized with its own scale (the dgrad block layout of dz2)
  deadzone_fp4blk_sr    mean probability that SR sends a non-zero slope to 0
  deadzone_ref_slope_blkmax     mean over blocks of the largest |s| in the block
  deadzone_ref_frac_blkmax_gt1  fraction of blocks whose largest |s| is above 1

The scale follows AMD's ALTO recipe ("alto"), e = floor(log2 amax) - 2, plus 1 when the
significand of amax is >= 1.75. The block maximum then scales to amax / 2^e in [3.5, 7), and
scaled values above 6 clamp to 6. amax is read in the tensor's own dtype. RN rounds half to even on the E2M1 grid
{0, 0.5, 1, 1.5, 2, 3, 4, 6}; SR picks one of the two neighbouring grid points with
probabilities that make it unbiased. SR quantities are exact expectations, no sampling.

How the statistics are pooled. Every quantity above is a ratio of sums (e.g. relerr pools
sum (Q(x) - x)^2 and sum x^2 separately). The sums are accumulated over microbatches and all
ranks, so the result is that of one tensor holding every token of the step, not an average
of per-microbatch values. TP / EP / DP / CP ranks hold disjoint elements and add up; pipeline
stages contribute only the layers they own.

What is measured where. The fc1 output is read on the side (no_grad), so training numerics
are unchanged and the fused activation kernels keep running. h is recomputed as
f(z2) * (z1 + glu_linear_offset) after the optional activation_func_clamp_value clamp, in
the training dtype, before the routed experts' router-probability multiply. That multiply
scales a whole token row by one number, which leaves blk32_kurtosis unchanged and changes the
MXFP4 statistics only through the power-of-two rounding of the scale. dz2 comes from a
gradient hook on the fc1 output. For the learnable --exp-gate gates (pglu family,
megatron/core/exp_gates.py) h and the slope are computed in fp32 from the coefficients of each
row's expert and h is rounded once to the training dtype, as in their training path. The other
learnable gates (pnglu, gxpr, ...) and use_te_activation_func are not covered. With --fp8 /
--fp4 the zero padding rows of the grouped experts are included; they add no h or dz2 elements
but count in the dead-zone fractions.

Recording only happens inside the scheduled forward step (wrap_forward_step), so activation
recomputation is not counted twice. A checkpointed MLP records h and the slope in its first
(no_grad) forward and registers the dz2 hook in its recomputation. MTP layers are skipped.
"""

import math
from contextlib import contextmanager
from functools import partial, wraps
from typing import Callable, Dict, Iterator, Optional

import torch

BLOCK = 32
KURTOSIS_THRESHOLDS = (8.0, 16.0)
MAX_OVER_MEDIAN_THRESHOLDS = (16.0, 28.0)
SITES = ("routed", "shared", "dense")
# Gates whose GLU path does not apply config.activation_func to z2 (learnable coefficients).
_LEARNABLE_GLU_FLAGS = ("pnglu", "pn3glu", "gxpr", "gxpry", "gxprv2", "gxr2", "xr2glu", "xssglu")
_E8M0_MIN = -126.0  # ALTO clamps the scale exponent to >= -126
_E2M1_MAX = 6.0
# Rows per chunk are chosen so a chunk holds about 4 Mi elements, which bounds the fp32
# temporaries of one chunk to a few hundred MiB on sampled steps.
_CHUNK_ELEMENTS = 1 << 22

# Accumulated float64 sums per (site, layer). h and dz2 share one layout; the slope has its own.
_TENSOR_SUMS = (
    "count",
    "sumsq",
    "blocks",  # non-zero blocks
    "kurtosis_sum",
    *(f"kurtosis_gt{t:g}" for t in KURTOSIS_THRESHOLDS),
    *(f"maxmed_gt{t:g}" for t in MAX_OVER_MEDIAN_THRESHOLDS),
    "nonzero",
    "rn_flushed",
    "sr_zero_prob_sum",
    "rn_errsq",
    "sr_errsq",
)
_SLOPE_SUMS = (
    "nonzero",
    "rn_flushed",
    "sr_zero_prob_sum",
    "blocks",  # all blocks
    "block_max_sum",
    "block_max_gt1",
)
_GROUPS = {"h": _TENSOR_SUMS, "dz2": _TENSOR_SUMS, "slope": _SLOPE_SUMS}
_OFFSET = {}
_NUM_SUMS = 0
for _group, _names in _GROUPS.items():
    _OFFSET[_group] = _NUM_SUMS
    _NUM_SUMS += len(_names)

_active = False
_in_forward = False
_acc: Dict[tuple, torch.Tensor] = {}


# ---- step lifecycle (same contract as activation_norm_logging) ------------------------------
def should_log(step: int, interval: int = 0) -> bool:
    """Sample completed-step numbers, with zero disabling the statistics."""
    if interval < 0:
        raise ValueError("glu-stats-log-interval must be nonnegative")
    return interval > 0 and step > 0 and step % interval == 0


def set_active(active: bool) -> None:
    """Start a sampled step, or release any stale statistics."""
    global _active, _in_forward
    _active = bool(active)
    _in_forward = False
    _acc.clear()


def is_active() -> bool:
    return _active


def reset_attempt() -> None:
    """Discard observations from a rejected forward/backward attempt."""
    _acc.clear()


@contextmanager
def forward_scope() -> Iterator[None]:
    """Enable forward observations only while executing a scheduled model forward."""
    global _in_forward
    previous = _in_forward
    _in_forward = _active
    try:
        yield
    finally:
        _in_forward = previous


def wrap_forward_step(forward_step: Callable) -> Callable:
    """Wrap the schedule's callback, preserving optional checkpoint arguments."""

    @wraps(forward_step)
    def wrapped(*args, **kwargs):
        with forward_scope():
            return forward_step(*args, **kwargs)

    return wrapped


def assign_layer(module: torch.nn.Module, layer: int) -> None:
    """Give every MLP inside ``module`` (dense MLP, shared expert, routed experts) the
    zero-based decoder layer index its statistics are logged under. Called once by
    TransformerLayer for decoder layers; MLPs without an index record nothing."""
    for m in module.modules():
        if hasattr(m, "glu_stats_site"):
            m.glu_stats_layer = layer


# ---- recording ------------------------------------------------------------------------------
def observe_fc1(module: torch.nn.Module, fc1_output: torch.Tensor,
                bias: Optional[torch.Tensor] = None, tokens_per_expert=None) -> None:
    """Called by MLP / TEGroupedMLP right after fc1 on sampled steps. ``fc1_output`` is
    [..., 2F] = [z2 | z1] (gate half first, as in the GLU paths); ``bias`` is the separate fc1
    bias, if any; ``tokens_per_expert`` gives the expert of each row for a learnable gate with
    several local experts. Records h and the slope f'(z2) now and dz2 when the gradient
    arrives."""
    layer = getattr(module, "glu_stats_layer", None)
    if not _active or layer is None or not _is_supported(module):
        return
    key = (module.glu_stats_site, layer)
    if _in_forward:
        _record_forward(key, module, fc1_output, bias, tokens_per_expert)
    if fc1_output.requires_grad:
        fc1_output.register_hook(partial(_record_dz2, key))


def _is_supported(module) -> bool:
    config = module.config
    if not config.gated_linear_unit or config.use_te_activation_func:
        return False
    if getattr(config, "exp_learnable_gate", None) is not None:
        return getattr(module, "exp_gate", None) is not None
    return not any(getattr(config, flag, False) for flag in _LEARNABLE_GLU_FLAGS)


def _rows_per_chunk(width: int) -> int:
    return max(1, _CHUNK_ELEMENTS // max(width, 1))


@torch.no_grad()
def _record_forward(key: tuple, module, fc1_output: torch.Tensor,
                    bias: Optional[torch.Tensor], tokens_per_expert) -> None:
    config = module.config
    y = fc1_output.detach()
    if bias is not None:
        y = y + bias.detach()
    y = y.reshape(-1, y.shape[-1])
    half = y.shape[-1] // 2
    rows = _rows_per_chunk(y.shape[-1])
    gate = getattr(module, "exp_gate", None) if getattr(config, "exp_learnable_gate", None) else None
    if gate is not None:
        expert_ids = None
        if gate.num_local_experts > 1:
            counts = torch.as_tensor(gate._counts(y.shape[0], tokens_per_expert), device=y.device)
            experts = torch.arange(len(counts), device=y.device)
            expert_ids = torch.repeat_interleave(experts, counts, output_size=y.shape[0])
        for start in range(0, y.shape[0], rows):
            z2, z1 = y[start:start + rows, :half], y[start:start + rows, half:]
            ids = None if expert_ids is None else expert_ids[start:start + rows]
            g, slope = learnable_gate_and_slope(gate, z2.float(), ids)
            _add(key, "h", tensor_sums((g * z1.float()).to(y.dtype)))
            _add(key, "slope", slope_block_sums(slope))
        return
    clamp = config.activation_func_clamp_value
    for chunk in y.split(rows):
        z2, z1 = chunk[:, :half], chunk[:, half:]
        if clamp is not None:
            z2 = z2.clamp(min=None, max=clamp)
            z1 = z1.clamp(min=-clamp, max=clamp)
        h = config.activation_func(z2) * (z1 + config.glu_linear_offset)
        _add(key, "h", tensor_sums(h))
        _add(key, "slope", slope_sums(z2, config.activation_func))


def learnable_gate_and_slope(gate, x: torch.Tensor, expert_ids: Optional[torch.Tensor] = None):
    """g(x) and g'(x), both fp32, of a learnable --exp-gate gate (pglu family of
    megatron/core/exp_gates.py) for fp32 gate inputs x [N, F]. Row i uses the coefficients of
    expert ``expert_ids[i]`` (None for a gate with one coefficient set). The slope is the analytic
    one of the gate's backward, g'(x) = K (1 + w)^-p on the side of b where 0 lies and
    (1 + w)^-p on the other, plus the slope shift c if the gate has one; it is 1 at x = b."""
    from megatron.core import exp_gates

    def per_row(table):
        return table if expert_ids is None else table[expert_ids]

    if isinstance(gate, exp_gates.ExpPGLUSplit):
        cr = per_row(exp_gates.spglu_coefficients(gate.raw_p_l, gate.raw_p_r, gate.b))
        g, same, w, _, _, em1, _ = exp_gates._spglu_eval(x, cr)
        k, c = cr[..., 7:8], None
    else:
        raw_p, p_fixed, c = gate._gate_args()
        cr = per_row(exp_gates._coefficient_table(raw_p, gate.b, p_fixed))
        g, same, _, w, _, _, em1, _ = exp_gates._pglu_eval(x, cr)
        k = cr[..., 6:7]
    tail = (em1 + 1.0) / (1.0 + w)  # (1 + w)^-p = exp((1 - p) ln(1 + w)) / (1 + w)
    slope = torch.where(same, k * tail, tail)
    if c is not None:
        cc = per_row(c.float().unsqueeze(-1))
        g, slope = g + cc * x, slope + cc
    return g, slope


@torch.no_grad()
def _record_dz2(key: tuple, grad: torch.Tensor) -> None:
    if not _active:
        return
    g = grad.reshape(-1, grad.shape[-1])
    half = g.shape[-1] // 2
    for chunk in g.split(_rows_per_chunk(g.shape[-1])):
        _add(key, "dz2", tensor_sums(chunk[:, :half]))


def _add(key: tuple, group: str, sums: torch.Tensor) -> None:
    acc = _acc.get(key)
    if acc is None:
        acc = _acc[key] = torch.zeros(_NUM_SUMS, dtype=torch.float64, device=sums.device)
    start = _OFFSET[group]
    acc[start:start + sums.numel()] += sums


# ---- MXFP4 block arithmetic -----------------------------------------------------------------
def _blocks(x: torch.Tensor) -> torch.Tensor:
    """[..., D] -> [..., ceil(D/32), 32], zero-padding the last block."""
    pad = (-x.shape[-1]) % BLOCK
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    return x.reshape(*x.shape[:-1], -1, BLOCK)


def alto_scale_exponent(amax: torch.Tensor) -> torch.Tensor:
    """Exponent e (float32) of the ALTO block scale 2^e for block maxima ``amax`` in bf16 or
    fp32: floor(log2 amax) - 2, plus 1 when the significand of amax is >= 1.75. Read from the
    bits (adding 0.25 to the significand carries into the exponent exactly when it is >= 1.75),
    so zero and subnormal amax land on the clamp at -126."""
    if amax.dtype == torch.bfloat16:
        bits = amax.view(torch.int16).to(torch.int32) & 0x7FFF
        e = (((bits + (1 << 5)) & (0x1FF << 7)) >> 7) - 127 - 2
    else:
        bits = amax.float().view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        e = (((bits + (1 << 21)) & (0x1FF << 23)) >> 23) - 127 - 2
    return e.float().clamp(min=_E8M0_MIN)


def e2m1_rounding(y: torch.Tensor):
    """Rounding of block-scaled values y = x / 2^e onto E2M1, per element. Values clamp at 6.
    Returns (nonzero, rn_flush, sr_zero_prob, rn_err2, sr_err2), defined per element as
      rn_flush      RN sends a non-zero value to 0 (|y| <= 0.25; the tie goes to the even code 0)
      sr_zero_prob  probability that SR sends it to 0: 1 - |y| / 0.5 for |y| < 0.5, else 0
      rn_err2       RN squared error
      sr_err2       SR expected squared error (lo, hi = neighbouring grid points):
                    (|y| - lo)(hi - |y|), plus the clamp error above 6
    Errors are in units of the block scale (multiply by 4^e)."""
    a = y.abs()
    nonzero = a > 0
    ac = a.clamp(max=_E2M1_MAX)
    step = torch.where(ac < 2, 0.5, torch.where(ac < 4, 1.0, 2.0))  # grid spacing
    lo = torch.floor(ac / step) * step
    rn = torch.round(ac / step) * step  # half to even = the even E2M1 code
    rn_err2 = (rn - a) ** 2
    sr_err2 = (ac - lo) * (lo + step - ac) + (a - ac) ** 2
    rn_flush = nonzero & (ac <= 0.25)
    sr_zero_prob = torch.where(nonzero & (ac < 0.5), 1.0 - 2.0 * ac, torch.zeros_like(ac))
    return nonzero, rn_flush, sr_zero_prob, rn_err2, sr_err2


def _sum(t: torch.Tensor) -> torch.Tensor:
    return t.sum(dtype=torch.float64)


def tensor_sums(x: torch.Tensor) -> torch.Tensor:
    """The _TENSOR_SUMS of x [..., D] (training dtype), blocked along D, as float64 [len]."""
    xb = _blocks(x.reshape(-1, x.shape[-1]))
    amax = xb.abs().amax(-1, keepdim=True)  # read in x's dtype, as the MXFP4 scale is
    xf = xb.float()
    live = amax.squeeze(-1) > 0

    # per-block kurtosis on x / amax, so tiny gradients do not underflow in x^4
    y = (xf / amax.float().clamp(min=1e-30))[live]
    y2 = y * y
    m2, m4 = y2.mean(-1), (y2 * y2).mean(-1)
    kappa = m4 / (m2 * m2)

    # per-block max|x| / median|x|; a zero median counts as above every threshold
    s = xf.abs()[live].sort(-1).values
    med = 0.5 * (s[:, BLOCK // 2 - 1] + s[:, BLOCK // 2])
    ratio = torch.where(med > 0, s[:, -1] / med.clamp(min=1e-38), torch.full_like(med, math.inf))

    # MXFP4 with the ALTO scale
    e = alto_scale_exponent(amax)
    scale2 = torch.exp2(2.0 * e)
    nonzero, rn_flush, sr_zero_prob, rn_err2, sr_err2 = e2m1_rounding(xf * torch.exp2(-e))

    return torch.stack([
        torch.tensor(float(x.numel()), dtype=torch.float64, device=x.device),
        _sum(xf * xf),
        _sum(live),
        _sum(kappa),
        *(_sum(kappa > t) for t in KURTOSIS_THRESHOLDS),
        *(_sum(ratio > t) for t in MAX_OVER_MEDIAN_THRESHOLDS),
        _sum(nonzero),
        _sum(rn_flush),
        _sum(sr_zero_prob),
        _sum(rn_err2 * scale2),
        _sum(sr_err2 * scale2),
    ])


def slope_sums(z2: torch.Tensor, activation_func: Callable) -> torch.Tensor:
    """The _SLOPE_SUMS of the slope f'(z2), computed in fp32 by autograd, as float64 [len]."""
    with torch.enable_grad():
        z = z2.detach().float().requires_grad_(True)
        (slope,) = torch.autograd.grad(activation_func(z).sum(), z)
    return slope_block_sums(slope)


def slope_block_sums(slope: torch.Tensor) -> torch.Tensor:
    """The _SLOPE_SUMS of fp32 slopes [..., F], as float64 [len]."""
    sb = _blocks(slope.reshape(-1, slope.shape[-1]))
    block_max = sb.abs().amax(-1)
    e = alto_scale_exponent(block_max.unsqueeze(-1))
    nonzero, rn_flush, sr_zero_prob, _, _ = e2m1_rounding(sb * torch.exp2(-e))
    return torch.stack([
        _sum(nonzero),
        _sum(rn_flush),
        _sum(sr_zero_prob),
        torch.tensor(float(block_max.numel()), dtype=torch.float64, device=slope.device),
        _sum(block_max),
        _sum(block_max > 1),
    ])


# ---- reduction ------------------------------------------------------------------------------
@torch.no_grad()
def collect(num_layers: int, device: torch.device) -> Dict[str, float]:
    """Pool the sums across all ranks and turn them into per-layer metrics
    glu_stats/<site>/<metric>_layer_<i> (i = zero-based decoder layer). Call on every rank."""
    global _active, _in_forward
    _active = _in_forward = False
    totals = torch.zeros((num_layers, len(SITES), _NUM_SUMS), device=device, dtype=torch.float64)
    for (site, layer), acc in _acc.items():
        if 0 <= layer < num_layers:
            totals[layer, SITES.index(site)] = acc
    _acc.clear()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    totals = totals.cpu()
    stats = {}
    for layer in range(num_layers):
        for index, site in enumerate(SITES):
            for name, value in metrics(totals[layer, index].tolist()).items():
                stats[f"glu_stats/{site}/{name}_layer_{layer}"] = value
    return stats


def metrics(sums) -> Dict[str, float]:
    """Metrics of one (site, layer) from its pooled sums (a list of _NUM_SUMS floats)."""
    out = {}
    for tensor in ("h", "dz2"):
        s = dict(zip(_TENSOR_SUMS, sums[_OFFSET[tensor]:_OFFSET[tensor] + len(_TENSOR_SUMS)]))
        if s["count"] <= 0:
            continue
        out[f"{tensor}_rms"] = math.sqrt(s["sumsq"] / s["count"])
        if s["blocks"] > 0:
            out[f"{tensor}_blk32_kurtosis"] = s["kurtosis_sum"] / s["blocks"]
            for t in KURTOSIS_THRESHOLDS:
                out[f"{tensor}_blk32_frac_kurt_gt{t:g}"] = s[f"kurtosis_gt{t:g}"] / s["blocks"]
            for t in MAX_OVER_MEDIAN_THRESHOLDS:
                out[f"{tensor}_blk32_frac_maxmed_gt{t:g}"] = s[f"maxmed_gt{t:g}"] / s["blocks"]
        if s["nonzero"] > 0:
            out[f"{tensor}_mxfp4alto_rn_flush"] = s["rn_flushed"] / s["nonzero"]
            out[f"{tensor}_mxfp4alto_sr_zero_prob"] = s["sr_zero_prob_sum"] / s["nonzero"]
        if s["sumsq"] > 0:
            out[f"{tensor}_mxfp4alto_rn_relerr"] = math.sqrt(s["rn_errsq"] / s["sumsq"])
            out[f"{tensor}_mxfp4alto_sr_relerr"] = math.sqrt(s["sr_errsq"] / s["sumsq"])
    s = dict(zip(_SLOPE_SUMS, sums[_OFFSET["slope"]:_OFFSET["slope"] + len(_SLOPE_SUMS)]))
    if s["nonzero"] > 0:
        out["deadzone_fp4blk_rn"] = s["rn_flushed"] / s["nonzero"]
        out["deadzone_fp4blk_sr"] = s["sr_zero_prob_sum"] / s["nonzero"]
    if s["blocks"] > 0:
        out["deadzone_ref_slope_blkmax"] = s["block_max_sum"] / s["blocks"]
        out["deadzone_ref_frac_blkmax_gt1"] = s["block_max_gt1"] / s["blocks"]
    return out
