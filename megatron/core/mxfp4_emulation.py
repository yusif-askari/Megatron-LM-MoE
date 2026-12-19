"""Emulated MXFP4 GEMMs for GPUs without FP4 tensor cores (GH200).

Each GEMM operand is quantized to OCP MXFP4 (blocks of 32 along the contraction dim, one
power-of-two e8m0 scale per block, e2m1 elements, round-to-nearest-even, saturating at 6)
and dequantized back to bf16. The product is then a plain bf16 GEMM with fp32 accumulation.
Every e2m1 value times a power-of-two scale is exact in bf16, so the result is what an
MXFP4 tensor-core GEMM computes; only the speed is not.

Every GEMM quantizes along its own contraction dim, as on hardware (and as in ALTO's
``mxfp4_base`` recipe, which has no 2-D blocks, Hadamard transform or stochastic rounding):
    fprop  y  = x  · Wᵀ   x along K,  W along K
    dgrad  dx = dy · W    dy along N, W along N
    wgrad  dW = dyᵀ · x   dy and x along the tokens of each expert (each expert's segment
                          zero-padded to a multiple of 32, as an aligned grouped GEMM would)

Recipes (``--mxfp4-recipe``):
    plain  the above, round-to-nearest everywhere (ALTO's ``mxfp4_base``).
    alto   ALTO's training recipe (``lpt_recipe``: use_2dblock_w, use_hadamard, use_sr_grad):
             fprop  Q(x) along K  ·  Q2D(W)ᵀ, W in 32x32 tiles
             dgrad  Q_sr(dy) along N  ·  Q2D(W)   (the same tiled weight, no re-quantization)
             wgrad  Q_sr(H·dy)ᵀ  ·  Q(H·x), along tokens, H a random orthonormal 32x32
                    Hadamard applied to every 32-token block, redrawn every optimizer step
           (Q_sr: stochastic rounding, unbiased). (H·dy)ᵀ(H·x) = dyᵀ·x, so the rotation only
           spreads outliers across a block before quantizing.

Scopes (``--mxfp4-emulate``):
    experts     the routed experts' fc1/fc2 (TEGroupedMLP)
    all_linear  every TE linear inside the decoder blocks as well: attention / KDA projections,
                dense and shared-expert MLPs, MoE latent projections, with their fused input
                norm computed in fp32 first. Embedding, output layer and router stay bf16 (they
                are not TE linears), as do norms, softmax and attention / KDA internals.

Layers kept in bf16 (env MXFP4_BF16_LAYERS, e.g. "10" or "1,10", 1-based, empty by default, needs
all_linear). The MLP linears of these decoder layers (routed experts, shared expert, dense MLP) run
their own bf16 GEMMs, forward and backward, and get no row correction.

Row correction (env MXFP4_ROW_CORR=1, off by default). The straight-through estimator treats each
rounding error n = Q(v) - v as a constant. Along the direction of a whole row v of a GEMM operand (one
token's activation, or one weight row) the backward then reports the slope v·g, while a block-scaled
quantizer, which scales with its input, has the slope Q(v)·g = v·g + n·g. The missing n·g is positive
on average and pushes every scale that can grow a quantized operand to grow (toy-models/
mxfp4-norm-growth/MXFP4_GROWTH_AND_ROW_CORRECTION.md in the research repo). With the correction on
    dx_t <- dx_t + x_t (n_t·dx_t) / ||x_t||²     per token row of the GEMM input, n = Q_K(x) - x
    dW_j <- dW_j + W_j (m_j·dW_j) / ||W_j||²     per weight row, m = forward-quantized W - W
Only the component of each row's gradient along that row changes. By default the wgrad GEMM keeps the
bf16 x, and then the m form gives weight row j the slope sum_t dY_tj (x~_t·Q(W)_j), x~ the wgrad's token-axis
rounding of x, instead of the true sum_t dY_tj (Q_K(x_t)·Q(W)_j) = sum_t dY_tj Y_tj. With
MXFP4_ROW_CORR_WGRAD_QX=1 the wgrad of every corrected weight takes Q_K(x), the operand the forward
multiplied, in place of x (the Hadamard rotation and token-axis rounding then act on Q_K(x)), so the slope
is right up to that second rounding. Where the work happens:
  - dx of an fc2 (input h = SwiGLU output): inside the SwiGLU backward (fused_bias_swiglu), which
    already reads the fc1 output z (and the router probabilities p of a routed expert) and recomputes
    h = p·SiLU(z_g)·z_u; Q_K(h), the two row sums and the axpy are added in the same compiled kernel,
    so no extra memory pass. Handshake: the activation's forward offers its output
    (offer_act_output); the fc2 that consumes that tensor switches its own dx correction off and
    tells the activation to do it. Any other activation, or an unfused path (--log-glu-stats steps),
    leaves the correction in the fc2 backward.
  - dx of a routed fc1: the 8 copies of a token are the same latent vector x_t, so the sum over copies
    of the corrected gradients is the corrected sum, dx_t + x_t (n_t·dx_t)/||x_t||² with dx_t the
    summed gradient. It is applied once per token at the latent projection's output
    (latent_corr_point, called by MoELayer.preprocess), 1/topk of the rows of the per-copy version.
  - dx elsewhere: one compiled kernel per GEMM that reads x and dx, recomputes Q_K(x) in registers and
    writes the corrected dx (Q_K(x) is never stored). It is skipped where it is exactly a no-op: an fc1 whose
    input is the output of an RMSNorm / LayerNorm whose weight is frozen (NORM_FREEZE) and uniform.
    That norm's backward removes the component along its output from the gradient, which is the only
    component the correction changes (the dense MLP's fused norm and the pre-MLP norm in front of
    the shared expert).
  - dW: the correction is linear in dW and W is fixed within a step, so it is applied once per
    optimizer step to the reduced gradient (apply_weight_row_corr, called by train_step after
    forward_backward_func) instead of once per micro-batch, using the step's cached Q(W).

Scale rules (``--mxfp4-scale-rule``):
    floor  OCP spec / tensorcast default: e = floor(log2 amax) - 2. The block max lands in
           [4, 8)·s and is clipped to 6·s whenever it is above 6·s (~42% of blocks).
    none   no quantization at all: the emulated GEMM path in plain bf16, to check that the
           plumbing (patching, norms, main_grad, weight cache) reproduces the bf16 run.
    alto   ALTO ``blockscale_selection="default"`` (AMD-AGI/ALTO rad/lpt,
           alto/kernels/fp4/mxfp4/mxfp_quantization.py::_calculate_scales): the same, but
           e + 1 when amax/s >= 7. Implemented bit for bit: amax in the operand dtype, +0.25 on
           its significand, keep the carried exponent. Matches ALTO's Triton kernel exactly on
           fp32 input (mxfp4-scale-selection/test_alto_kernel_gh200.py).
"""
import itertools
import math
import os
import re
import sys

import torch

BLOCK = 32
RULES = ("floor", "alto", "none")   # "none": no quantization, to check the plumbing
_E8M0_MIN = -126            # ALTO clamps the biased scale to >= 1


def scale_exponent(amax: torch.Tensor, rule: str) -> torch.Tensor:
    """Unbiased exponent e of the block scale 2^e, as float32. ``amax`` keeps the operand dtype."""
    # Both rules read the exponent field of amax directly. floor(log2 amax) is the biased exponent
    # - 127 for normal numbers; zero and subnormal amax have field 0 and land on the clamp below
    # (scale 2^-126, the block quantizes to ~0). Do not use torch.frexp here: on CUDA it returns
    # a garbage exponent for subnormal and inf amax, which gave a scale of 2^huge = inf and a
    # whole block of 0 * inf = NaN.
    if rule not in ("floor", "alto"):
        raise ValueError(f"unknown MXFP4 scale rule {rule!r}, expected one of {RULES}")
    if amax.dtype == torch.bfloat16:
        bits = amax.view(torch.int16).to(torch.int32) & 0x7FFF
        carry = (1 << 5) if rule == "alto" else 0          # alto: +0.25 on the significand
        e = (((bits + carry) & (0x1FF << 7)) >> 7) - 127 - 2
    else:
        bits = amax.float().view(torch.int32).to(torch.int64) & 0x7FFFFFFF
        carry = (1 << 21) if rule == "alto" else 0
        e = (((bits + carry) & (0x1FF << 23)) >> 23) - 127 - 2
    e = e.float()
    return e.clamp(min=_E8M0_MIN)


def _round_e2m1(a: torch.Tensor, sr: bool) -> torch.Tensor:
    """|y| clamped to [0, 6] onto the e2m1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}: round-to-nearest-
    even, or (sr) stochastic rounding between the two neighbours, which is unbiased."""
    big = a >= 4
    small = a < 2
    inv_step = torch.where(small, 2.0, torch.where(big, 0.5, 1.0))        # 1 / grid spacing
    step = torch.where(small, 0.5, torch.where(big, 2.0, 1.0))
    t = a * inv_step                                   # powers of two: exact
    if sr:
        lo = torch.floor(t)
        r = lo + (torch.rand_like(t) < (t - lo)).to(t.dtype)
    else:
        r = torch.round(t)                             # half to even (= even e2m1 code)
    return (r * step).clamp(max=6.0)


def _qdq_dim(x: torch.Tensor, rule: str, dim: int, sr: bool) -> torch.Tensor:
    """Quantize-dequantize in blocks of 32 along ``dim`` (a multiple of 32), keeping x's layout:
    the dim is split into (n/32, 32) and the block max taken over the 32-axis, so no transpose
    copy is needed for the dgrad/wgrad axes. Returns x's dtype."""
    xb = x.unflatten(dim, (x.shape[dim] // BLOCK, BLOCK))
    amax = xb.abs().amax(dim + 1, keepdim=True)
    e = scale_exponent(amax, rule)
    # every divisor is a power of two, so multiplying by its exact reciprocal is bit-identical
    y = xb.float() * torch.exp2(-e)
    q = torch.copysign(_round_e2m1(y.abs().clamp(max=6.0), sr), y)
    return (q * torch.exp2(e)).to(x.dtype).flatten(dim, dim + 1)


def _qdq_tile(x: torch.Tensor, rule: str) -> torch.Tensor:
    """Quantize-dequantize in 32x32 tiles over the last two dims (both multiples of 32), round-
    to-nearest. ALTO's 2-D weight blocks: one scale per tile, so the same quantized weight
    serves the forward (contraction over K) and the dgrad (contraction over N)."""
    n, k = x.shape[-2], x.shape[-1]
    xb = x.unflatten(-1, (k // BLOCK, BLOCK)).unflatten(-3, (n // BLOCK, BLOCK))
    amax = xb.abs().amax(dim=(-3, -1), keepdim=True)              # [..., n/32, 1, k/32, 1]
    e = scale_exponent(amax, rule)
    y = xb.float() * torch.exp2(-e)
    q = torch.copysign(_round_e2m1(y.abs().clamp(max=6.0), False), y)
    return (q * torch.exp2(e)).to(x.dtype).flatten(-2, -1).flatten(-3, -2)


_COMPILED = {}
_FORCE_RNE = False      # tests only: replace stochastic rounding by round-to-nearest
_RULE_OVERRIDE = None    # debug (scale_probe): "none" switches quantization off everywhere
# debug: MXFP4_PASS_ONLY=fwd quantizes only the forward GEMMs (dgrad/wgrad in bf16), =bwd only
# the dgrad and wgrad GEMMs (forward in bf16). Unset: both (normal).
_PASS_ONLY = os.environ.get("MXFP4_PASS_ONLY") or None
assert _PASS_ONLY in (None, "fwd", "bwd"), f"MXFP4_PASS_ONLY={_PASS_ONLY!r}: use fwd or bwd"


_ROW_CORR = os.environ.get("MXFP4_ROW_CORR", "0") == "1"

# Post-training quantization of weights only: MXFP4_FWD_X=0 keeps the input x of every forward GEMM in bf16, so
# the forward computes x · Q(W)ᵀ. Default 1, x quantized as well (the training forward).
_FWD_X = os.environ.get("MXFP4_FWD_X", "1") == "1"
assert os.environ.get("MXFP4_FWD_X", "1") in ("0", "1"), "MXFP4_FWD_X: use 0 or 1"

# Decoder layers (1-based) whose MLP linears stay in bf16, see the module docstring.
BF16_LAYERS = frozenset(int(k) for k in os.environ.get("MXFP4_BF16_LAYERS", "").split(",") if k.strip())
_BF16_MODULES = set()    # id(module) of those linears, filled by apply_to_model


def is_bf16_module(module) -> bool:
    """True for a routed-expert linear that apply_to_model left in bf16 (MXFP4_BF16_LAYERS)."""
    return id(module) in _BF16_MODULES
if _ROW_CORR:
    print("mxfp4_emulation: MXFP4_ROW_CORR=1, row correction of the STE gradient on", flush=True)
# MXFP4_ROW_CORR_WGRAD_QX=1: the wgrad of every weight that gets the row correction uses Q_K(x) (module docstring).
assert os.environ.get("MXFP4_ROW_CORR_WGRAD_QX", "0") in ("0", "1"), "MXFP4_ROW_CORR_WGRAD_QX: use 0 or 1"
_WGRAD_QX = os.environ.get("MXFP4_ROW_CORR_WGRAD_QX", "0") == "1"
if _WGRAD_QX and _ROW_CORR:
    print("mxfp4_emulation: MXFP4_ROW_CORR_WGRAD_QX=1, wgrad of the corrected weights from Q_K(x)", flush=True)
# debug, MXFP4_ROW_CORR_WGRAD_QX_CHECK=1: the forward keeps its Q_K(x) and the backward checks that the Q_K(x) it
# recomputes for the wgrad is bit-identical (counts per MLP site in _QX_CHECK, printed by apply_weight_row_corr).
_QX_CHECK_ON = os.environ.get("MXFP4_ROW_CORR_WGRAD_QX_CHECK", "0") == "1"
_QX_CHECK = {}           # (site, fc1/fc2) -> [GEMMs checked, bit-identical]


def _pass_rule(rule: str, which: str) -> str:
    """The scale rule for the GEMMs of pass ``which`` ("fwd"/"bwd"): "none" if MXFP4_PASS_ONLY
    excludes that pass."""
    return rule if _PASS_ONLY in (None, which) else "none"


def _compiled(fn, exact_casts=False):
    """torch.compile'd version of fn (eager if inductor is unavailable). ``exact_casts``: keep every
    downcast-upcast round trip (inductor otherwise drops them and computes on the unrounded value)."""
    if fn not in _COMPILED:
        # One compiled graph per variant (rank, axis, rule, sr, ragged or not): a full model
        # needs a few dozen. Past dynamo's default limit of 8 the rest would silently run eager
        # (several times slower), so raise it once; each variant still compiles only once.
        import torch._dynamo as _dynamo  # "import torch._dynamo" would make torch a local name

        cfg = _dynamo.config
        for name, floor in (("recompile_limit", 256), ("cache_size_limit", 256),
                            ("accumulated_recompile_limit", 4096),
                            ("accumulated_cache_size_limit", 4096)):
            if hasattr(cfg, name):
                setattr(cfg, name, max(getattr(cfg, name), floor))
        try:
            opts = {"emulate_precision_casts": True} if exact_casts else None
            _COMPILED[fn] = torch.compile(fn, dynamic=True, options=opts)
        except Exception:  # noqa: BLE001  (no inductor: fall back to eager)
            _COMPILED[fn] = fn
    return _COMPILED[fn]


def qdq(x: torch.Tensor, rule: str, dim: int = -1, sr: bool = False) -> torch.Tensor:
    """MXFP4 quantize-dequantize of ``x`` in blocks of 32 along ``dim``; ``sr``: stochastic
    rounding. A ragged last block is zero-padded (a zero never raises the block max; hardware
    pads too)."""
    if _RULE_OVERRIDE is not None:
        rule = _RULE_OVERRIDE
    if rule == "none":          # plumbing check: the emulated path with quantization switched off
        return x
    sr = sr and not _FORCE_RNE
    dim = dim % x.ndim
    n = x.shape[dim]
    pad = (-n) % BLOCK
    if pad:
        widths = [0, 0] * (x.ndim - 1 - dim) + [0, pad]
        x = torch.nn.functional.pad(x, widths)
    # A plain, detached tensor: otherwise dynamo compiles separate versions for nn.Parameter
    # vs Tensor inputs and for requires_grad True/False (27 recompiles per rank in the 5B
    # smoke). Gradients never flow through qdq; the autograd Functions below own them.
    q = _compiled(_qdq_dim)(x.detach(), rule, dim, sr)
    return q.narrow(dim, 0, n) if pad else q


def qdq_tile(x: torch.Tensor, rule: str) -> torch.Tensor:
    """MXFP4 quantize-dequantize in 32x32 tiles over the last two dims (ragged edges padded)."""
    if _RULE_OVERRIDE is not None:
        rule = _RULE_OVERRIDE
    if rule == "none":
        return x
    n, k = x.shape[-2], x.shape[-1]
    pn, pk = (-n) % BLOCK, (-k) % BLOCK
    if pn or pk:
        x = torch.nn.functional.pad(x, (0, pk, 0, pn))
    q = _compiled(_qdq_tile)(x.detach(), rule)
    return q[..., :n, :k] if (pn or pk) else q


def _row_corr(v: torch.Tensor, qv: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """g + v (n·g)/||v||² over the last dim, n = qv - v, in fp32; returns g's dtype. A row with
    v = 0 is unchanged (n = 0 there too)."""
    vf, gf = v.float(), g.float()
    coef = ((qv.float() - vf) * gf).sum(-1, keepdim=True) / (vf * vf).sum(-1, keepdim=True).clamp_min(1e-30)
    return (gf + coef * vf).to(g.dtype)


def row_corr(v: torch.Tensor, qv: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Row correction of the gradient g of the GEMM operand v whose forward quantization is qv (see
    the module docstring), as one compiled row-reduction + elementwise kernel."""
    return _compiled(_row_corr)(v.detach(), qv.detach(), g)


def _row_corr_q(v: torch.Tensor, g: torch.Tensor, rule: str) -> torch.Tensor:
    """_row_corr with qv = Q_K(v) (round-to-nearest, as in the forward) computed inside the same
    kernel: reads v and g, writes the corrected g."""
    return _row_corr(v, _qdq_dim(v, rule, v.ndim - 1, False), g)


_TRITON = None


def _triton():
    """The Triton kernels (mxfp4_rowcorr_triton), or None if Triton is missing or
    MXFP4_ROW_CORR_TRITON=0 (then the torch.compile versions below run)."""
    global _TRITON
    if _TRITON is None:
        _TRITON = False
        if os.environ.get("MXFP4_ROW_CORR_TRITON", "1") == "1":
            try:
                from megatron.core import mxfp4_rowcorr_triton as tk

                _TRITON = tk
            except ImportError:
                pass
    return _TRITON or None


def row_corr_act(x: torch.Tensor, dx: torch.Tensor, rule: str) -> torch.Tensor:
    """Row correction of the input gradient dx of a GEMM whose forward used Q_K(x)."""
    tk = _triton()
    if tk is not None and x.shape[-1] % BLOCK == 0 and tk.supported(rule, x, dx):
        return tk.row_corr(x.detach(), dx, rule)
    if x.shape[-1] % BLOCK:
        return row_corr(x, qdq(x, rule, dim=-1), dx)
    return _compiled(_row_corr_q)(x.detach(), dx, rule)


# ---- dx correction fused into the producer of a GEMM input (module docstring) ---------------------
_ACT_RULE = None        # forward scale rule of the emulated GEMMs, set by apply_to_model
_OFFERS = {}            # storage pointer -> (weakref of the activation output, activation ctx)
_LATENT_POINT = False   # latent_corr_point was applied: routed fc1 GEMMs leave dx alone


def fused_corr_rule():
    """The scale rule for a fused dx correction, or None when MXFP4_ROW_CORR is off."""
    if not _ROW_CORR or _ACT_RULE is None or _RULE_OVERRIDE is not None:
        return None
    rule = _pass_rule(_ACT_RULE, "fwd")
    return None if rule == "none" else rule


def offer_act_output(out, ctx):
    """Activation forward: its output may be an fc2 input; ctx.rowcorr_rule is set by that fc2."""
    ctx.rowcorr_rule = None
    # no grad-mode test here: an autograd Function's forward always runs with grad off. The fc2 side
    # (_claim_offer) runs in the caller's grad mode and declines under no_grad (e.g. a checkpoint's
    # first pass), so its own correction then stays on.
    if fused_corr_rule() is not None:
        import weakref

        _OFFERS[out.untyped_storage().data_ptr()] = (weakref.ref(out), ctx)


def _claim_offer(x) -> bool:
    """fc2 forward: True if x is a live offered activation output; that activation then corrects."""
    if not _OFFERS:
        return False
    entry = _OFFERS.pop(x.untyped_storage().data_ptr(), None)
    if entry is None or entry[0]() is None or not torch.is_grad_enabled():
        return False
    entry[1].rowcorr_rule = fused_corr_rule()
    return True


def _swiglu_back_corr(g, y, rule):
    """SwiGLU backward with the row correction of g = dL/dh, h = SiLU(y_g)·y_u (the fc2 input,
    rounded to y's dtype as in the forward). One kernel: reads g and y, writes dy."""
    y1, y2 = torch.chunk(y.float(), 2, -1)
    s = torch.sigmoid(y1)
    h = (y1 * s * y2).to(y.dtype)
    g = _row_corr(h, _qdq_dim(h, rule, h.ndim - 1, False), g).float()
    return torch.cat((g * s * (1 + y1 * (1 - s)) * y2, g * y1 * s), -1).to(y.dtype)


def _wswiglu_back_corr(g, y, w, rule):
    """Weighted SwiGLU (h = p·SiLU(y_g)·y_u, p = router probability per row) backward with the row
    correction of g = dL/dh. Returns (dy, dp) as megatron's weighted_swiglu_back."""
    y1, y2 = torch.chunk(y.float(), 2, -1)
    s = torch.sigmoid(y1)
    a = y1 * s * y2
    h = (a * w).to(y.dtype)          # bit-identical to megatron's (compiled) weighted_swiglu output
    g = _row_corr(h, _qdq_dim(h, rule, h.ndim - 1, False), g).float()
    gw = g * w.float()
    dy = torch.cat((gw * s * (1 + y1 * (1 - s)) * y2, gw * y1 * s), -1).to(y.dtype)
    dp = (a * g).sum(-1, keepdim=True).to(w.dtype)
    return dy, dp


def swiglu_back_corr(g, y, rule):
    tk = _triton()
    if tk is not None and g.shape[-1] % BLOCK == 0 and tk.supported(rule, g, y):
        return tk.swiglu_back_corr(g, y, None, rule)[0]
    # exact_casts: Q_K must see h rounded to bf16, as the forward's fc2 input was
    return _compiled(_swiglu_back_corr, exact_casts=True)(g, y, rule)


def wswiglu_back_corr(g, y, w, rule):
    tk = _triton()
    if tk is not None and g.shape[-1] % BLOCK == 0 and tk.supported(rule, g, y) and w.is_cuda:
        return tk.swiglu_back_corr(g, y, w, rule)
    return _compiled(_wswiglu_back_corr, exact_casts=True)(g, y, w, rule)


class _LatentCorrPoint(torch.autograd.Function):
    """Identity; backward applies the row correction to the gradient summed over a token's copies."""

    @staticmethod
    def forward(ctx, x, rule):
        ctx.save_for_backward(x)
        ctx.rule = rule
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return row_corr_act(x, g.contiguous(), ctx.rule), None


def latent_corr_point(x):
    """MoELayer.preprocess, on the latent projection's output (the routed fc1 input before dispatch)."""
    global _LATENT_POINT
    rule = fused_corr_rule()
    if rule is None or not torch.is_grad_enabled() or x.shape[-1] % BLOCK:
        return x
    _LATENT_POINT = True
    return _LatentCorrPoint.apply(x, rule)


_WFAST_REPORTED = False
# Weights whose gradient gets the row correction once per step: id(first weight) ->
# (weights, forward scale rule, recipe, grouped). Filled by the backward, used by apply_weight_row_corr.
_WREG = {}


@torch.no_grad()
def apply_weight_row_corr():
    """MXFP4_ROW_CORR: dW_j <- dW_j + W_j (m_j·dW_j)/||W_j||² on every registered weight's gradient
    summed over the step's micro-batches (main_grad after the data-parallel reduction, or .grad
    outside DDP). Exact: the correction is linear in dW and W does not change within the step."""
    global _WFAST_REPORTED
    tk = _triton()
    n_fast = 0
    for key, (ws, rule, recipe, grouped) in _WREG.items():
        grads = [w.main_grad if getattr(w, "main_grad", None) is not None else w.grad for w in ws]
        if any(g is None for g in grads):
            continue
        if tk is not None and ws[0].is_cuda:
            # one in-place kernel: W and dW read where they lie (Megatron's buffers), Q(W) from the cache
            if not grouped:
                w = ws[0]
                tk.weight_row_corr(w.detach(), False, _weight_fwd(id(w), lambda: w, rule, recipe),
                                   grads[0], False)
                n_fast += 1
                continue
            wv, gv = tk.batched_view([w.detach() for w in ws]), tk.batched_view(grads)
            if gv is not None:
                W = wv[0] if wv is not None else torch.stack(ws)
                q = _weight_fwd(key, lambda: torch.stack(ws), rule, recipe)
                tk.weight_row_corr(W, wv is not None and wv[1], q, gv[0], gv[1])
                n_fast += 1
                continue
        if not grouped:
            w, g = ws[0], grads[0]
            g.copy_(row_corr(w, _weight_fwd(id(w), lambda: w, rule, recipe), g))
            continue
        W = torch.stack(ws)
        gc = row_corr(W, _weight_fwd(key, lambda: W, rule, recipe), torch.stack(grads))
        torch._foreach_copy_(grads, list(gc.unbind(0)))
    if _QX_CHECK and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        print("mxfp4_emulation: wgrad Q_K(x) check, bit-identical to the forward's / checked: " + ", ".join(
            f"{s} {f} {c[1]}/{c[0]}" for (s, f), c in sorted(_QX_CHECK.items())), flush=True)
    _QX_CHECK.clear()
    if not _WFAST_REPORTED and _WREG:
        _WFAST_REPORTED = True
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(f"mxfp4_emulation: weight row correction, {n_fast} of {len(_WREG)} weight groups by the "
                  "in-place Triton kernel", flush=True)
    _WREG.clear()


# fc1 modules fed directly by a norm (apply_to_model): id(module) -> that norm's weight. If the
# weight is frozen and uniform the dx correction is a no-op there (module docstring) and is skipped.
_FEEDING_NORM = {}
_NORM_SKIP = {}


def _dx_corr_needed(module) -> bool:
    p = _FEEDING_NORM.get(id(module))
    if p is None:
        return True
    skip = _NORM_SKIP.get(id(p))
    if skip is None:
        from megatron.core import norm_freeze

        if norm_freeze.ENABLED and not norm_freeze._FROZEN:
            return True             # before norm_freeze.setup (e.g. an evaluation first): decide later
        skip = any(fp is p for fp, *_ in norm_freeze._FROZEN) and bool((p == p.reshape(-1)[0]).all())
        _NORM_SKIP[id(p)] = skip
    return not skip


# ---- random Hadamard rotation along tokens (ALTO's wgrad transform) -------------------------
_H_SIZE = 32
_H = {}                                   # device -> this step's rotation
_H_GEN = torch.Generator().manual_seed(20261006)


def _sylvester(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def hadamard(device) -> torch.Tensor:
    """This step's 32x32 random orthonormal Hadamard rotation (as ALTO's HadamardFactory with
    randomized=True: a Hadamard matrix with random signs, rows and columns permuted alike, /√32).
    new_step() draws a fresh one, like ALTO's hadamard_refresh="step"."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:      # "cuda" and "cuda:0": one matrix
        device = torch.device("cuda", torch.cuda.current_device())
    h = _H.get(device)
    if h is None:
        signs = torch.randint(0, 2, (_H_SIZE,), generator=_H_GEN).float() * 2 - 1
        m = _sylvester(_H_SIZE) * signs                       # H · diag(signs)
        perm = torch.randperm(_H_SIZE, generator=_H_GEN)
        h = (m[perm][:, perm] / math.sqrt(_H_SIZE)).to(device)
        _H[device] = h
    return h


def rotate_tokens(x: torch.Tensor) -> torch.Tensor:
    """H applied to every block of 32 consecutive rows (tokens) of x [T, K], T % 32 == 0, in
    x's dtype (as ALTO). For wgrad, (H·dy)ᵀ(H·x) = dyᵀ·x exactly, since H is orthonormal."""
    t, k = x.shape
    h = hadamard(x.device).to(x.dtype)
    return torch.matmul(h, x.reshape(t // _H_SIZE, _H_SIZE, k)).reshape(t, k)


def _pad_rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    return torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0])) if rows > x.shape[0] else x


# Quantized weights are cached within one training step: weights only change in
# optimizer.step, while a step runs several micro-batches. The cache is off unless
# training.train_step brackets the step with new_step() / end_step(), so evaluation, tests and
# anything else always quantize afresh. Keys use the weight objects' identity, which is only
# safe within a step.
_WCACHE = {}
_CACHE_ON = False


def new_step():
    """Start a training step: clear the quantized-weight cache and enable it, and draw this
    step's Hadamard rotation."""
    global _CACHE_ON
    _WCACHE.clear()
    _H.clear()
    _ACC.clear()
    _WREG.clear()
    _OFFERS.clear()
    _CACHE_ON = True


def end_step():
    """After optimizer.step: the weights changed, so clear and disable the cache."""
    global _CACHE_ON
    _WCACHE.clear()
    _CACHE_ON = False


def _cached(key, make):
    if not _CACHE_ON:
        return make()
    out = _WCACHE.get(key)
    if out is None:
        out = make()
        _WCACHE[key] = out
    return out


def _to_device(values, device, dtype):
    """Host list -> device tensor without a stream sync (pinned, non-blocking copy)."""
    return torch.tensor(values, dtype=dtype).pin_memory().to(device, non_blocking=True)


def _offsets(counts, device):
    """Cumulative segment ends, the ``offs`` argument of torch._grouped_mm."""
    return _to_device(list(itertools.accumulate(counts)), device, torch.int32)


RECIPES = ("plain", "alto")


def _weight_fwd(w_key, make_w, rule, recipe):
    """Quantized weight for the forward GEMM: 1-D blocks along K (plain) or 32x32 tiles (alto)."""
    if recipe == "alto":
        return _cached((w_key, rule, "tile"), lambda: qdq_tile(make_w(), rule))
    return _cached((w_key, rule, "K"), lambda: qdq(make_w(), rule, dim=-1))


def _weight_dgrad(w_key, make_w, rule, recipe, n_dim):
    """Quantized weight for the dgrad GEMM: 1-D blocks along N (plain) or the same 32x32 tiles
    as the forward (alto: one quantized weight for both, as with ALTO's 2-D weight blocks)."""
    if recipe == "alto":
        return _cached((w_key, rule, "tile"), lambda: qdq_tile(make_w(), rule))
    return _cached((w_key, rule, "N"), lambda: qdq(make_w(), rule, dim=n_dim))


def _wgrad_operands(xp, dyp, rule, recipe):
    """Token-axis operands of the wgrad GEMM (rows already a multiple of 32, expert segments
    32-aligned). alto: random Hadamard along tokens on both, stochastic rounding of dy."""
    if recipe == "alto":
        xp, dyp = rotate_tokens(xp), rotate_tokens(dyp)
    return qdq(xp, rule, dim=0), qdq(dyp, rule, dim=0, sr=recipe == "alto")


def _wgrad_x(ctx, x, frule, corr):
    """Activation operand of the wgrad GEMM before padding and rotation: Q_K(x) as in the forward when
    MXFP4_ROW_CORR_WGRAD_QX is on and this weight gets the row correction, else x."""
    if not (corr and _WGRAD_QX):
        return x
    qx = qdq(x, frule if _FWD_X else "none", dim=-1)
    xq_fwd = getattr(ctx, "xq_fwd", None)
    if xq_fwd is not None:
        label = ctx.label
        cnt = _QX_CHECK.setdefault((label[0], label[2]) if label is not None else ("other", "-"), [0, 0])
        cnt[0] += 1
        cnt[1] += int(torch.equal(qx, xq_fwd))
        ctx.xq_fwd = None
    return qx


def _accumulate_wgrad(w, dw):
    """Weight gradient into Megatron's fp32 main_grad (DDP's grad_added_to_main_grad contract,
    as TE does) or, outside DDP, as a normal grad."""
    if hasattr(w, "main_grad") and getattr(w, "grad_added_to_main_grad", None) is not None:
        w.main_grad.add_(dw.float())
        w.grad_added_to_main_grad = True
        return _dummy_grad(w)
    return dw.to(w.dtype)


# ---- GEMM error statistics (--log-glu-stats logging steps only) ------------------------------
# On a logging step every labelled GEMM (the MLP fc1 / fc2 of each layer, see apply_to_model) also
# runs unquantized on the same operands, and glu_stats gets sum (approx-ref)^2, sum ref^2,
# <approx, ref> and sum approx^2 -> relative error, cosine, projection <approx,ref>/|ref|^2
# (gradient alignment; 1 = unbiased in magnitude) and SNR = |ref| / |approx - ref| for
#   fprop (output), dgrad (input gradient), wgrad (one GEMM's weight gradient), and
#   wgradstep: the weight gradient summed over all micro-batches of the step (the quantity the
#   optimizer sees), for the first _STEP_EXPERTS local experts of each MoE layer. Its SNR is the
#   gradient-to-quantization-noise ratio of "FP4 All the Way" (training degrades below ~sqrt 3).
#   It is rank-local: equal to the step gradient when the expert data-parallel size is 1 (as in
#   the 1-node checkpoint recompute); with expert DP > 1 it covers 1/DP of the tokens.
# Costs one extra bf16 GEMM per GEMM on logging steps, and 2 fp32 copies of the accumulated
# experts' weight gradients during the step.
_LABELS = {}             # id(module) -> (site, layer, "fc1" | "fc2")
_STEP_EXPERTS = 4
_ACC = {}                # (site, layer, lin, e) -> [sum ref dW, sum approx dW] (fp32)
_STAT_ROWS = 1 << 15     # row chunk for the error sums (bounds the fp32 temporaries)


def _label_of(name):
    """Decoder-relative module name -> (site, layer 1-based, fc1/fc2) for MLP linears, else None."""
    m = re.search(r"layers\.(\d+)\.mlp\.(experts\.|shared_experts\.)?linear_(fc[12])$", name)
    if m is None:
        return None
    site = {"experts.": "routed", "shared_experts.": "shared", None: "dense"}[m.group(2)]
    return site, int(m.group(1)) + 1, m.group(3)


def _stats():
    """glu_stats if this is a logging step, else None (cheap; never imports it)."""
    gs = sys.modules.get("megatron.core.transformer.glu_stats")
    return gs if gs is not None and gs.is_active() else None


def _err_sums(add, label, stage, ref, approx):
    site, layer, lin = label
    key = f"{site}/gemm/mx_{lin}_{stage}"
    r2 = a2 = d = e2 = torch.zeros((), dtype=torch.float64, device=ref.device)
    for r, a in zip(ref.reshape(-1, ref.shape[-1]).split(_STAT_ROWS),
                    approx.reshape(-1, approx.shape[-1]).split(_STAT_ROWS)):
        r, a = r.float(), a.float()
        r2 = r2 + r.pow(2).sum(dtype=torch.float64)
        a2 = a2 + a.pow(2).sum(dtype=torch.float64)
        d = d + (a * r).sum(dtype=torch.float64)
        e2 = e2 + (a - r).pow(2).sum(dtype=torch.float64)
    add(key + "/errsq", layer, e2)
    add(key + "/refsq", layer, r2)
    add(key + "/dot", layer, d)
    add(key + "/apxsq", layer, a2)


def _record(label, stage, ref_fn, approx):
    gs = _stats() if label is not None else None
    if gs is None:
        return
    with torch.no_grad():
        _err_sums(gs._add, label, stage, ref_fn(), approx)


def _accumulate_step(label, ref, approx):
    """Sum this GEMM's weight gradient (exact and as trained) into the step accumulators."""
    if label is None or label[0] != "routed" or _stats() is None:
        return
    with torch.no_grad():
        for e in range(min(_STEP_EXPERTS, ref.shape[0])):
            acc = _ACC.get((*label, e))
            if acc is None:
                _ACC[(*label, e)] = [ref[e].float(), approx[e].float()]
            else:
                acc[0].add_(ref[e].float())
                acc[1].add_(approx[e].float())


def flush_step_stats(add):
    """Called by glu_stats.reduce_and_log on every rank: error sums of the accumulated step
    weight gradients (stage "wgradstep"), then the accumulators are freed."""
    for (site, layer, lin, _e), (ref, approx) in sorted(_ACC.items(), key=lambda kv: kv[0]):
        _err_sums(add, (site, layer, lin), "wgradstep", ref, approx)
    _ACC.clear()


class _MXFP4GroupedLinear(torch.autograd.Function):
    """y[e] = Q(x[e]) · Q(W_e)ᵀ for the token segments of each local expert (no bias)."""

    @staticmethod
    def forward(ctx, x, m_splits, rule, recipe, label, corr_x, *weights):
        n_tok = sum(m_splits)
        assert x.shape[0] == n_tok, (x.shape, n_tok)
        ctx.m_splits, ctx.rule, ctx.recipe, ctx.label = list(m_splits), rule, recipe, label
        ctx.corr_x = corr_x
        ctx.save_for_backward(x, *weights)
        rule = _pass_rule(rule, "fwd")
        xq = qdq(x, rule if _FWD_X else "none", dim=-1)                     # [T, K] along K
        if _QX_CHECK_ON:
            ctx.xq_fwd = xq
        wq = _weight_fwd(id(weights[0]), lambda: torch.stack(weights), rule, recipe)  # [E, N, K]
        offs = _offsets(ctx.m_splits, x.device)
        y = torch._grouped_mm(xq, wq.transpose(1, 2), offs=offs)             # [T, N]
        _record(label, "fprop",
                lambda: torch._grouped_mm(x, torch.stack(weights).transpose(1, 2), offs=offs), y)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, *weights = ctx.saved_tensors
        rule, recipe, m_splits = _pass_rule(ctx.rule, "bwd"), ctx.recipe, ctx.m_splits
        label = ctx.label
        frule = _pass_rule(ctx.rule, "fwd")
        corr = _ROW_CORR and frule != "none" and _RULE_OVERRIDE is None
        dy = dy.contiguous()
        offs = _offsets(m_splits, x.device)
        dx = None
        if ctx.needs_input_grad[0]:
            dyq = qdq(dy, rule, dim=-1, sr=recipe == "alto")                # along N
            wq = _weight_dgrad(id(weights[0]), lambda: torch.stack(weights), rule, recipe, 1)
            dx = torch._grouped_mm(dyq, wq, offs=offs)                       # [T, K]
            _record(label, "dgrad",
                    lambda: torch._grouped_mm(dy, torch.stack(weights), offs=offs), dx)
            if corr and ctx.corr_x:
                dx = row_corr_act(x, dx, frule)
        # wgrad: contraction over each expert's tokens -> pad every segment to a multiple of 32
        padded = [int(math.ceil(m / BLOCK) * BLOCK) for m in m_splits]
        if sum(padded) != sum(m_splits):
            # destination row of token t of expert e: t + (padded start - unpadded start of e)
            shift = [p - u for p, u in zip([0] + list(itertools.accumulate(padded))[:-1],
                                           [0] + list(itertools.accumulate(m_splits))[:-1])]
            n_tok = sum(m_splits)
            rows = torch.arange(n_tok, device=x.device) + torch.repeat_interleave(
                _to_device(shift, x.device, torch.int64),
                _to_device(m_splits, x.device, torch.int64), output_size=n_tok)

            def pad(t):
                return t.new_zeros(sum(padded), t.shape[1]).index_copy_(0, rows, t)
        else:
            def pad(t):
                return t
        stats = label is not None and _stats() is not None
        dyp = pad(dy)
        xp = pad(x)
        xw = _wgrad_x(ctx, x, frule, corr)
        xq_t, dyq_t = _wgrad_operands(xp if xw is x else pad(xw), dyp, rule, recipe)   # along tokens
        poffs = _offsets(padded, x.device)
        # bf16 output: _grouped_mm cannot emit fp32 from bf16 inputs on sm90. The extra bf16
        # rounding of dW (~2^-9 relative) is negligible next to the MXFP4 operand error (~15%).
        dw = torch._grouped_mm(dyq_t.t(), xq_t, offs=poffs)                  # [E, N, K]
        if stats:
            # exact: (H·dy)ᵀ(H·x) = dyᵀx, so the reference uses the unrotated, unquantized operands
            ref = torch._grouped_mm(dyp.t(), xp, offs=poffs)
            _record(label, "wgrad", lambda: ref, dw)
            _accumulate_step(label, ref, dw)
            del ref
        if corr:
            _WREG.setdefault(id(weights[0]), (tuple(weights), frule, recipe, True))
        grads = [_accumulate_wgrad(w, dw[e]) for e, w in enumerate(weights)]
        return (dx, None, None, None, None, None, *grads)


_DUMMY = {}


def _dummy_grad(w):
    """Placeholder grad (like TE's get_dummy_wgrad): DDP's hook needs param.grad to be set, and
    skips adding it because grad_added_to_main_grad is True."""
    key = (tuple(w.shape), w.dtype, w.device)
    if key not in _DUMMY:
        _DUMMY[key] = torch.zeros(w.shape, dtype=w.dtype, device=w.device)
    return _DUMMY[key]


def grouped_linear(x: torch.Tensor, m_splits, weights, rule: str, recipe: str = "plain",
                   label=None, corr_x: bool = True):
    """Emulated-MXFP4 grouped GEMM over the local experts' token segments. ``label`` =
    (site, layer, fc1/fc2) enables the GEMM error statistics on logging steps."""
    return _MXFP4GroupedLinear.apply(x, list(m_splits), rule, recipe, label, corr_x, *weights)


def te_grouped_linear_forward(module, x: torch.Tensor, m_splits, rule: str, recipe: str = "plain"):
    """Drop-in for ``TEGroupedLinear(x, m_splits)`` (no bias, TP = 1): returns (output, None)."""
    assert getattr(module, "use_bias", False) is False, "MXFP4 emulation supports bias-free experts"
    weights = [getattr(module, f"weight{i}") for i in range(module.num_gemms)]
    label = _LABELS.get(id(module))
    corr_x = True
    if _ROW_CORR and label is not None:
        if label[2] == "fc2":
            corr_x = not _claim_offer(x)
        elif label[0] == "routed" and _LATENT_POINT:
            corr_x = False                  # corrected per token at the latent projection output
    return grouped_linear(x, m_splits, weights, rule, recipe, label, corr_x), None


class _MXFP4Linear(torch.autograd.Function):
    """y = Q(x) · Q(W)ᵀ for x [T, K], W [N, K] (no bias)."""

    @staticmethod
    def forward(ctx, x, w, rule, recipe, label, corr_x=True):
        ctx.rule, ctx.recipe, ctx.label, ctx.corr_x = rule, recipe, label, corr_x
        ctx.save_for_backward(x, w)
        rule = _pass_rule(rule, "fwd")
        wq = _weight_fwd(id(w), lambda: w, rule, recipe)
        xq = qdq(x, rule if _FWD_X else "none", dim=-1)
        if _QX_CHECK_ON:
            ctx.xq_fwd = xq
        y = xq @ wq.t()
        _record(label, "fprop", lambda: x @ w.t(), y)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        rule, recipe, label = _pass_rule(ctx.rule, "bwd"), ctx.recipe, ctx.label
        frule = _pass_rule(ctx.rule, "fwd")
        corr = _ROW_CORR and frule != "none" and _RULE_OVERRIDE is None
        dy = dy.contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            wq = _weight_dgrad(id(w), lambda: w, rule, recipe, 0)
            dx = qdq(dy, rule, dim=-1, sr=recipe == "alto") @ wq
            _record(label, "dgrad", lambda: dy @ w, dx)
            if corr and ctx.corr_x:
                dx = row_corr_act(x, dx, frule)
        rows = int(math.ceil(x.shape[0] / BLOCK) * BLOCK)
        xw = _wgrad_x(ctx, x, frule, corr)
        xq_t, dyq_t = _wgrad_operands(_pad_rows(xw, rows), _pad_rows(dy, rows), rule, recipe)
        dw = dyq_t.t() @ xq_t                                                 # along tokens
        _record(label, "wgrad", lambda: dy.t() @ x, dw)
        if corr:
            _WREG.setdefault(id(w), ((w,), frule, recipe, False))
        return dx, _accumulate_wgrad(w, dw), None, None, None, None


def linear(x: torch.Tensor, w: torch.Tensor, rule: str, recipe: str = "plain", label=None,
           corr_x: bool = True) -> torch.Tensor:
    """Emulated-MXFP4 x · Wᵀ over the last dim of x (any leading shape). ``corr_x`` = False skips the
    row correction of dx (MXFP4_ROW_CORR) where it is a no-op."""
    lead = x.shape[:-1]
    y = _MXFP4Linear.apply(x.reshape(-1, x.shape[-1]), w, rule, recipe, label, corr_x)
    return y.reshape(*lead, w.shape[0])


def _fused_norm(module, x):
    """The input norm of a TE LayerNormLinear, in fp32 (same parameters as the fused kernel)."""
    xf = x.float()
    gamma = module.layer_norm_weight.float()
    if getattr(module, "zero_centered_gamma", False):
        gamma = gamma + 1.0
    if module.normalization == "RMSNorm":
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + module.eps) * gamma
    else:
        y = torch.nn.functional.layer_norm(xf, xf.shape[-1:], None, None, module.eps) * gamma
        if getattr(module, "layer_norm_bias", None) is not None:
            y = y + module.layer_norm_bias.float()
    return y.to(x.dtype)


def _te_linear_forward(module, x, rule, recipe, fused_norm):
    if fused_norm:
        x = _fused_norm(module, x)
    corr_x = True
    if _ROW_CORR:
        label = _LABELS.get(id(module))
        corr_x = _dx_corr_needed(module) and not (label is not None and label[2] == "fc2" and _claim_offer(x))
    return linear(x, module.weight, rule, recipe, _LABELS.get(id(module)), corr_x), None


def apply_to_model(model, rule: str, recipe: str = "plain", skip=()) -> list:
    """--mxfp4-emulate all_linear: route every TE (LayerNorm)Linear inside the decoder blocks
    through the emulated MXFP4 GEMM, except those whose name contains one of the ``skip``
    substrings (--mxfp4-skip), which keep TE's own bf16 forward. Returns the patched names."""
    import types

    from megatron.core.extensions.transformer_engine import (
        TELayerNormColumnParallelLinear,
        TELinear,
    )

    global _ACT_RULE
    _ACT_RULE = rule
    patched, matched, kept = [], set(), []
    decoder = getattr(model, "decoder", None)
    if decoder is None:
        raise ValueError("--mxfp4-emulate all_linear expects a model with a .decoder block")
    for name, mod in decoder.named_modules():
        label = _label_of(name)
        if label is not None and label[1] in BF16_LAYERS:
            _BF16_MODULES.add(id(mod))
            kept.append((label[1], name))
            continue
        if label is not None:       # MLP fc1 / fc2 (incl. the grouped experts): GEMM error stats
            _LABELS[id(mod)] = label
        fused = isinstance(mod, TELayerNormColumnParallelLinear)
        if not (fused or isinstance(mod, TELinear)):
            continue
        hits = [k for k in skip if k in name]
        if hits:
            matched.update(hits)
            continue
        if getattr(mod, "use_bias", False):
            raise ValueError(f"--mxfp4-emulate all_linear: {name} has a bias (use --disable-bias-linear)")
        if getattr(mod, "tp_size", 1) != 1 or getattr(mod, "sequence_parallel", False):
            raise ValueError(f"--mxfp4-emulate all_linear needs TP = 1 ({name})")
        mod.forward = types.MethodType(
            lambda self, x, _f=fused: _te_linear_forward(self, x, rule, recipe, _f), mod)
        patched.append(name)
        # the norm feeding an fc1 directly: the fused one, or the pre-MLP norm before a shared expert
        if fused and name.endswith("linear_fc1"):
            _FEEDING_NORM[id(mod)] = mod.layer_norm_weight
        elif name.endswith("shared_experts.linear_fc1"):
            norm = decoder.get_submodule(name[:name.index("mlp.")] + "pre_mlp_layernorm")
            if getattr(norm, "weight", None) is not None:
                _FEEDING_NORM[id(mod)] = norm.weight
    unmatched = [k for k in skip if k not in matched]
    if unmatched:
        raise ValueError(f"--mxfp4-skip: no TE linear in the decoder matches {unmatched}")
    missing = BF16_LAYERS - {layer for layer, _ in kept}
    if missing:
        raise ValueError(f"MXFP4_BF16_LAYERS: no MLP linears in decoder layers {sorted(missing)}")
    if kept and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        print(f"mxfp4_emulation: kept in bf16 by MXFP4_BF16_LAYERS, {', '.join(n for _, n in kept)}", flush=True)
    return patched
