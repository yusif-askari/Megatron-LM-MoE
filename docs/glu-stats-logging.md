# GLU MXFP4 block statistics

Per-layer statistics of the gated-MLP activations, as an MXFP4 recipe sees them, are logged to
W&B and TensorBoard when `--glu-stats-log-interval N` is set (default 0, disabled). They are
computed on every N-th optimizer step. Layer indices in metric names are zero-based global
decoder indices, as in `activation_norm/*`. Implementation in
`megatron/core/transformer/glu_stats_logging.py`.

For a gated MLP the fc1 output splits into the gate input `z2` and the value `z1`, and

- `h = f(z2) * z1` is the input of fc2 (`f = config.activation_func`, or the learnable
  `--exp-gate` gate with the coefficients of the token's expert),
- `dz2 = dL/dz2` is the gate half of the fc1 output gradient.

MXFP4 stores each run of 32 consecutive hidden units of a row (a block) as FP4 (E2M1) values
times one power-of-two scale. The statistics describe these blocks.

## Metrics

Names are `glu_stats/<site>/<metric>_layer_N` with `<site>` one of `routed` (routed experts),
`shared` (shared expert) or `dense` (dense MLP layers). For `<t>` in `h` and `dz2`:

| metric | definition |
|---|---|
| `<t>_rms` | `sqrt(sum x^2 / n)` |
| `<t>_blk32_kurtosis` | mean over non-zero blocks of `kappa = mean(x^4) / mean(x^2)^2` (moments about 0). 1 for a constant block, about 2.8 for Gaussian values, 32 for a single non-zero value. |
| `<t>_blk32_frac_kurt_gt8`, `_gt16` | fraction of blocks with `kappa` above 8, 16 |
| `<t>_blk32_frac_maxmed_gt16`, `_gt28` | fraction of blocks with `max|x| / median|x|` above 16, 28. Above 28 the block's median value is always flushed to 0 by round-to-nearest. |
| `<t>_mxfp4alto_rn_flush` | share of non-zero values that round-to-nearest (RN) sends to 0 |
| `<t>_mxfp4alto_rn_relerr` | `sqrt(sum (Q_RN(x) - x)^2 / sum x^2)` |
| `<t>_mxfp4alto_sr_zero_prob` | mean probability that stochastic rounding (SR) sends a non-zero value to 0 |
| `<t>_mxfp4alto_sr_relerr` | `sqrt(E[sum (Q_SR(x) - x)^2] / sum x^2)`, exact expectation |

From the slope `s = f'(z2)`, which multiplies the gradient on its way to `dz2`, with each
32-value block quantized with its own scale:

| metric | definition |
|---|---|
| `deadzone_fp4blk_rn` | share of non-zero slopes that RN flushes to 0 |
| `deadzone_fp4blk_sr` | mean probability that SR sends a non-zero slope to 0 |
| `deadzone_ref_slope_blkmax` | mean over blocks of the largest `|s|` |
| `deadzone_ref_frac_blkmax_gt1` | fraction of blocks whose largest `|s|` is above 1 |

The block scale follows AMD's ALTO recipe. Its exponent is `floor(log2 amax) - 2`, plus 1 when
the significand of the block maximum `amax` is at least 1.75, so the block maximum scales into
[3.5, 7) and scaled values above 6 clamp to 6. RN rounds half to even on the E2M1 grid
{0, 0.5, 1, 1.5, 2, 3, 4, 6}.

## Pooling

Every metric is a ratio of sums (for example the relative error pools `sum (Q(x) - x)^2` and
`sum x^2` separately). The sums are accumulated over microbatches and all ranks and pooled
with one SUM all-reduce of a `[layers, 3, 32]` float64 array, so a metric describes all tokens
of the step together, not an average of per-microbatch values. TP, EP, DP and CP ranks hold
disjoint elements; pipeline stages contribute only the layers they own.

## What is measured, and what is not

- Training numerics are unchanged. The fc1 output is read on the side under `no_grad`, the
  fused activation kernels keep running, and `dz2` comes from a gradient hook on the fc1 output.
- `h` is recomputed as `f(z2) * (z1 + glu_linear_offset)` after the optional
  `activation_func_clamp_value` clamp, in the training dtype. For the routed experts this is
  before the router-probability multiply. That multiply scales a whole token row by one
  number, so it leaves `blk32_kurtosis` unchanged and changes the MXFP4 metrics only through
  the power-of-two rounding of the block scale.
- The learnable `--exp-gate` gates (PGLU, BGLU, split PGLU and their slope-shift variants in
  `megatron/core/exp_gates.py`) are covered. For them `h` and the slope are computed in fp32
  from the coefficients of each row's expert, and `h` is rounded once to the training dtype, as
  in their training path. The slope is the analytic one of the gate's backward, which is 1 at
  `z2 = b`.
- The other gates with learnable coefficients (`--pnglu`, `--gxpr`, ...), non-gated MLPs and
  `use_te_activation_func` are not covered. MTP layers are skipped.
- With `--fp8` / `--fp4` the zero padding rows of the grouped experts count in the dead-zone
  fractions (they add no `h` or `dz2` elements).
- Activation recomputation is counted once. Forward quantities are recorded only inside the
  scheduled forward step, and the `dz2` hook only where the fc1 output requires grad.
- Rejected attempts (reruns) are discarded, as for `activation_norm/*`.
- CUDA graphs and MoE EP communication overlap are unsupported. Training skips the statistics
  and prints a warning once when either is enabled.

Cost on sampled steps is a few extra elementwise passes over the fc1 output and its gradient,
in chunks of 4 Mi elements. Unsampled steps pay one `is_active()` check per MLP.

## Tests

Standalone CPU tests (PyTorch only, no CUDA or TE imports):

```bash
python tests/unit_tests/transformer/test_glu_stats_logging_cpu.py
```
