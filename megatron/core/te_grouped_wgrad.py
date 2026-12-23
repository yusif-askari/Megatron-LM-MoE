"""Weight gradient of TE's GroupedLinear (bf16 routed experts) in one Triton launch (TE_GROUPED_WGRAD_TRITON=1).

    main_grad[e] += dy_eᵀ · x_e        for every local expert e, contraction over the tokens of e, fp32 accumulator

Why: with gradient-accumulation fusion (Megatron's main_grad, fuse_wgrad_accumulation) TE's GroupedLinear computes
the weight gradient as one GEMM per expert (TE's multi-stream loop over hipBLASLt), also when its CK grouped GEMM is
enabled (NVTE_USE_CUTLASS_GROUPED_GEMM=1 NVTE_USE_CK_GROUPED_GEMM=1): the CK kernel does not support the fp32
output added into main_grad, and TE prints "Fallback to cuBLAS grouped GEMM" once per call. With 64 local experts
that is 64 GEMM launches plus TE's per-GEMM host work for each of fc1 and fc2, per micro-batch.

What: `install()` replaces the name `general_grouped_gemm` in TE's grouped_linear module by a wrapper. TE looks the
name up when its backward runs, so the wrapper receives every grouped GEMM of GroupedLinear. It handles the one call
that is the weight gradient added into main_grad (layout "NT", grad=True, accumulate=True, no bias, no
quantization, bf16 operands that are consecutive row blocks of one tensor, fp32 outputs of one shape and stride)
with `grouped_wgrad_accumulate_`, and passes every other call (forward, input gradient, anything else) to TE's
function unchanged.

Numerics: bf16 products accumulated in fp32 over the expert's rows in ascending blocks of BLOCK_M rows, then added
to the fp32 main_grad once; each (expert, N tile, K tile) belongs to one program, so the result is deterministic.
hipBLASLt also accumulates bf16 products in fp32; the summation order differs, so results agree to fp32 rounding
(the test compares both against an fp64 reference)."""
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("TE_GROUPED_WGRAD_TRITON", "0") == "1"


def _configs():
    cfgs = []
    for bm in (32, 64, 128):
        for bn, bk in ((128, 128), (64, 128), (128, 64), (256, 128), (128, 256), (64, 64)):
            for warps in (4, 8):
                cfgs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=warps,
                                          num_stages=2))
    return cfgs


@triton.jit
def _grouped_wgrad_accum_kernel(
    x_ptr, dy_ptr, seg_ptr, mg_ptrs_ptr,
    stride_xm, stride_dym, stride_wn, stride_wk,
    N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Program (pid_n, pid_k, e): main_grad[e][n tile, k tile] += dy[start:end, n tile]ᵀ · x[start:end, k tile],
    rows [start, end) = seg[e], seg[e + 1]; main_grad[e] is the fp32 tensor at address mg_ptrs[e]."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    e = tl.program_id(2)
    start = tl.load(seg_ptr + e)
    end = tl.load(seg_ptr + e + 1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    mask_k = offs_k < K
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for m0 in range(start, end, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < end
        dyt = tl.load(dy_ptr + offs_m[None, :].to(tl.int64) * stride_dym + offs_n[:, None],
                      mask=mask_m[None, :] & mask_n[:, None], other=0.0)          # [BLOCK_N, BLOCK_M]
        xx = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
                     mask=mask_m[:, None] & mask_k[None, :], other=0.0)           # [BLOCK_M, BLOCK_K]
        acc += tl.dot(dyt, xx)
    mg = tl.load(mg_ptrs_ptr + e).to(tl.pointer_type(tl.float32))
    mask_nk = mask_n[:, None] & mask_k[None, :]
    m_ptrs = mg + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    old = tl.load(m_ptrs, mask=mask_nk, other=0.0)
    tl.store(m_ptrs, old + acc, mask=mask_nk)


def _best_config(launch, configs):
    """Fastest config of the in-place kernel, timed with launch(cfg) writing into scratch outputs; configs that do
    not fit the hardware (shared memory, registers) are skipped (as ALTO's wgrad_segmented.best_inplace_config)."""
    from triton.runtime.errors import OutOfResources

    best, best_t, err = None, float("inf"), None
    for cfg in configs:
        try:
            launch(cfg)
            t = triton.testing.do_bench(lambda: launch(cfg), warmup=3, rep=10)
        except OutOfResources as e:
            err = e
            continue
        if t < best_t:
            best, best_t = cfg, t
    if best is None:
        raise err
    return best


_CFG = {}       # (N, K, stride_wn, stride_wk) -> fastest config, tuned once on scratch outputs
_PTRS = {}      # (number, first and last data_ptr of the main_grads) -> device table of their data_ptrs


def _device_ints(values, device, dtype):
    """Host list -> device tensor without a blocking pageable copy (pinned staging, asynchronous copy)."""
    return torch.tensor(values, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def grouped_wgrad_accumulate_(x, dy, m_splits, main_grads):
    """main_grads[e] += dy[rows of e]ᵀ · x[rows of e] for every expert e. x [T, K], dy [T, N] bf16 (row stride
    may exceed the width, element stride 1); m_splits: host list of the experts' row counts (sum T); main_grads:
    E fp32 tensors of one shape [N, K] and one stride."""
    E = len(main_grads)
    N, K = main_grads[0].shape
    T = x.shape[0]
    assert len(m_splits) == E and sum(m_splits) == T == dy.shape[0] and x.shape[1] == K and dy.shape[1] == N
    assert x.stride(1) == 1 and dy.stride(1) == 1
    stride_wn, stride_wk = main_grads[0].stride()
    device = x.device
    key = (E, main_grads[0].data_ptr(), main_grads[-1].data_ptr())
    ptrs = _PTRS.get(key)
    if ptrs is None:
        ptrs = _PTRS[key] = _device_ints([g.data_ptr() for g in main_grads], device, torch.int64)
    seg = [0] * (E + 1)
    for i, m in enumerate(m_splits):
        seg[i + 1] = seg[i] + m
    seg = _device_ints(seg, device, torch.int32)

    def launch(cfg, ptr_table):
        grid = (triton.cdiv(N, cfg.kwargs["BLOCK_N"]), triton.cdiv(K, cfg.kwargs["BLOCK_K"]), E)
        _grouped_wgrad_accum_kernel[grid](
            x, dy, seg, ptr_table, x.stride(0), dy.stride(0), stride_wn, stride_wk, N, K,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages, **cfg.kwargs)

    ckey = (N, K, stride_wn, stride_wk)
    if ckey not in _CFG:
        # in-place kernel: tuned on scratch outputs (autotuning on main_grad would add once per trial)
        scratch = torch.zeros((E, N, K), dtype=torch.float32, device=device).as_strided(
            (E, N, K), (N * K, stride_wn, stride_wk)) if (stride_wn, stride_wk) == (K, 1) else None
        assert scratch is not None, "tuning needs row-major main_grads"
        sptrs = torch.tensor([scratch[e].data_ptr() for e in range(E)], dtype=torch.int64, device=device)
        _CFG[ckey] = _best_config(lambda cfg: launch(cfg, sptrs), _configs())
        del scratch
    launch(_CFG[ckey], ptrs)


def _rows_of(mats, width):
    """The [T, width] tensor whose consecutive row blocks are `mats` (views of one tensor, as torch.split
    makes them), or None."""
    m0 = mats[0]
    if m0.dtype != torch.bfloat16 or m0.dim() != 2 or m0.shape[1] != width:
        return None
    rs = m0.stride(0)
    if m0.stride(1) != 1 or rs < width:
        return None
    es = m0.element_size()
    base = m0.data_ptr()
    off = 0
    for m in mats:
        if (m.dtype != m0.dtype or m.dim() != 2 or m.shape[1] != width or m.stride() != (rs, 1)
                or (m.shape[0] and m.data_ptr() != base + off * rs * es)):
            return None
        off += m.shape[0]
    st = m0.untyped_storage()
    if off == 0 or base + ((off - 1) * rs + width) * es > st.data_ptr() + st.nbytes():
        return None
    return torch.as_strided(m0, (off, width), (rs, 1))


def _wgrad_call(A, B, out, quantization_params, layout, grad, accumulate, bias, use_bias, gelu, m_splits):
    """(x [T, K], dy [T, N]) if this TE grouped GEMM call is a weight gradient added into fp32 main_grads that
    the Triton kernel computes; None otherwise."""
    if not (layout == "NT" and grad and accumulate and not use_bias and not gelu and m_splits is not None):
        return None
    if any(q is not None for q in quantization_params or ()):
        return None
    E = len(out)
    if E == 0 or len(A) != E or len(B) != E or list(m_splits) != [a.shape[0] for a in A]:
        return None
    g0 = out[0]
    if g0.dtype != torch.float32 or g0.dim() != 2 or g0.stride() != (g0.shape[1], 1):
        return None
    if any(g.dtype != torch.float32 or g.shape != g0.shape or g.stride() != g0.stride() for g in out):
        return None
    N, K = g0.shape
    if not all(isinstance(t, torch.Tensor) and type(t) is torch.Tensor for t in (*A, *B)):
        return None          # quantized tensor classes
    x = _rows_of(A, K)
    dy = _rows_of(B, N)
    if x is None or dy is None:
        return None
    return x, dy


_ORIG = []
CALLS = [0, 0]
_LOGGED = [False, False]      # [weight gradients on the Triton kernel, other grouped GEMM calls passed to TE]


def _general_grouped_gemm(A, B, out, quantization_params, out_dtype, layout="TN", m_splits=None, gelu=False,
                          grad=False, accumulate=False, bias=None, use_bias=False, use_split_accumulator=False,
                          D_dtype=None, single_output=False):
    xd = None
    if not single_output and D_dtype is None:
        xd = _wgrad_call(A, B, out, quantization_params, layout, grad, accumulate, bias, use_bias, gelu, m_splits)
    if xd is None:
        CALLS[1] += 1
        if layout == "NT" and grad and accumulate and not _LOGGED[1]:
            _LOGGED[1] = True
            print(f"te_grouped_wgrad: a weight-gradient call went to TE's per-expert GEMMs (operands "
                  f"{[type(t).__name__ for t in A[:1]]}, {A[0].dtype}, out {out[0].dtype}); the Triton kernel "
                  f"takes only plain bf16 row blocks of one tensor and fp32 outputs", flush=True)
        return _ORIG[0](A, B, out, quantization_params, out_dtype, layout=layout, m_splits=m_splits, gelu=gelu,
                        grad=grad, accumulate=accumulate, bias=bias, use_bias=use_bias,
                        use_split_accumulator=use_split_accumulator, D_dtype=D_dtype, single_output=single_output)
    CALLS[0] += 1
    if not _LOGGED[0]:
        _LOGGED[0] = True
        print(f"te_grouped_wgrad: weight gradient of {len(out)} experts {tuple(out[0].shape)} on the Triton kernel",
              flush=True)
    grouped_wgrad_accumulate_(xd[0], xd[1], list(m_splits), out)
    return out, [None] * len(out), None


def install():
    """Route TE GroupedLinear's weight gradient into main_grad to the Triton kernel (idempotent)."""
    if _ORIG:
        return
    from transformer_engine.pytorch.module import grouped_linear as GL

    _ORIG.append(GL.general_grouped_gemm)
    GL.general_grouped_gemm = _general_grouped_gemm


def uninstall():
    if _ORIG:
        from transformer_engine.pytorch.module import grouped_linear as GL

        GL.general_grouped_gemm = _ORIG.pop()
