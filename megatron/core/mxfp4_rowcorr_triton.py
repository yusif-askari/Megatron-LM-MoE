"""Triton kernels of the MXFP4 row correction (MXFP4_ROW_CORR, see mxfp4_emulation).

Each kernel keeps a tile of whole rows in registers, so a row is read once and written once:
  row_corr(x, g)            g + x (n·g)/||x||², n = Q_K(x) - x            (latent point, standalone dx)
  swiglu_back_corr(g, y, w) SwiGLU backward whose incoming gradient g = dL/dh is first row-corrected
                            with h = w·SiLU(y_g)·y_u (the fc2 input, rounded to bf16 as the forward
                            did); w = router probability per row or None. Returns (dy, dw).
Q_K is the emulation's quantize-dequantize in blocks of 32 along the row, round-to-nearest-even,
scale rule "floor" or "alto" (bit-identical to mxfp4_emulation.scale_exponent on bf16 input).
Inputs: bf16, contiguous, row length a multiple of 32.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _pow2(e):
    """2^e as fp32 for integer e in [-126, 127], built from the exponent bits (exact)."""
    return ((e + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _qdq_rows(h, R: tl.constexpr, BLOCK: tl.constexpr, ALTO: tl.constexpr):
    """MXFP4 quantize-dequantize of h [R, BLOCK] (fp32 holding bf16 values) in blocks of 32 along axis 1."""
    hb = tl.reshape(h, (R, BLOCK // 32, 32))
    amax = tl.max(tl.abs(hb), axis=2)                                        # [R, NB], bf16-exact
    bits = amax.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
    if ALTO:
        bits = bits + 32                                                     # +0.25 on the significand
    e = ((bits & (0x1FF << 7)) >> 7) - 127 - 2
    e = tl.maximum(e, -126)
    y = hb * _pow2(-e)[:, :, None]
    a = tl.minimum(tl.abs(y), 6.0)
    small = a < 2.0
    big = a >= 4.0
    inv = tl.where(small, 2.0, tl.where(big, 0.5, 1.0))
    step = tl.where(small, 0.5, tl.where(big, 2.0, 1.0))
    q = tl.minimum(libdevice.rint(a * inv) * step, 6.0)
    q = tl.where(y < 0, -q, q)
    return tl.reshape(q * _pow2(e)[:, :, None], (R, BLOCK))


@triton.jit
def _row_corr_kernel(x_ptr, g_ptr, o_ptr, T, K, R: tl.constexpr, BLOCK: tl.constexpr, ALTO: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK)
    m = (rows < T)[:, None] & (cols < K)[None, :]
    off = rows.to(tl.int64)[:, None] * K + cols[None, :]
    x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
    q = _qdq_rows(x, R, BLOCK, ALTO)
    c = tl.sum((q - x) * g, axis=1) / tl.maximum(tl.sum(x * x, axis=1), 1e-30)
    tl.store(o_ptr + off, (g + c[:, None] * x).to(o_ptr.dtype.element_ty), mask=m)


@triton.jit
def _swiglu_back_corr_kernel(g_ptr, y_ptr, w_ptr, dy_ptr, dw_ptr, T, F,
                             R: tl.constexpr, BLOCK: tl.constexpr, ALTO: tl.constexpr, HAS_W: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK)
    rmask = rows < T
    m = rmask[:, None] & (cols < F)[None, :]
    r64 = rows.to(tl.int64)[:, None]
    offy = r64 * (2 * F) + cols[None, :]
    offg = r64 * F + cols[None, :]
    y1 = tl.load(y_ptr + offy, mask=m, other=0.0).to(tl.float32)
    y2 = tl.load(y_ptr + offy + F, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offg, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(y1)
    a = y1 * s * y2
    if HAS_W:
        w = tl.load(w_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
        h = (a * w[:, None]).to(tl.bfloat16).to(tl.float32)
    else:
        h = a.to(tl.bfloat16).to(tl.float32)
    q = _qdq_rows(h, R, BLOCK, ALTO)
    c = tl.sum((q - h) * g, axis=1) / tl.maximum(tl.sum(h * h, axis=1), 1e-30)
    gc = (g + c[:, None] * h).to(tl.bfloat16).to(tl.float32)    # as the corrected bf16 dx of the fc2
    if HAS_W:
        tl.store(dw_ptr + rows, tl.sum(a * gc, axis=1).to(dw_ptr.dtype.element_ty), mask=rmask)
        gc = gc * w[:, None]
    tl.store(dy_ptr + offy, (gc * s * (1 + y1 * (1 - s)) * y2).to(dy_ptr.dtype.element_ty), mask=m)
    tl.store(dy_ptr + offy + F, (gc * y1 * s).to(dy_ptr.dtype.element_ty), mask=m)


def _tile(n):
    block = triton.next_power_of_2(n)
    rows = max(1, 4096 // block)
    return block, rows, (8 if block * rows >= 4096 else 4)


def supported(rule, *tensors):
    return rule in ("alto", "floor") and all(t.dtype == torch.bfloat16 and t.is_cuda for t in tensors)


def row_corr(x, g, rule):
    K = x.shape[-1]
    x2, g2 = x.reshape(-1, K).contiguous(), g.reshape(-1, K).contiguous()
    out = torch.empty_like(g2)
    T = x2.shape[0]
    block, R, warps = _tile(K)
    _row_corr_kernel[(triton.cdiv(T, R),)](x2, g2, out, T, K, R=R, BLOCK=block, ALTO=rule == "alto",
                                            num_warps=warps)
    return out.view_as(g)


def swiglu_back_corr(g, y, w, rule):
    F = g.shape[-1]
    g2, y2 = g.reshape(-1, F).contiguous(), y.reshape(-1, 2 * F).contiguous()
    T = g2.shape[0]
    dy = torch.empty_like(y2)
    if w is not None:
        w2 = w.reshape(-1).contiguous()
        dw = torch.empty_like(w2)
    else:
        w2 = dw = dy                                    # unused pointers
    block, R, warps = _tile(F)
    _swiglu_back_corr_kernel[(triton.cdiv(T, R),)](g2, y2, w2, dy, dw, T, F, R=R, BLOCK=block,
                                                    ALTO=rule == "alto", HAS_W=w is not None,
                                                    num_warps=warps)
    return dy.view_as(y), (dw.view_as(w) if w is not None else None)


@triton.jit
def _src(rows, N, E, REV: tl.constexpr):
    """Row of a stack of E matrices [N, K] in forward order, for row ``rows`` of a view that holds the
    E matrices in forward (REV = 0) or reversed (REV = 1) order."""
    if REV:
        return (E - 1 - rows // N) * N + rows % N
    return rows


@triton.jit
def _wcorr_kernel(w_ptr, q_ptr, g_ptr, n_rows, K, N, E, R: tl.constexpr, BLOCK: tl.constexpr,
                  REV_W: tl.constexpr, REV_G: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK)
    m = (rows < n_rows)[:, None] & (cols < K)[None, :]
    rq = rows.to(tl.int64)                                        # Q(W) is stacked in forward order
    rw = _src(rows, N, E, REV_W).to(tl.int64)
    rg = _src(rows, N, E, REV_G).to(tl.int64)
    w = tl.load(w_ptr + rw[:, None] * K + cols[None, :], mask=m, other=0.0).to(tl.float32)
    q = tl.load(q_ptr + rq[:, None] * K + cols[None, :], mask=m, other=0.0).to(tl.float32)
    goff = rg[:, None] * K + cols[None, :]
    g = tl.load(g_ptr + goff, mask=m, other=0.0).to(tl.float32)
    c = tl.sum((q - w) * g, axis=1) / tl.maximum(tl.sum(w * w, axis=1), 1e-30)
    tl.store(g_ptr + goff, (g + c[:, None] * w).to(g_ptr.dtype.element_ty), mask=m)


def batched_view(tensors):
    """(view [E, *shape], reversed) if the equal-shape contiguous tensors lie back to back in one
    storage, in forward or reversed order (Megatron's parameter and gradient buffers); else None."""
    t0 = tensors[0]
    n = t0.numel()
    if not all(t.is_contiguous() and t.shape == t0.shape and t.dtype == t0.dtype for t in tensors):
        return None
    base = t0.untyped_storage().data_ptr()
    if any(t.untyped_storage().data_ptr() != base for t in tensors):
        return None
    offs = [t.storage_offset() for t in tensors]
    E = len(tensors)
    if all(offs[i + 1] - offs[i] == n for i in range(E - 1)):
        first, rev = t0, False
    elif all(offs[i] - offs[i + 1] == n for i in range(E - 1)):
        first, rev = tensors[-1], True
    else:
        return None
    view = first.as_strided((E, *t0.shape), (n, *t0.stride()), first.storage_offset())
    return view, rev


def weight_row_corr(w, rev_w, q, g, rev_g):
    """In place: g <- g + w (m·g)/||w||² per row, m = q - w. w, g: [E, N, K] views (possibly in
    reversed expert order, rev_*), q: [E, N, K] in forward order (or [N, K] each with E = 1)."""
    K = w.shape[-1]
    N = w.shape[-2]
    E = w.numel() // (N * K)
    n_rows = E * N
    block, R, warps = _tile(K)
    _wcorr_kernel[(triton.cdiv(n_rows, R),)](w, q, g, n_rows, K, N, E, R=R, BLOCK=block,
                                              REV_W=rev_w, REV_G=rev_g, num_warps=warps)
