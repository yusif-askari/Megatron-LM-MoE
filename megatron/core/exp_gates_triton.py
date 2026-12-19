"""Triton kernels for the exp_pglu_lr gate (split PGLU, exp_gates.ExpPGLULR), forward and backward.

Same math and the same numerics as the torch.compile path in exp_gates.py (_pglu_lr_coefficients, _pglu_lr_eval,
_pglu_lr_fwd, _pglu_lr_bwd, segment_sum, _pglu_lr_param_grads), but with a fixed small number of launches and
no host synchronisation per call:

    forward   1. coefficient table [E, 11] fp32 from (raw_pL, raw_pR, b)      (one program)
              2. h = bf16(g(y_gate) y_value prob)                               (elementwise, rows x feature blocks)
    backward  3. dy = [d y_gate, d y_value] bf16, dprob [N] fp32, per-row sums [4, N] fp32
              4. per-expert sums (fp64, fixed order) -> dL/d raw_pL, dL/d raw_pR, dL/db   (one program per expert)

The row -> expert map comes from the segment offsets [E + 1] int32 on the GPU (a row's expert is the number of
segment ends <= row). The offsets reach the GPU through one non-blocking copy from pinned memory per call; the
torch path copied the counts three times from pageable memory, and each such copy waits for the GPU stream.
The coefficient table is computed once in the forward and saved for the backward.

Every reduction has a fixed order (blocking is fixed, no atomics), so results are bitwise reproducible.
On by default, EXP_GATE_TRITON=0 switches back to the torch.compile path (exp_gates.ExpPGLULR.weighted_glu).
"""
import itertools

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:                                  # older triton
    from triton.language.extra.cuda import libdevice

NCOEF = 11       # p_s, b, C = F_ps(-b), s = sign(-b), B = 1 + |b|, B^(1 - p_s), K = B^-p_s, ln B, dC/dp_s, p_L, p_R

# fixed launch configuration (part of the reduction order: keep fixed for reproducibility)
FWD_BLOCK_M, FWD_BLOCK_F, FWD_WARPS = 16, 64, 4
BWD_BLOCK_M, BWD_BLOCK_F, BWD_WARPS = 16, 64, 4
RED_BLOCK, RED_WARPS = 1024, 4


# ---- elementwise helpers (fp32) ------------------------------------------------------------------------------------

@triton.jit
def _exprel_series(z):
    # sum_k z^k / (k + 1)!, k = 0..8 (exp_gates._EXPREL_SERIES)
    return 1.0 + z * (0.5 + z * (0.16666666666666666 + z * (0.041666666666666664 + z * (
        0.008333333333333333 + z * (0.001388888888888889 + z * (0.0001984126984126984 + z * (
            2.48015873015873e-05 + z * 2.7557319223985893e-06)))))))


@triton.jit
def _exprel(z):
    """(exprel(z), expm1(z)), exprel(z) = (e^z - 1) / z: series for |z| < 0.5, closed form beyond."""
    small = tl.abs(z) < 0.5
    zs = tl.where(small, 1.0, z)
    ex = tl.where(small, _exprel_series(z), (tl.exp(zs) - 1.0) / zs)
    return ex, z * ex


@triton.jit
def _phi(z, em1):
    """(e^z (z - 1) + 1) / z^2 (exp_gates._phi, _PHI_SERIES)."""
    small = tl.abs(z) < 0.5
    zs = tl.where(small, 1.0, z)
    series = 0.5 + z * (0.3333333333333333 + z * (0.125 + z * (0.03333333333333333 + z * (
        0.006944444444444444 + z * (0.0011904761904761906 + z * (0.00017361111111111112 + z * 2.2045855379188714e-05))))))
    return tl.where(small, series, (zs * em1 + zs - em1) / (zs * zs))


@triton.jit
def _sign(x):
    return tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))


@triton.jit
def _row_expert(rows, off_ptr, E, BLOCK_E: tl.constexpr):
    """Expert of each row: the number of segment ends offsets[1..E] that are <= row (empty segments skip)."""
    ke = tl.arange(0, BLOCK_E)
    ends = tl.load(off_ptr + 1 + ke, mask=ke < E, other=2147483647)
    return tl.sum((rows[:, None] >= ends[None, :]).to(tl.int32), axis=1)


@triton.jit
def _gate_terms(x, b, c, s, bb, bq, pl, pr):
    """exp_gates._pglu_lr_eval: gate and the terms its derivatives reuse (x, coefficients broadcast [M, F])."""
    u = x - b
    left = u < 0
    pe = tl.where(left, pl, pr)
    su = _sign(u)
    same = (s != 0) & (su == s)
    w = tl.where(same, s * x / bb, tl.abs(u))
    l = libdevice.log1p(w)
    z = (1.0 - pe) * l
    ex, em1 = _exprel(z)
    gate = tl.where(same, s * bq * l * ex, su * l * ex - c)
    return gate, same, su, l, z, em1, ex, pe, left


# ---- kernels -------------------------------------------------------------------------------------------------------

@triton.jit
def _coef_kernel(raw_pl_ptr, raw_pr_ptr, b_ptr, coef_ptr, E, BLOCK_E: tl.constexpr):
    """exp_gates._pglu_lr_coefficients -> [E, NCOEF] fp32."""
    k = tl.arange(0, BLOCK_E)
    m = k < E
    rl = tl.load(raw_pl_ptr + k, mask=m, other=0.0).to(tl.float32)
    rr = tl.load(raw_pr_ptr + k, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + k, mask=m, other=0.0).to(tl.float32)
    # softplus (beta 1, threshold 20, as F.softplus)
    pl = tl.where(rl > 20.0, rl, libdevice.log1p(libdevice.exp(tl.minimum(rl, 20.0))))
    pr = tl.where(rr > 20.0, rr, libdevice.log1p(libdevice.exp(tl.minimum(rr, 20.0))))
    p = tl.where(b > 0, pl, pr)
    q = 1.0 - p
    lb = libdevice.log1p(tl.abs(b))
    zb = q * lb
    small = tl.abs(zb) < 0.5
    zs = tl.where(small, 1.0, zb)
    exb = tl.where(small, _exprel_series(zb), (libdevice.exp(zs) - 1.0) / zs)
    em1b = zb * exb
    s = _sign(-b)
    c = s * lb * exb
    dc_dp = -s * lb * lb * _phi(zb, em1b)
    out = coef_ptr + k * 11
    tl.store(out + 0, p, mask=m)
    tl.store(out + 1, b, mask=m)
    tl.store(out + 2, c, mask=m)
    tl.store(out + 3, s, mask=m)
    tl.store(out + 4, 1.0 + tl.abs(b), mask=m)
    tl.store(out + 5, em1b + 1.0, mask=m)
    tl.store(out + 6, libdevice.exp(-p * lb), mask=m)
    tl.store(out + 7, lb, mask=m)
    tl.store(out + 8, dc_dp, mask=m)
    tl.store(out + 9, pl, mask=m)
    tl.store(out + 10, pr, mask=m)


@triton.jit
def _load_coef(coef_ptr, e, rmask):
    base = coef_ptr + e * 11
    b = tl.load(base + 1, mask=rmask, other=0.0)[:, None]
    c = tl.load(base + 2, mask=rmask, other=0.0)[:, None]
    s = tl.load(base + 3, mask=rmask, other=0.0)[:, None]
    bb = tl.load(base + 4, mask=rmask, other=1.0)[:, None]
    bq = tl.load(base + 5, mask=rmask, other=1.0)[:, None]
    k = tl.load(base + 6, mask=rmask, other=1.0)[:, None]
    lb = tl.load(base + 7, mask=rmask, other=0.0)[:, None]
    dc_dp = tl.load(base + 8, mask=rmask, other=0.0)[:, None]
    pl = tl.load(base + 9, mask=rmask, other=1.0)[:, None]
    pr = tl.load(base + 10, mask=rmask, other=1.0)[:, None]
    return b, c, s, bb, bq, k, lb, dc_dp, pl, pr


@triton.jit
def _fwd_kernel(y_ptr, prob_ptr, coef_ptr, off_ptr, h_ptr, N, F, E, stride_y, stride_h,
                HAS_PROB: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_F: tl.constexpr, BLOCK_E: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    rmask = rows < N
    mask = rmask[:, None] & (cols[None, :] < F)
    e = _row_expert(rows, off_ptr, E, BLOCK_E)
    b, c, s, bb, bq, k, lb, dc_dp, pl, pr = _load_coef(coef_ptr, e, rmask)
    r64 = rows.to(tl.int64)[:, None]
    yp = y_ptr + r64 * stride_y + cols[None, :]
    x = tl.load(yp, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(yp + F, mask=mask, other=0.0).to(tl.float32)
    gate = _gate_terms(x, b, c, s, bb, bq, pl, pr)[0]
    h = gate * v
    if HAS_PROB:
        h = h * tl.load(prob_ptr + rows, mask=rmask, other=0.0)[:, None]
    tl.store(h_ptr + r64 * stride_h + cols[None, :], h.to(h_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bwd_kernel(dh_ptr, y_ptr, prob_ptr, coef_ptr, off_ptr, dy_ptr, dprob_ptr, sums_ptr, N, F, E,
                stride_dh, stride_y, stride_dy,
                HAS_PROB: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_F: tl.constexpr, BLOCK_E: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < N
    e = _row_expert(rows, off_ptr, E, BLOCK_E)
    b, c, s, bb, bq, k, lb, dc_dp, pl, pr = _load_coef(coef_ptr, e, rmask)
    if HAS_PROB:
        prob = tl.load(prob_ptr + rows, mask=rmask, other=0.0)[:, None]
    r64 = rows.to(tl.int64)[:, None]
    acc_prob = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_l = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_r = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_s = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_b = tl.zeros([BLOCK_M], dtype=tl.float32)
    for f0 in range(0, F, BLOCK_F):
        cols = f0 + tl.arange(0, BLOCK_F)
        mask = rmask[:, None] & (cols[None, :] < F)
        yp = y_ptr + r64 * stride_y + cols[None, :]
        x = tl.load(yp, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(yp + F, mask=mask, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptr + r64 * stride_dh + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gate, same, su, l, z, em1, ex, pe, left = _gate_terms(x, b, c, s, bb, bq, pl, pr)
        if HAS_PROB:
            d_out = dh * prob
        else:
            d_out = dh
        d_v = d_out * gate
        dgate = d_out * v
        zp = -pe * l
        gp1 = tl.exp(zp)
        gp = tl.where(same, k * gp1, gp1)
        d_g = dgate * gp
        dyp = dy_ptr + r64 * stride_dy + cols[None, :]
        tl.store(dyp, d_g.to(dy_ptr.dtype.element_ty), mask=mask)
        tl.store(dyp + F, d_v.to(dy_ptr.dtype.element_ty), mask=mask)
        phi = _phi(z, em1)
        dg_dpe = tl.where(same, -s * bq * l * (lb * ex + l * phi), -su * l * l * phi)
        dg_dps = tl.where(same, 0.0, -dc_dp)
        dg_db = tl.where(same, tl.where(tl.abs(zp) < 0.5, -k * zp * _exprel_series(zp), k * (1.0 - gp1)), k - gp1)
        t = tl.where(mask, dgate * dg_dpe, 0.0)
        acc_prob += tl.sum(tl.where(mask, gate * v * dh, 0.0), axis=1)
        acc_l += tl.sum(tl.where(left, t, 0.0), axis=1)
        acc_r += tl.sum(tl.where(left, 0.0, t), axis=1)
        acc_s += tl.sum(tl.where(mask, dgate * dg_dps, 0.0), axis=1)
        acc_b += tl.sum(tl.where(mask, dgate * dg_db, 0.0), axis=1)
    tl.store(dprob_ptr + rows, acc_prob, mask=rmask)
    tl.store(sums_ptr + rows, acc_l, mask=rmask)
    tl.store(sums_ptr + N + rows, acc_r, mask=rmask)
    tl.store(sums_ptr + 2 * N + rows, acc_s, mask=rmask)
    tl.store(sums_ptr + 3 * N + rows, acc_b, mask=rmask)


@triton.jit
def _reduce_kernel(sums_ptr, off_ptr, raw_pl_ptr, raw_pr_ptr, b_ptr, grads_ptr, N, E, BLOCK: tl.constexpr):
    """Per expert e: fp64 sums of the per-row sums over rows offsets[e]..offsets[e+1] ->
    grads[0, e] = dL/d raw_pL, grads[1, e] = dL/d raw_pR, grads[2, e] = dL/db (exp_gates._pglu_lr_param_grads)."""
    e = tl.program_id(0)
    start = tl.load(off_ptr + e)
    end = tl.load(off_ptr + e + 1)
    a0 = tl.zeros([BLOCK], dtype=tl.float64)
    a1 = tl.zeros([BLOCK], dtype=tl.float64)
    a2 = tl.zeros([BLOCK], dtype=tl.float64)
    a3 = tl.zeros([BLOCK], dtype=tl.float64)
    for i in range(start, end, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        m = idx < end
        a0 += tl.load(sums_ptr + idx, mask=m, other=0.0).to(tl.float64)
        a1 += tl.load(sums_ptr + N + idx, mask=m, other=0.0).to(tl.float64)
        a2 += tl.load(sums_ptr + 2 * N + idx, mask=m, other=0.0).to(tl.float64)
        a3 += tl.load(sums_ptr + 3 * N + idx, mask=m, other=0.0).to(tl.float64)
    t0 = tl.sum(a0, axis=0)
    t1 = tl.sum(a1, axis=0)
    t2 = tl.sum(a2, axis=0)
    t3 = tl.sum(a3, axis=0)
    b = tl.load(b_ptr + e).to(tl.float32)
    rl = tl.load(raw_pl_ptr + e).to(tl.float64)
    rr = tl.load(raw_pr_ptr + e).to(tl.float64)
    dpl = t0 + tl.where(b > 0, t2, 0.0)
    dpr = t1 + tl.where(b > 0, 0.0, t2)
    sig_l = 1.0 / (1.0 + libdevice.exp(-rl))
    sig_r = 1.0 / (1.0 + libdevice.exp(-rr))
    tl.store(grads_ptr + e, (dpl * sig_l).to(tl.float32))
    tl.store(grads_ptr + E + e, (dpr * sig_r).to(tl.float32))
    tl.store(grads_ptr + 2 * E + e, t3.to(tl.float32))


# ---- host side -----------------------------------------------------------------------------------------------------

def _block_e(E):
    return max(16, triton.next_power_of_2(E))


def coefficients(raw_pl, raw_pr, b):
    """[E, NCOEF] fp32 coefficient table (exp_gates.pglu_lr_coefficients)."""
    E = b.numel()
    coef = torch.empty((E, NCOEF), dtype=torch.float32, device=b.device)
    _coef_kernel[(1,)](raw_pl, raw_pr, b, coef, E, BLOCK_E=_block_e(E))
    return coef


def segment_offsets(counts, device):
    """[0, c0, c0 + c1, ...] int32 on `device`: one non-blocking copy from pinned memory (no stream wait)."""
    off = torch.tensor([0, *itertools.accumulate(counts)], dtype=torch.int32, pin_memory=True)
    return off.to(device, non_blocking=True)


class WeightedPGLULR(torch.autograd.Function):
    """h = bf16(g(y_gate) * y_value * prob) for exp_pglu_lr over expert-sorted rows (segments of `counts`);
    the drop-in replacement of exp_gates._WeightedPGLULR."""

    @staticmethod
    def forward(ctx, y, prob, raw_pl, raw_pr, b, counts):
        if y.stride(-1) != 1:
            y = y.contiguous()
        N, F2 = y.shape
        F = F2 // 2
        E = len(counts)
        assert E == b.numel(), (E, b.numel())
        coef = coefficients(raw_pl, raw_pr, b)
        off = segment_offsets(counts, y.device)
        pr = prob.reshape(-1).float().contiguous() if prob is not None else coef   # coef: unused placeholder
        h = torch.empty((N, F), dtype=y.dtype, device=y.device)
        if N > 0:
            grid = (triton.cdiv(N, FWD_BLOCK_M), triton.cdiv(F, FWD_BLOCK_F))
            _fwd_kernel[grid](y, pr, coef, off, h, N, F, E, y.stride(0), h.stride(0),
                              HAS_PROB=prob is not None, BLOCK_M=FWD_BLOCK_M, BLOCK_F=FWD_BLOCK_F,
                              BLOCK_E=_block_e(E), num_warps=FWD_WARPS)
        ctx.save_for_backward(y, prob, coef, off, raw_pl, raw_pr, b)
        return h

    @staticmethod
    def backward(ctx, dh):
        y, prob, coef, off, raw_pl, raw_pr, b = ctx.saved_tensors
        if dh.stride(-1) != 1:
            dh = dh.contiguous()
        N, F2 = y.shape
        F = F2 // 2
        E = b.numel()
        pr = prob.reshape(-1).float().contiguous() if prob is not None else coef
        dy = torch.empty_like(y)
        dprob = torch.empty(N, dtype=torch.float32, device=y.device)
        sums = torch.empty((4, N), dtype=torch.float32, device=y.device)
        grads = torch.empty((3, E), dtype=torch.float32, device=y.device)
        if N > 0:
            _bwd_kernel[(triton.cdiv(N, BWD_BLOCK_M),)](
                dh, y, pr, coef, off, dy, dprob, sums, N, F, E, dh.stride(0), y.stride(0), dy.stride(0),
                HAS_PROB=prob is not None, BLOCK_M=BWD_BLOCK_M, BLOCK_F=BWD_BLOCK_F, BLOCK_E=_block_e(E),
                num_warps=BWD_WARPS)
        _reduce_kernel[(E,)](sums, off, raw_pl, raw_pr, b, grads, N, E, BLOCK=RED_BLOCK, num_warps=RED_WARPS)
        dprob = dprob.to(prob.dtype).reshape(prob.shape) if prob is not None and ctx.needs_input_grad[1] else None
        return (dy, dprob, grads[0].to(raw_pl.dtype), grads[1].to(raw_pr.dtype), grads[2].to(b.dtype), None)
