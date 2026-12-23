"""Triton kernels for the learnable gates of exp_gates.py on bf16 MLPs (the MLPs that do not run on the fused
MXFP4 kernels, e.g. the layers MXFP4_BF16_LAYERS keeps in bf16, or every layer without MXFP4).

h = bf16(gate(y_gate) * y_value * prob) and its backward, for expert-sorted rows y [N, 2F] (segments of
`counts` rows per expert), with the gate's per-expert coefficient table (exp_gates.pglu_coefficients /
bglu_coefficients / spglu_coefficients). The formulas are exp_gates._pglu_eval, _pglu_fwd, _pglu_bwd (pglu
family: exp_pglu, exp_pglu_c, exp_bglu_p{p}, exp_bglu_p{p}_c, exp_bglu_p{p}_cs) and _spglu_eval, _spglu_fwd,
_spglu_bwd (split pglu, exp_pglu_split), in fp32 from the bf16 inputs with one rounding of each output.

What changes against exp_gates' path (torch.compile'd functions on per-row tables):
  - each row finds its expert by binary search in the expert offsets and reads that expert's coefficient row;
    the reference builds a [N, 9] (or [N, 10]) fp32 table with repeat_interleave in forward and in backward;
  - forward is one kernel; backward is one kernel that writes dy, dprob and the per-row sums of the parameter
    gradients (same layout as exp_gates: pglu family [N, 2] dL/dp, dL/db, plus dL/dc with the slope shift;
    split pglu [N, 3] dL/dp0, dL/db, dL/dp1); exp_gates.segment_sum and the parameter-gradient functions then
    run unchanged. Without a learnable p (exp_bglu_p*) the dL/dp column is written as 0 (exp_gates computes it
    and drops it).
exp and log1p are libdevice's (as torch's exp / log1p); exprel and phi use exp_gates' series for |z| < 0.5.
Switched on in exp_gates with EXP_GATE_TRITON=1 (default 0).
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

KIND_PGLU, KIND_SPGLU = 0, 1


@triton.jit
def _exprel_series(z):
    """exp_gates._exprel_series: (e^z - 1) / z for |z| < 0.5 (degree 8)."""
    return 1.0 + z * (0.5 + z * (0.16666666666666666 + z * (0.041666666666666664 + z * (
        0.008333333333333333 + z * (0.001388888888888889 + z * (0.0001984126984126984 + z * (
            2.48015873015873e-05 + z * 2.7557319223985893e-06)))))))


@triton.jit
def _exprel(z):
    """exp_gates._exprel: (exprel(z), expm1(z))."""
    small = tl.abs(z) < 0.5
    zs = tl.where(small, 1.0, z)
    ex = tl.where(small, _exprel_series(z), (libdevice.exp(zs) - 1.0) / zs)
    return ex, z * ex


@triton.jit
def _phi(z, em1):
    """exp_gates._phi: (e^z (z - 1) + 1) / z^2 with em1 = expm1(z)."""
    small = tl.abs(z) < 0.5
    zs = tl.where(small, 1.0, z)
    series = 0.5 + z * (0.3333333333333333 + z * (0.125 + z * (0.03333333333333333 + z * (
        0.006944444444444444 + z * (0.0011904761904761906 + z * (0.00017361111111111112
                                                                 + z * 2.204585537918871e-05))))))
    return tl.where(small, series, (zs * em1 + zs - em1) / (zs * zs))


@triton.jit
def _expert_of(rows, offs_ptr, LOG_E: tl.constexpr, E: tl.constexpr):
    """Expert of each row: the largest e < E with offs[e] <= row (offs: [E + 1] prefix sums of the counts; empty
    experts have offs[e] == offs[e + 1] and are skipped by taking the largest)."""
    e = tl.zeros_like(rows)
    for k in tl.static_range(LOG_E):
        cand = e + (1 << (LOG_E - 1 - k))
        ok = cand < E
        start = tl.load(offs_ptr + tl.where(ok, cand, 0), mask=ok, other=0)
        e = tl.where(ok & (start <= rows), cand, e)
    return e


@triton.jit
def _coef(tab_ptr, e, j: tl.constexpr, NC: tl.constexpr):
    return tl.load(tab_ptr + e * NC + j)[:, None]


@triton.jit
def _gate_terms(x, tab_ptr, e, KIND: tl.constexpr, NC: tl.constexpr):
    """exp_gates._pglu_eval (KIND 0) / _spglu_eval (KIND 1) on fp32 x [BM, BN] -> gate and the terms the backward
    reuses: (gate, same, su, w, l, z, em1, ex, p of the element's side)."""
    if KIND == 0:
        p = _coef(tab_ptr, e, 0, NC)
        b = _coef(tab_ptr, e, 1, NC)
        c = _coef(tab_ptr, e, 2, NC)
        s = _coef(tab_ptr, e, 3, NC)
        bb = _coef(tab_ptr, e, 4, NC)
        bq = _coef(tab_ptr, e, 5, NC)
        u = x - b
        su = tl.where(u > 0, 1.0, tl.where(u < 0, -1.0, 0.0))
        same = (s != 0) & (su == s)
        w = tl.where(same, s * x / bb, tl.abs(u))
        l = libdevice.log1p(w)
        z = (1.0 - p) * l
        ex, em1 = _exprel(z)
        gate = tl.where(same, s * bq * l * ex, su * l * ex - c)
        pside = p
    else:
        p0 = _coef(tab_ptr, e, 0, NC)
        p1 = _coef(tab_ptr, e, 1, NC)
        b = _coef(tab_ptr, e, 2, NC)
        c = _coef(tab_ptr, e, 3, NC)
        s = _coef(tab_ptr, e, 4, NC)
        bb = _coef(tab_ptr, e, 5, NC)
        bq = _coef(tab_ptr, e, 6, NC)
        us = (x - b) * s
        same = us > 0
        w = tl.where(same, s * x / bb, -us)
        l = libdevice.log1p(w)
        pside = tl.where(same, p0, p1)
        z = (1.0 - pside) * l
        ex, em1 = _exprel(z)
        gate = tl.where(same, s * bq * l * ex, -s * l * ex - c)
        su = s
    return gate, same, su, w, l, z, em1, ex


@triton.jit
def _fwd_kernel(y_ptr, prob_ptr, tab_ptr, offs_ptr, cc_ptr, h_ptr, N, F,
                KIND: tl.constexpr, NC: tl.constexpr, E: tl.constexpr, LOG_E: tl.constexpr,
                HAS_PROB: tl.constexpr, HAS_C: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    mr = rows < N
    mask = mr[:, None] & (cols < F)[None, :]
    e = _expert_of(tl.where(mr, rows, 0), offs_ptr, LOG_E, E)
    r64 = rows.to(tl.int64)[:, None]
    g = tl.load(y_ptr + r64 * (2 * F) + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    v = tl.load(y_ptr + r64 * (2 * F) + F + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    gate = _gate_terms(g, tab_ptr, e, KIND, NC)[0]
    if HAS_C:
        gate = gate + tl.load(cc_ptr + e)[:, None] * g
    t = gate * v
    if HAS_PROB:
        t = t * tl.load(prob_ptr + rows, mask=mr, other=0.0).to(tl.float32)[:, None]
    tl.store(h_ptr + r64 * F + cols[None, :], t.to(h_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bwd_kernel(y_ptr, dh_ptr, prob_ptr, tab_ptr, offs_ptr, cc_ptr, dy_ptr, dprob_ptr, sums_ptr, N, F,
                KIND: tl.constexpr, NC: tl.constexpr, E: tl.constexpr, LOG_E: tl.constexpr,
                HAS_PROB: tl.constexpr, HAS_C: tl.constexpr, NEED_P: tl.constexpr, NS: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    mr = rows < N
    e = _expert_of(tl.where(mr, rows, 0), offs_ptr, LOG_E, E)
    r64 = rows.to(tl.int64)[:, None]
    if HAS_PROB:
        pr = tl.load(prob_ptr + rows, mask=mr, other=0.0).to(tl.float32)[:, None]
    else:
        pr = tl.full((BM, 1), 1.0, tl.float32)
    if HAS_C:
        cc = tl.load(cc_ptr + e)[:, None]
    if KIND == 0:
        s = _coef(tab_ptr, e, 3, NC)
        bq = _coef(tab_ptr, e, 5, NC)
        k = _coef(tab_ptr, e, 6, NC)
        lb = _coef(tab_ptr, e, 7, NC)
        dc_dp = _coef(tab_ptr, e, 8, NC)
        p0 = _coef(tab_ptr, e, 0, NC)
    else:
        p0 = _coef(tab_ptr, e, 0, NC)
        s = _coef(tab_ptr, e, 4, NC)
        bq = _coef(tab_ptr, e, 6, NC)
        k = _coef(tab_ptr, e, 7, NC)
        lb = _coef(tab_ptr, e, 8, NC)
        dc_dp = _coef(tab_ptr, e, 9, NC)
    acc_prob = tl.zeros((BM,), tl.float32)
    acc0 = tl.zeros((BM,), tl.float32)
    acc1 = tl.zeros((BM,), tl.float32)
    acc2 = tl.zeros((BM,), tl.float32)
    for n0 in range(0, F, BN):
        cols = n0 + tl.arange(0, BN)
        mask = mr[:, None] & (cols < F)[None, :]
        g = tl.load(y_ptr + r64 * (2 * F) + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        v = tl.load(y_ptr + r64 * (2 * F) + F + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptr + r64 * F + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        gate, same, su, w, l, z, em1, ex = _gate_terms(g, tab_ptr, e, KIND, NC)
        if HAS_C:
            gate = gate + cc * g
        d_out = dh * pr
        d_v = d_out * gate
        dgate = d_out * v
        gp1 = (em1 + 1.0) / (1.0 + w)
        gp = tl.where(same, k * gp1, gp1)
        if HAS_C:
            gp = gp + cc
        d_g = dgate * gp
        tl.store(dy_ptr + r64 * (2 * F) + cols[None, :], d_g.to(dy_ptr.dtype.element_ty), mask=mask)
        tl.store(dy_ptr + r64 * (2 * F) + F + cols[None, :], d_v.to(dy_ptr.dtype.element_ty), mask=mask)
        acc_prob += tl.sum(gate * v * dh, axis=1)
        zp = -p0 * l
        dg_db = tl.where(same, tl.where(tl.abs(zp) < 0.5, -k * zp * _exprel_series(zp), k * (1.0 - gp1)),
                         k - gp1)
        acc1 += tl.sum(tl.where(mask, dgate * dg_db, 0.0), axis=1)
        if KIND == 0:
            if NEED_P:
                phi = _phi(z, em1)
                dg_dp = tl.where(same, -s * bq * l * (lb * ex + l * phi), -su * l * l * phi - dc_dp)
                acc0 += tl.sum(tl.where(mask, dgate * dg_dp, 0.0), axis=1)
            if HAS_C:
                acc2 += tl.sum(dgate * g, axis=1)
        else:
            l2phi = l * l * _phi(z, em1)
            dg_dp0 = tl.where(same, -s * bq * (lb * l * ex + l2phi), -dc_dp)
            dg_dp1 = tl.where(same, 0.0, s * l2phi)
            acc0 += tl.sum(tl.where(mask, dgate * dg_dp0, 0.0), axis=1)
            acc2 += tl.sum(tl.where(mask, dgate * dg_dp1, 0.0), axis=1)
    tl.store(dprob_ptr + rows, acc_prob, mask=mr)
    rs = rows.to(tl.int64) * NS
    tl.store(sums_ptr + rs, acc0, mask=mr)
    tl.store(sums_ptr + rs + 1, acc1, mask=mr)
    if NS == 3:
        tl.store(sums_ptr + rs + 2, acc2, mask=mr)


def _offsets(counts, device):
    import itertools
    from megatron.core.exp_gates import device_ints
    return device_ints([0, *itertools.accumulate(counts)], device, torch.int32)


def _common(y, prob, table, counts):
    E = table.shape[0]
    assert len(counts) == E, (len(counts), E)
    log_e = max(1, (E - 1).bit_length())
    return E, log_e, _offsets(counts, y.device), table.contiguous().float()


FWD_BM, FWD_BN, BWD_BM, BWD_BN = 16, 128, 16, 128


def gate_fwd(y, prob, table, counts, kind, cc=None):
    """h [N, F] in y.dtype. y [N, 2F] (gate half, value half), prob [N, 1] / [N] or None, table [E, NC] fp32
    per-expert coefficients, counts: rows per expert (python ints, sum N), cc [E] slope shift or None."""
    y = y.contiguous()
    N, F = y.shape[0], y.shape[1] // 2
    h = torch.empty(N, F, dtype=y.dtype, device=y.device)
    if N == 0:
        return h
    E, log_e, offs, tab = _common(y, prob, table, counts)
    pr = prob.reshape(-1).contiguous() if prob is not None else y
    ccf = cc.float().contiguous() if cc is not None else tab
    grid = (triton.cdiv(N, FWD_BM), triton.cdiv(F, FWD_BN))
    _fwd_kernel[grid](y, pr, tab, offs, ccf, h, N, F, KIND=kind, NC=tab.shape[1], E=E, LOG_E=log_e,
                      HAS_PROB=prob is not None, HAS_C=cc is not None, BM=FWD_BM, BN=FWD_BN)
    return h


def gate_bwd(dh, y, prob, table, counts, kind, cc=None, need_p=True):
    """(dy [N, 2F] y.dtype, dprob [N, 1] fp32, sums [N, NS] fp32): the outputs of exp_gates.pglu_bwd_rows /
    spglu_bwd_rows. NS = 3 for split pglu and for the pglu family with a slope shift, else 2."""
    y, dh = y.contiguous(), dh.contiguous()
    N, F = y.shape[0], y.shape[1] // 2
    ns = 3 if (kind == KIND_SPGLU or cc is not None) else 2
    dy = torch.empty_like(y)
    dprob = torch.empty(N, 1, dtype=torch.float32, device=y.device)
    sums = torch.empty(N, ns, dtype=torch.float32, device=y.device)
    if N == 0:
        return dy, dprob, sums
    E, log_e, offs, tab = _common(y, prob, table, counts)
    pr = prob.reshape(-1).contiguous() if prob is not None else y
    ccf = cc.float().contiguous() if cc is not None else tab
    grid = (triton.cdiv(N, BWD_BM),)
    _bwd_kernel[grid](y, dh, pr, tab, offs, ccf, dy, dprob, sums, N, F, KIND=kind, NC=tab.shape[1], E=E,
                      LOG_E=log_e, HAS_PROB=prob is not None, HAS_C=cc is not None,
                      NEED_P=bool(need_p) or kind == KIND_SPGLU, NS=ns, BM=BWD_BM, BN=BWD_BN)
    return dy, dprob, sums
