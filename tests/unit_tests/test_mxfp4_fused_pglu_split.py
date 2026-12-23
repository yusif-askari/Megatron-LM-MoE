"""Split pglu (exp_pglu_split; megatron/core/exp_gates.py ExpPGLUSplit) in the MLP and on the fused MXFP4 kernels
(ALTO fused_spglu.py). Per expert: p_L = softplus(rho_L), p_R = softplus(rho_R), b;
    gate'(g) = (1 + (b - g))^-p_L for g < b,  (1 + (g - b))^-p_R for g >= b,
    gate(g)  = H(g - b) - H(-b),  H(u) = F_{p_L}(u) for u < 0, F_{p_R}(u) for u >= 0,
    F_p(u)   = sign(u) ((1 + |u|)^(1-p) - 1) / (1 - p),
    h = bf16(gate(y_gate) * y_value * prob).

Every comparison of accuracy is against an fp64 autograd truth of these formulas.
A. Math (no quantization): exp_gates.ExpPGLUSplit.weighted_glu (the fp32 reference) against the fp64 truth.
B. The two kernels alone against the fp64 truth, from the same bf16 y and fp32 dh: h, dy, d(prob), dL/drho_L,
   dL/drho_R, dL/db. The same against the first version of the kernels (fused_swiglu.py with GATE=3). And with
   rho_L = rho_R: the split kernels against the pglu kernels (GATE=1), which compute the same function then
   (dL/drho of pglu = dL/drho_L + dL/drho_R).
C. MXFP4 routed MLP (1.5B and 5B shapes, 16 experts with uneven counts) and dense MLP, stochastic rounding off:
   fused kernels against the fused forward with the reference backward on fp32 dh, against the unfused path
   (ALTO GEMMs + exp_gates), row maps against padded copies.
D. Time at the 5B shape, 64 local experts: SwiGLU, pglu and split pglu kernels and fused MLPs; registers of the
   compiled kernels.

Run: ALTO_DIR=... python tests/unit_tests/test_mxfp4_fused_pglu_split.py out.json  (one gfx950 GPU); part A alone
on any device: python tests/unit_tests/test_mxfp4_fused_pglu_split.py --math-only [cpu]; SPGLU_TEST_PARTS=AB in the
environment: parts A and B only."""
import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

from megatron.core import exp_gates

# per expert (cycled): p = 1 exactly on one or both sides, p close to 1, equal and very different exponents,
# b = 0, b < 0, b > 0
PL_VALS = [1.0, 0.3, 2.5, 1.0001, 0.999, 1.6, 0.05, 4.0]
PR_VALS = [1.0, 1.7, 0.4, 0.999, 2.0, 1.6, 3.0, 0.2]
B_VALS = [1.0, 0.0, -0.7, 3.0, 1.3, 0.25, -2.0, 6.0]


def _g64(t, p):
    """F_p(t) for t >= 0 in fp64: l exprel((1 - p) l), l = ln(1 + t)."""
    l = torch.log1p(t)
    z = (1.0 - p) * l
    small = z.abs() < 1e-6
    zs = torch.where(small, torch.ones_like(z), z)
    return l * torch.where(small, 1.0 + z * (0.5 + z / 6.0), torch.expm1(zs) / zs)


def _h64(u, pl, pr):
    """H(u) in fp64: F_{p_R}(u) for u >= 0, F_{p_L}(u) = -F_{p_L}(-u) for u < 0. torch.where routes the gradient,
    so autograd gives the slope 1 at u = 0 (sign(u) ln(1 + |u|) would give 0 there)."""
    zero = torch.zeros_like(u)
    return torch.where(u >= 0, _g64(torch.where(u >= 0, u, zero), pr), -_g64(torch.where(u < 0, -u, zero), pl))


def truth(y, prob_rows, rl_rows, rr_rows, b_rows, dh):
    """fp64 autograd of sum(h * dh), h = (H(g - b) - H(-b)) * v * prob with per-row rho_L, rho_R, b and prob
    ([N, 1] each). Returns h and the gradients (dy, dprob rows, drho_L rows, drho_R rows, db rows)."""
    leaves = [t.double().detach().requires_grad_() for t in (y, prob_rows, rl_rows, rr_rows, b_rows)]
    y64, pr, rl, rr, br = leaves
    g, v = y64.chunk(2, -1)
    pl, prr = F.softplus(rl), F.softplus(rr)
    h = (_h64(g - br, pl, prr) - _h64(-br, pl, prr)) * v * pr
    (h * dh.double()).sum().backward()
    return h.detach(), [t.grad for t in leaves]


def rel(a, r):
    return ((a.double() - r.double()).norm() / r.double().norm().clamp_min(1e-300)).item()


def max_rel(a, r):
    return ((a.double() - r.double()).abs() / r.double().abs().clamp_min(1e-30)).max().item()


def vals(v, E, dev):
    return torch.tensor(v, device=dev)[torch.arange(E, device=dev) % len(v)]


def inv_softplus(p):
    return torch.log(torch.expm1(p))


def gate_module(E, dev, pl=None, pr=None, b=None):
    m = exp_gates.ExpPGLUSplit(num_local_experts=E).to(dev)
    with torch.no_grad():
        m.raw_p_l.copy_(inv_softplus(vals(PL_VALS, E, dev) if pl is None else pl))
        m.raw_p_r.copy_(inv_softplus(vals(PR_VALS, E, dev) if pr is None else pr))
        m.b.copy_(vals(B_VALS, E, dev) if b is None else b)
    return m


# ------------------------------------------------------------------------------------------------ A. math
def part_a(dev):
    res, ok = {}, True
    for label, counts, seed in (("16 experts, F=704", [0, 5, 37, 128, 300, 100, 248, 129, 64, 31, 400, 70, 1, 255,
                                                         113, 300], 0), ("1 expert (dense), F=704", [2048], 1)):
        gen = torch.Generator(device=dev).manual_seed(seed)
        n, E, f = sum(counts), len(counts), 704
        y = (torch.randn(n, 2 * f, device=dev, generator=gen) * 2.0).bfloat16()
        y[:, :f] = (y[:, :f].float() * torch.rand(n, 1, device=dev, generator=gen).mul(4)).bfloat16()   # wide |g|
        prob = torch.rand(n, 1, device=dev, generator=gen) * 0.3
        dh = (torch.randn(n, f, device=dev, generator=gen) * 1e-2).bfloat16()
        if E == 1:
            gm = gate_module(1, dev, torch.tensor([0.6], device=dev), torch.tensor([1.8], device=dev),
                             torch.tensor([1.3], device=dev))
        else:
            gm = gate_module(E, dev)
        cnt = torch.as_tensor(counts, device=dev)
        rows = lambda t: torch.repeat_interleave(t.detach(), cnt).unsqueeze(-1)
        h_t, (dy_t, dpr_t, dl_t, dr_t, db_t) = truth(y, prob, rows(gm.raw_p_l), rows(gm.raw_p_r), rows(gm.b), dh)
        seg = lambda t: exp_gates.segment_sum(t, counts).squeeze(-1)
        yy, pr = y.detach().requires_grad_(), prob.detach().requires_grad_()
        h = gm.weighted_glu(yy, pr, counts)
        h.backward(dh)
        r = {"g_equal_b_elements": int((y[:, :f].float() == rows(gm.b)).sum()),
             "h_mismatch_vs_rounded_truth": int((h != h_t.to(torch.bfloat16)).sum()), "h_elements": h.numel(),
             "h_rel_err": rel(h, h_t),
             "dy_mismatch_vs_rounded_truth": int((yy.grad != dy_t.to(torch.bfloat16)).sum()),
             "dy_rel_err": rel(yy.grad, dy_t),
             "dprob_rel_err": rel(pr.grad, dpr_t), "d_rho_l_rel_err": rel(gm.raw_p_l.grad, seg(dl_t)),
             "d_rho_r_rel_err": rel(gm.raw_p_r.grad, seg(dr_t)), "d_b_rel_err": rel(gm.b.grad, seg(db_t)),
             "d_rho_l_max_rel_err_per_expert": max_rel(gm.raw_p_l.grad, seg(dl_t)),
             "d_rho_r_max_rel_err_per_expert": max_rel(gm.raw_p_r.grad, seg(dr_t)),
             "d_b_max_rel_err_per_expert": max_rel(gm.b.grad, seg(db_t))}
        ok_case = (r["dprob_rel_err"] < 1e-5 and r["d_rho_l_rel_err"] < 1e-5 and r["d_rho_r_rel_err"] < 1e-5
                   and r["d_b_rel_err"] < 1e-5 and r["h_mismatch_vs_rounded_truth"] < 1e-3 * h.numel()
                   and r["dy_mismatch_vs_rounded_truth"] < 2e-3 * h.numel())
        r["pass"] = bool(ok_case)
        ok &= ok_case
        res[label] = r
    # the gate alone at p_L = p_R: the same function as exp_pglu (fp32 references of both)
    E, f = 8, 256
    x = (torch.randn(E * 16, f, device=dev, generator=torch.Generator(device=dev).manual_seed(3)) * 4.0)
    p, b = vals(PL_VALS, E, dev), vals(B_VALS, E, dev)
    gs = gate_module(E, dev, p, p, b)
    gp = exp_gates.ExpPGLU(num_local_experts=E).to(dev)
    with torch.no_grad():
        gp.raw_p.copy_(inv_softplus(p))
        gp.b.copy_(b)
    with torch.no_grad():
        a, c = gs(x, [16] * E).double(), gp(x, [16] * E).double()
    res["gate at p_L = p_R against exp_pglu (fp32 references), rel"] = rel(a, c)
    ok &= rel(a, c) < 1e-6
    return res, ok


def part_bcd():
    from megatron.core import mxfp4_alto
    from megatron.core import mxfp4_emulation as emu
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(0)
    keep, res, ok = [], {}, True
    A = mxfp4_alto._alto()                 # puts ALTO_DIR on sys.path
    from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_spglu as SP      # the split pglu kernels
    from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_swiglu as FS     # SwiGLU, pglu (and the first GATE=3)
    # The comparisons below take the bf16-rounded fc1 result as the common input of the fused kernels and of the
    # reference paths, so the forward kernel runs with ALTO_FWD_FC1_FP32=0 here (the default 1 computes h from the
    # fp32 fc1 result, which the reference paths do not have). The times are those of ALTO_FWD_FC1_FP32=0 too.
    mxfp4_alto.fused_gate_settings(fwd_fc1_fp32=0)

    def operands(m, d, f, n_exp, weighted=True):
        T = sum(m)
        x = torch.randn(T, d, device=dev, generator=gen).bfloat16()
        p = torch.rand(T, 1, device=dev, generator=gen) * 0.3 if weighted else None
        w1 = [(torch.randn(2 * f, d, device=dev, generator=gen) * d ** -0.5 * 2).bfloat16() for _ in range(n_exp)]
        w2 = [(torch.randn(d, f, device=dev, generator=gen) * f ** -0.5).bfloat16() for _ in range(n_exp)]
        dout = (torch.randn(T, d, device=dev, generator=gen) * 1e-3).bfloat16()
        return x, p, w1, w2, dout

    def kernel_operands(m, x, p, w1, w2, dout, use_sr):
        rows_, idx, tp = mxfp4_alto._layout(m, dev)
        src = mxfp4_alto._src_rows(rows_, tp)
        hh = mxfp4_alto._h_bf16(dev)
        xq, xsc, _, _ = A.dual_quantize(x, hh, use_sr=False, src_rows=src)
        w1q, w1sc = mxfp4_alto._stack_tile(w1, "fc1")
        w2q, w2sc = mxfp4_alto._stack_tile(w2, "fc2")
        dq, dsc, _, _ = A.dual_quantize(dout, hh, use_sr=use_sr, src_rows=src)
        return idx, src, hh, xq, xsc, w1q, w1sc, w2q, w2sc, dq, dsc, p.reshape(-1).contiguous()

    # ---------------------------------------------------------------- B. the two kernels against the fp64 truth
    m = [0, 5, 37, 128, 300, 1000, 2048, 129, 64, 31, 4000, 700, 1, 255, 513, 3000]
    E, d, f = len(m), 640, 704
    x, p, w1, w2, dout = operands(m, d, f, E)
    emu.set_backend("alto", "alto", "alto")
    emu.new_step()
    idx, src, hh, xq, xsc, w1q, w1sc, w2q, w2sc, dq, dsc, pp = kernel_operands(m, x, p, w1, w2, dout, False)
    rl, rr = inv_softplus(vals(PL_VALS, E, dev)), inv_softplus(vals(PR_VALS, E, dev))
    b = vals(B_VALS, E, dev)
    dh = A.ops.mxfp4_grouped_gemm_backward_inputs(
        grad_output=dq, expert_weights=w2q, expert_indices=idx, go_scales=dsc, expert_weight_scales=w2sc,
        trans_weights=True, use_2dblock_x=False, use_2dblock_w=True, k_pack_w=False, output_dtype=torch.float32)
    live = src >= 0
    er = idx.long()
    prow = torch.zeros(idx.shape[0], 1, device=dev).masked_scatter_(live.unsqueeze(-1), pp[src[live].long()])
    esum = lambda t: torch.zeros(E, dtype=torch.float64, device=dev).index_add_(0, er, t.squeeze(-1))
    n_live = int(live.sum()) * f

    def kernels_vs_truth(rl_, rr_, b_):
        y, _, _, _, _, h = SP.fc1_spglu_quant(xq, xsc, w1q, w1sc, idx, pp, hh, src_rows=src, spglu=(rl_, rr_, b_),
                                              store_h=True)
        out = SP.fc2_dgrad_spglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, hh, use_sr=False, src_rows=src,
                                     spglu=(rl_, rr_, b_), store_dy=True)
        dpp, d_l, d_r, d_b, dy = out[4], out[5], out[6], out[7], out[8]
        row = lambda t: t[er].unsqueeze(-1)
        h_t, (dy_t, dpr_t, dl_t, dr_t, db_t) = truth(y, prow, row(rl_), row(rr_), row(b_), dh)
        dpp_t = torch.zeros(sum(m), dtype=torch.float64, device=dev).index_copy_(0, src[live].long(),
                                                                                  dpr_t.squeeze(-1)[live])
        r = {"rows": int(live.sum()),
             "g_equal_b_elements": int((y[live, :f].float() == row(b_)[live]).sum()),
             "h_mismatch_vs_rounded_truth": int((h[live] != h_t.to(torch.bfloat16)[live]).sum()),
             "h_elements": n_live, "h_rel_err": rel(h[live], h_t[live]),
             "dy_mismatch_vs_rounded_truth": int((dy[live] != dy_t.to(torch.bfloat16)[live]).sum()),
             "dy_elements": 2 * n_live, "dy_rel_err": rel(dy[live], dy_t[live]),
             "dprob_rel_err": rel(dpp, dpp_t),
             "d_rho_l_rel_err": rel(d_l, esum(dl_t)), "d_rho_r_rel_err": rel(d_r, esum(dr_t)),
             "d_b_rel_err": rel(d_b, esum(db_t)),
             "d_rho_l_max_rel_err_per_expert": max_rel(d_l, esum(dl_t)),
             "d_rho_r_max_rel_err_per_expert": max_rel(d_r, esum(dr_t)),
             "d_b_max_rel_err_per_expert": max_rel(d_b, esum(db_t)),
             "nonfinite": int((~torch.isfinite(h.float())).sum() + (~torch.isfinite(dy.float())).sum()
                              + (~torch.isfinite(torch.stack([d_l, d_r, d_b]))).sum())}
        good = (r["nonfinite"] == 0 and r["h_mismatch_vs_rounded_truth"] < 1e-3 * n_live
                and r["dy_mismatch_vs_rounded_truth"] < 2e-3 * n_live and r["dprob_rel_err"] < 1e-5
                and r["d_rho_l_rel_err"] < 5e-5 and r["d_rho_r_rel_err"] < 5e-5 and r["d_b_rel_err"] < 5e-5)
        r["pass"] = bool(good)
        return r, good, (y, h, dy, dpp, d_l, d_r, d_b)

    r, ok_b, (y, h, dy, dpp, d_l, d_r, d_b) = kernels_vs_truth(rl, rr, b)
    # the same operands through the first version of the split pglu kernels (fused_swiglu.py, GATE=3): the per-element
    # code is the same, the per-expert scalars are computed with other series / logarithm forms
    y3, _, _, _, _, h3 = FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, hh, src_rows=src, spglu=(rl, rr, b),
                                             store_h=True)
    o3 = FS.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y3, pp, hh, use_sr=False, src_rows=src, spglu=(rl, rr, b),
                                 store_dy=True)
    r["against fused_swiglu.py GATE=3"] = {
        "y_mismatch": int((y != y3).sum()), "h_mismatch": int((h[live] != h3[live]).sum()),
        "dy_mismatch": int((dy[live] != o3[8][live]).sum()),
        "dprob_rel": rel(dpp, o3[4]), "d_rho_l_rel": rel(d_l, o3[5]), "d_rho_r_rel": rel(d_r, o3[6]),
        "d_b_rel": rel(d_b, o3[7])}
    res["B_kernels_vs_fp64_truth (5b shape, 16 experts)"] = r
    print("B", json.dumps(r), "PASS" if ok_b else "FAIL", flush=True)
    ok &= ok_b
    # the same with the signs of b flipped (the exponent of the side of 0 is then the other parameter)
    r, ok_b, _ = kernels_vs_truth(rl, rr, -b)
    res["B_kernels_vs_fp64_truth, b -> -b"] = r
    print("B (b -> -b)", json.dumps(r), "PASS" if ok_b else "FAIL", flush=True)
    ok &= ok_b
    # rho_L = rho_R: the pglu kernels (GATE=1) compute the same function
    r, ok_b, (y, h, dy, dpp, d_l, d_r, d_b) = kernels_vs_truth(rl, rl, b)
    yp, _, _, _, _, hp = FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, hh, src_rows=src, pglu=(rl, b),
                                             store_h=True)
    outp = FS.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, yp, pp, hh, use_sr=False, src_rows=src, pglu=(rl, b),
                                   store_dy=True)
    r["against the pglu kernels (GATE=1)"] = c = {
        "y_mismatch": int((y != yp).sum()), "h_mismatch": int((h[live] != hp[live]).sum()),
        "dy_mismatch": int((dy[live] != outp[7][live]).sum()), "dprob_rel": rel(dpp, outp[4]),
        "d_rho_l_plus_d_rho_r_vs_d_rho_rel": rel(d_l.double() + d_r.double(), outp[5]), "d_b_rel": rel(d_b, outp[6])}
    ok_b &= (c["y_mismatch"] == 0 and c["h_mismatch"] < 1e-3 * n_live and c["dy_mismatch"] < 2e-3 * n_live
             and c["dprob_rel"] < 1e-5 and c["d_rho_l_plus_d_rho_r_vs_d_rho_rel"] < 5e-5 and c["d_b_rel"] < 5e-5)
    r["pass"] = bool(ok_b)
    res["B_kernels_vs_fp64_truth, rho_L = rho_R"] = r
    print("B (rho_L = rho_R)", json.dumps(r), "PASS" if ok_b else "FAIL", flush=True)
    ok &= ok_b
    emu.end_step()
    if os.environ.get("SPGLU_TEST_PARTS") == "AB":       # kernel accuracy only (e.g. one run per ALTO_SPGLU_OPT)
        return res, ok

    # ---------------------------------------------------------------------------------------- C. the MLP paths
    def unfused(x, m, p, w1, w2, gm):
        y = emu.grouped_linear(x, m, w1, "alto", "alto")
        return emu.grouped_linear(gm.weighted_glu(y, p, m), m, w2, "alto", "alto")

    def fused(x, m, p, w1, w2, gm):
        mxfp4_alto.FUSED_MLP_BWD = True
        return mxfp4_alto.fused_swiglu_mlp(x, m, p, w1, w2, gate=gm)

    def fused_fwd_only(x, m, p, w1, w2, gm):
        mxfp4_alto.FUSED_MLP_BWD = False      # read in backward(); the next fused() call turns it on again
        return mxfp4_alto.fused_swiglu_mlp(x, m, p, w1, w2, gate=gm)

    def padded(fn):
        def g(*a):
            mxfp4_alto.ROW_MAP = False
            try:
                return fn(*a)
            finally:
                mxfp4_alto.ROW_MAP = True
        return g

    def run(fn, x, m, p, w1, w2, gm, dout):
        emu.set_backend("alto", "alto", "alto")
        xs = x.detach().clone().requires_grad_()
        ps = p.detach().clone().requires_grad_() if p is not None else None
        w1s = [w.detach().clone().requires_grad_() for w in w1]
        w2s = [w.detach().clone().requires_grad_() for w in w2]
        for t in gm.parameters():
            t.grad = None
        keep.extend(w1s + w2s)
        o = fn(xs, m, ps, w1s, w2s, gm)
        o.backward(dout)
        r = {"out": o.detach(), "dx": xs.grad, "dw1": torch.stack([w.grad for w in w1s]),
             "dw2": torch.stack([w.grad for w in w2s])}
        r.update({"d_" + n: t.grad.clone() for n, t in gm.named_parameters()})
        if ps is not None:
            r["dprobs"] = ps.grad
        return r

    def cmp(a, b_, keys=None):
        return {k: {"mismatch": int((a[k].float() != b_[k].float()).sum()), "n": a[k].numel(),
                    "rel": rel(a[k], b_[k])} for k in (keys or a)}

    for name, (d, f) in {"1.5b (latent 384, expert 448)": (384, 448), "3b (latent 512, expert 576)": (512, 576),
                         "5b (latent 640, expert 704)": (640, 704)}.items():
        r = {}
        x, p, w1, w2, dout = operands(m, d, f, len(m))
        gm = gate_module(len(m), dev)
        emu._FORCE_RNE = True
        emu.new_step()
        a = run(fused, x, m, p, w1, w2, gm, dout)
        a1 = run(fused_fwd_only, x, m, p, w1, w2, gm, dout)
        ap = run(padded(fused), x, m, p, w1, w2, gm, dout)
        u = run(unfused, x, m, p, w1, w2, gm, dout)
        # dense / shared expert: one expert, rows a multiple of 128 (no padding)
        md = [4096]
        xd, _, w1d, w2d, doutd = operands(md, d, f, 1, weighted=False)
        gd = gate_module(1, dev, torch.tensor([0.6], device=dev), torch.tensor([1.8], device=dev),
                         torch.tensor([1.3], device=dev))
        ad = run(lambda x_, m_, p_, w1_, w2_, g_: mxfp4_alto.fused_swiglu_dense(x_, w1_[0], w2_[0], gate=g_),
                 xd, md, None, w1d, w2d, gd, doutd)
        ud = run(lambda x_, m_, p_, w1_, w2_, g_: emu.linear(
                     g_.weighted_glu(emu.linear(x_, w1_[0], "alto", "alto"), None), w2_[0], "alto", "alto"),
                 xd, md, None, w1d, w2d, gd, doutd)
        emu.end_step()
        emu._FORCE_RNE = False
        r["routed: fused vs fused_fwd_only (same forward; fp32-dh backward: kernel vs exp_gates)"] = c1 = cmp(a, a1)
        r["routed: fused vs unfused (exp_gates on ALTO GEMMs; its dh is bf16)"] = c2 = cmp(a, u)
        r["routed: row maps vs padded copies (fused)"] = c3 = cmp(a, ap)
        r["dense: fused vs unfused"] = c6 = cmp(ad, ud)
        ok_c = (c1["out"]["mismatch"] == 0 and all(v["rel"] < 1e-3 for v in c1.values())
                and c2["out"]["rel"] < 1e-2 and c6["out"]["rel"] < 1e-2      # other entries: reported only
                # row maps vs padded copies: the two layouts are tuned separately, so the tiles and with them the
                # fp32 summation order of the row / expert sums can differ
                and all(v["mismatch"] == 0 if k in ("out", "dx", "dw1", "dw2") else v["rel"] < 1e-5
                        for k, v in c3.items()))
        r["pass"] = bool(ok_c)
        ok &= ok_c

        if d == 640:
            # ---- D. time: 64 local experts, routed rows per GPU per micro-batch as in the 5B runs
            def timed(fn, warm=5, iters=20):
                for _ in range(warm):
                    fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(iters):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
                return statistics.median(ts)

            def compiled(k):
                """{id: (num_warps, registers, spills)} of the kernel's compiled variants."""
                out = {}
                try:
                    for cache in k.fn.device_caches.values():
                        for ck in cache[0].values():
                            out[id(ck)] = (ck.metadata.num_warps, ck.n_regs, ck.n_spills)
                except Exception as e:  # noqa: BLE001
                    out["unavailable"] = repr(e)
                return out

            T = 98304
            wts = torch.exp(0.8 * torch.randn(64, generator=torch.Generator().manual_seed(1)))
            mt = torch.multinomial(wts / wts.sum(), T, replacement=True,
                                   generator=torch.Generator().manual_seed(2)).bincount(minlength=64).tolist()
            x, p, w1, w2, dout = operands(mt, d, f, 64)
            gsp = gate_module(64, dev, vals([1.0, 0.7, 1.4, 2.0], 64, dev), vals([1.3, 1.0, 0.6, 2.0], 64, dev),
                              vals([1.0, 0.5, 2.0, -0.5], 64, dev))
            gp = exp_gates.ExpPGLU(num_local_experts=64).to(dev)
            with torch.no_grad():
                gp.raw_p.copy_(inv_softplus(vals([1.0, 0.7, 1.4, 2.0], 64, dev)))
                gp.b.copy_(vals([1.0, 0.5, 2.0, -0.5], 64, dev))
            xs, ps = x.clone().requires_grad_(), p.clone().requires_grad_()
            w1s = [w.clone().requires_grad_() for w in w1]
            w2s = [w.clone().requires_grad_() for w in w2]
            emu.set_backend("alto", "alto", "alto")
            emu.new_step()
            mxfp4_alto.FUSED_MLP_BWD = True
            idx, src, hh, xq, xsc, w1q, w1sc, w2q, w2sc, dq, dsc, pp = kernel_operands(mt, x, p, w1, w2, dout, True)
            det = lambda *t: tuple(v.detach() for v in t)
            sp_kw = dict(spglu=det(gsp.raw_p_l, gsp.raw_p_r, gsp.b))
            # pglu_split: fused_spglu.py; pglu_split_gate3: the first version (fused_swiglu.py with GATE=3)
            kw = {"swiglu": {}, "pglu": dict(pglu=det(gp.raw_p, gp.b)), "pglu_split": sp_kw, "pglu_split_gate3": sp_kw}
            fs_mod = (FS.fc1_swiglu_quant, FS.fc2_dgrad_swiglu_bwd, FS._fc1_swiglu_quant_kernel,
                      FS._fc2_dgrad_swiglu_bwd_kernel)
            sp_mod = (SP.fc1_spglu_quant, SP.fc2_dgrad_spglu_bwd, SP._fc1_spglu_quant_kernel,
                      SP._fc2_dgrad_spglu_bwd_kernel)
            mod = {label: sp_mod if label == "pglu_split" else fs_mod for label in kw}
            y1 = {}
            for label, k in kw.items():
                # first calls: the autotuner compiles every tile configuration of this gate
                f1, f2, K1, K2 = mod[label]
                s1, s2 = compiled(K1), compiled(K2)
                y1[label] = f1(xq, xsc, w1q, w1sc, idx, pp, hh, src_rows=src, **k)[0]
                f2(dq, dsc, w2q, w2sc, idx, y1[label], pp, hh, use_sr=True, src_rows=src, **k)
                torch.cuda.synchronize()
                r[f"kernel_configs_{label}"] = {"fc1": str(K1.best_config), "bwd": str(K2.best_config)}
                r[f"kernel_compiled_{label} (warps, registers, spills) per tile configuration"] = {
                    "fc1": sorted(str(v) for i, v in compiled(K1).items() if i not in s1),
                    "bwd": sorted(str(v) for i, v in compiled(K2).items() if i not in s2)}
            for rep_ in range(3):                # interleaved repetitions: the node's drift hits every gate alike
                for label, k in kw.items():
                    f1, f2 = mod[label][:2]
                    r.setdefault(f"kernel_fc1_{label}_ms", []).append(timed(
                        lambda: f1(xq, xsc, w1q, w1sc, idx, pp, hh, src_rows=src, **k), 10, 50))
                    r.setdefault(f"kernel_bwd_{label}_ms", []).append(timed(
                        lambda: f2(dq, dsc, w2q, w2sc, idx, y1[label], pp, hh, use_sr=True, src_rows=src, **k), 10, 50))
            for rep_ in range(3):
                for label, gate in (("swiglu", None), ("pglu", gp), ("pglu_split", gsp)):
                    def fwd():
                        with torch.no_grad():
                            mxfp4_alto.fused_swiglu_mlp(x, mt, p, w1, w2, gate=gate)

                    def fwd_bwd():
                        for t in [xs, ps, *w1s, *w2s, *gp.parameters(), *gsp.parameters()]:
                            t.grad = None
                        mxfp4_alto.fused_swiglu_mlp(xs, mt, ps, w1s, w2s, gate=gate).backward(dout)
                    r.setdefault(f"time_{label}_fused_fwd_ms", []).append(timed(fwd))
                    r.setdefault(f"time_{label}_fused_fwd_bwd_ms", []).append(timed(fwd_bwd))
            emu.end_step()
            r["routed_rows"] = T
        res[name] = r
        print(name, json.dumps(r), flush=True)
    return res, ok


def main():
    if "--math-only" in sys.argv:
        dev = torch.device("cpu") if "cpu" in sys.argv else torch.device("cuda", 0)
        res, ok = part_a(dev)
        print(json.dumps(res, indent=1))
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    from megatron.core.jit import enable_jit_fuser
    enable_jit_fuser()                     # the reference runs torch.compile'd, as in training
    res = {}
    res["A_math_vs_fp64_truth"], ok_a = part_a(torch.device("cuda", 0))
    print("A", json.dumps(res["A_math_vs_fp64_truth"]), "PASS" if ok_a else "FAIL", flush=True)
    res["B_C_D_mxfp4"], ok_b = part_bcd()
    res["pass"] = bool(ok_a and ok_b)
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "test_mxfp4_fused_pglu_split.json", "w"), indent=1)
    print("PASS" if res["pass"] else "FAIL")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
