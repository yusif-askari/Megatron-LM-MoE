"""Diagnostic: the row-corrected bglu (p = 2, slope shift c) backward kernel and Megatron's fp32 path
(exp_gates.pglu_bwd_rows, the reference of test_native_row_corr.py section 4) both against an fp64 reference.

fp64 reference, per grouped row: gate(x) = F_2(x - b) - F_2(-b) + c x, F_2(u) = u / (1 + |u|), in fp64;
h = bf16(gate v p) rounded once from fp64; the patch coefficient c_P = sum (Q(h) - h) dh / sum h h per 32 rows x 32
features in fp64; dh' = dh + c_P h; then d(prob) = sum_f gate v dh', dL/dc = sum dh' p v x,
dL/db = sum dh' p v (1/B^2 - 1/D^2) (D = 1 + |x - b|, B = 1 + |b|), dy = bf16 of (dh' p v gate', dh' p gate).
The fp32 path is the test's reference: h from exp_gates._pglu_fwd, the coefficient in fp64 from that h, then
exp_gates.pglu_bwd_rows in fp32.

Printed per case, without and with the correction, for the kernel and for the fp32 path:
  dy_mis  fraction of dy elements (bf16) that differ from the fp64 reference,
  dprob, db, dc  relative error (norm over rows / experts) against fp64,
  dc_cond  max over experts of |dL/dc error| / sum |terms of dL/dc| (the error relative to the size of the sum's
           terms; a relative error of dL/dc is large when the terms cancel),
  h_mis  fraction of elements where the path's h (bf16) differs from the fp64-rounded h."""
import torch

from megatron.core import exp_gates
from megatron.core import mxfp4_alto as MX

dev = torch.device("cuda", 0)
QB = 32
A = MX._alto()
from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_swiglu as FS  # noqa: E402

H = MX._h_bf16(dev)
B_VALS = [1.0, 3.0, 1.5, 2.2, 1.2, 2.7, 1.8, 2.0]
C_VALS = [0.0, 0.05, -0.02, 0.1, 0.01, -0.05, 0.2, 0.03]
M16 = [130, 512, 7, 300, 1024, 64, 999, 256, 0, 640, 333, 128, 1, 700, 450, 90]


def rel(a, r):
    return ((a.double() - r.double()).norm() / r.double().norm().clamp_min(1e-300)).item()


def vals(v, E):
    return torch.tensor(v, device=dev)[torch.arange(E, device=dev) % len(v)]


def run(m, d, f, weighted, bv=None, cv_=None, seed=7):
    gen = torch.Generator(device=dev).manual_seed(seed)
    T, E = sum(m), len(m)
    x = torch.randn(T, d, device=dev, generator=gen).bfloat16()
    p = torch.rand(T, 1, device=dev, generator=gen) * 0.3 if weighted else None
    w1 = [(torch.randn(2 * f, d, device=dev, generator=gen) * d ** -0.5 * 2).bfloat16() for _ in range(E)]
    w2 = [(torch.randn(d, f, device=dev, generator=gen) * f ** -0.5).bfloat16() for _ in range(E)]
    dout = (torch.randn(T, d, device=dev, generator=gen) * 1e-3).bfloat16()
    rows_, idx, tp = MX._layout(m, dev)
    src = MX._src_rows(rows_, tp)
    xq, xsc, _, _ = A.dual_quantize(x, H, use_sr=False, src_rows=src)
    w1q, w1sc = MX._stack_tile(w1, "fc1")
    w2q, w2sc = MX._stack_tile(w2, "fc2")
    dq, dsc, _, _ = A.dual_quantize(dout, H, use_sr=False, src_rows=src)
    pp = (p if p is not None else torch.ones(T, 1, device=dev)).reshape(-1).contiguous()
    live = src >= 0
    prow = torch.zeros(tp, 1, device=dev).masked_scatter_(live.unsqueeze(-1), pp[src[live].long()])
    dh = A.ops.mxfp4_grouped_gemm_backward_inputs(
        grad_output=dq, expert_weights=w2q, expert_indices=idx, go_scales=dsc, expert_weight_scales=w2sc,
        trans_weights=True, use_2dblock_x=False, use_2dblock_w=True, k_pack_w=False, output_dtype=torch.float32)
    b = vals(bv or B_VALS, E)
    c = vals(cv_ or C_VALS, E)
    y, qa, sa, _, _ = FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, bglu2=(b, c))
    g_, v_ = y[:, :f], y[:, f:]
    qh = A.ops.convert_from_mxfp4(qa, sa, output_dtype=torch.float32, axis=-1, is_2d_block=False).double()
    pat = lambda t: t.reshape(tp // QB, QB, f // QB, QB)
    seg = [int(-(-mm // 128) * 128) for mm in m]
    tok = lambda dpr: torch.zeros(T, device=dev, dtype=torch.float64).index_copy_(
        0, src[live].long(), dpr.reshape(-1)[live].double())
    er = idx.long()

    # fp64 gate per grouped row
    x64, v64, p64 = g_.double(), v_.double(), prow.double()
    b64, c64 = b.double().index_select(0, er).unsqueeze(-1), c.double().index_select(0, er).unsqueeze(-1)
    F2 = lambda u: u / (1 + u.abs())
    D = 1 + (x64 - b64).abs()
    Bq = 1 + b64.abs()
    gate64 = F2(x64 - b64) - F2(-b64) + c64 * x64
    h64 = (gate64 * v64 * p64).bfloat16().double()
    # fp32 path's h (the test's h_ref)
    cr = exp_gates.bglu_coefficients(b, 2.0).index_select(0, er)
    cc = c.float().index_select(0, er).unsqueeze(-1)
    h32 = exp_gates._pglu_fwd(g_, v_, cr, prow, cc).double()

    def corr_dh(h):
        s2 = pat(h * h).sum((1, 3), keepdim=True)
        cp = torch.where(s2 > 0, pat((qh - h) * dh.double()).sum((1, 3), keepdim=True) / s2.clamp_min(1e-300), 0.0)
        return (pat(dh.double()) + cp * pat(h)).reshape(tp, f)

    def ref64(dh_):
        dout_ = dh_ * p64
        dgate = dout_ * v64
        dy = torch.cat([dgate * (1 / (D * D) + c64), dout_ * gate64], -1).bfloat16()
        dprob = (gate64 * v64 * dh_).sum(-1)
        terms_c = dgate * x64
        dc = exp_gates.segment_sum(terms_c.sum(-1, keepdim=True), seg)[:, 0]
        dc_abs = exp_gates.segment_sum(terms_c.abs().sum(-1, keepdim=True), seg)[:, 0]
        db = exp_gates.segment_sum((dgate * (1 / (Bq * Bq) - 1 / (D * D))).sum(-1, keepdim=True), seg)[:, 0]
        return dy, tok(dprob), db, dc, dc_abs

    out = {"h_mis fp32 path": float((h32 != h64).float().mean())}
    for tag, corr in (("unc", False), ("corr", True)):
        dh64 = corr_dh(h64) if corr else dh.double()
        dh32 = corr_dh(h32) if corr else dh.double()
        dy_r, dp_r, db_r, dc_r, dc_abs = ref64(dh64)
        # kernel
        kw = dict(use_sr=False, src_rows=src, store_dy=True, **(dict(hq=qa, hs=sa) if corr else {}))
        o = FS.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, bglu2=(b, c), **kw)
        dy_k, dp_k, db_k, dc_k = o[7], o[4], o[5], o[6]
        # fp32 path (the test's reference)
        dy_f, dp_f, s_f = exp_gates.pglu_bwd_rows(dh32.float(), y, prow, cr, cc)
        tot = exp_gates.segment_sum(s_f, seg)
        db_f, dc_f = tot[:, 1], tot[:, 2]
        for who, dy_, dp_, db_, dc_ in (("kernel", dy_k, dp_k, db_k, dc_k), ("fp32 path", dy_f, tok(dp_f), db_f, dc_f)):
            nz = dc_abs > 0
            out[f"{tag} {who}"] = dict(
                dy_mis=float((dy_[live] != dy_r[live]).float().mean()), dprob=rel(dp_.reshape(-1), dp_r),
                db=rel(db_, db_r), dc=rel(dc_, dc_r),
                dc_cond=float(((dc_.double() - dc_r).abs()[nz] / dc_abs[nz]).max()))
        out[f"{tag} dc/sum|terms|"] = float((dc_r.abs()[dc_abs > 0] / dc_abs[dc_abs > 0]).min())
    return out


cases = {
    "3b dense 1024 -> 2x2560 (b 1, c 0)": (([4096], 1024, 2560, False), {}),
    "3b dense 1024 -> 2x2560, b 3, c 0.05": (([4096], 1024, 2560, False), dict(bv=[3.0], cv_=[0.05])),
    "dense 768 -> 2x1920 (b 1, c 0)": (([4096], 768, 1920, False), {}),
    "3b shared 1024 -> 2x576 (b 1, c 0)": (([4096], 1024, 576, False), {}),
    "routed 384 -> 2x448, 16 experts, no probabilities": ((M16, 384, 448, False), {}),
    "routed 384 -> 2x448, 16 experts": ((M16, 384, 448, True), {}),
}
for name, ((m, d, f, wt), kw) in cases.items():
    r = run(m, d, f, wt, **kw)
    print(f"== {name}", flush=True)
    for k, v in r.items():
        if isinstance(v, dict):
            print(f"   {k:16s} " + "  ".join(f"{a} {b_:.2e}" for a, b_ in v.items()), flush=True)
        else:
            print(f"   {k:16s} {v:.3e}", flush=True)
print("DONE")
