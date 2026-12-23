"""Diagnostic: why the row-corrected fused backward of bglu (p = 2, slope shift c) disagrees with the reference more
than pglu's does on rows without router probabilities (job 624398, section 4 of test_native_row_corr.py).

bglu with p = 2 and c = 0 is the same function as pglu with p = 2, so on identical operands the two kernels must
agree up to their fast-math errors. For each case (rows with and without probabilities) and each kernel
(bglu c = 0, pglu p = 2, both with b = 1, and SwiGLU) this prints, without and with the correction:
  dy_mis    fraction of dy elements that differ from the reference (bf16 values),
  dprob     relative error (norm) of d(prob) against the reference,
  and for bglu against pglu: the fraction of forward Q(h) bytes that differ, and the relative difference of
  their corrected d(prob).
Probes of the reference h (bf16(gate v p) from exp_gates' pglu formula): the fraction of elements where it differs
from bf16 of the bglu formula (the kernel's), and the correction coefficients per 32x32 patch from both."""
import sys

import torch

from megatron.core import exp_gates
from megatron.core import mxfp4_alto as MX

dev = torch.device("cuda", 0)
QB = 32
A = MX._alto()
from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_swiglu as FS  # noqa: E402
from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_swiglu_min as SW  # noqa: E402

H = MX._h_bf16(dev)


def rel(a, r):
    return ((a.double() - r.double()).norm() / r.double().norm().clamp_min(1e-300)).item()


def unpack(q, s):
    """Dequantized MXFP4 rows (as test_native_row_corr.py's deq), fp64."""
    return A.ops.convert_from_mxfp4(q, s, output_dtype=torch.float32, axis=-1, is_2d_block=False).double()


def run(case, weighted, gen_seed=7):
    m, d, f = case
    gen = torch.Generator(device=dev).manual_seed(gen_seed)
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

    b = torch.full((E,), 1.0, device=dev)
    c0 = torch.zeros(E, device=dev)
    rho2 = torch.log(torch.expm1(torch.full((E,), 2.0, device=dev)))     # softplus(rho) = 2
    gates = {
        "bglu c=0": dict(bglu2=(b, c0)),
        "pglu p=2": dict(pglu=(rho2, b)),
        "SwiGLU": None,
    }
    out = {}
    for gname, gk in gates.items():
        if gk is None:
            y, qa, sa, _, _ = SW.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src)
        else:
            y, qa, sa, _, _ = FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, **gk)
        g_, v_ = y[:, :f], y[:, f:]
        if gk is None:
            h_ref = (torch.nn.functional.silu(g_.float()) * v_.float() * prow).bfloat16()
        else:
            coef = exp_gates.pglu_coefficients(rho2, b) if "pglu" in gk else exp_gates.bglu_coefficients(b, 2.0)
            cr = coef.index_select(0, idx.long())
            cc = c0.float().index_select(0, idx.long()).unsqueeze(-1) if "bglu2" in gk else None
            h_ref = exp_gates._pglu_fwd(g_, v_, cr, prow, cc)
            # bglu formula, fp64 then bf16: F_2(x - b) - F_2(-b)
            gx = g_.double()
            F2 = lambda u: u / (1 + u.abs())
            h_bg = ((F2(gx - 1.0) - F2(torch.full_like(gx, -1.0))) * v_.double() * prow.double()).bfloat16()
            out[gname + " probe"] = dict(h_ref_vs_bglu_formula_bf16_mismatch=float((h_ref != h_bg).float().mean()))
        qh = unpack(qa, sa)
        pat = lambda t: t.reshape(tp // QB, QB, f // QB, QB)
        h64, dh64 = h_ref.double(), dh.double()
        s2 = pat(h64 * h64).sum((1, 3), keepdim=True)
        cpat = torch.where(s2 > 0, pat((qh - h64) * dh64).sum((1, 3), keepdim=True) / s2.clamp_min(1e-300), 0.0)
        dh2 = (pat(dh64) + cpat * pat(h64)).reshape(tp, f)
        res = {}
        for tag, corr, dh_ in (("unc", False, dh64), ("corr", True, dh2)):
            kw = dict(use_sr=False, src_rows=src, store_dy=True, **(dict(hq=qa, hs=sa) if corr else {}))
            if gk is None:
                o = SW.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, **kw)
                dy_k, dp_k = o[5], o[4]
                gg, vv, pr = g_.double(), v_.double(), prow.double()
                sg = torch.sigmoid(gg)
                dy_r = torch.cat([dh_ * pr * vv * sg * (1 + gg * (1 - sg)), dh_ * pr * gg * sg], -1).bfloat16()
                dp_r = (dh_ * gg * sg * vv).sum(-1)
            else:
                o = FS.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, **gk, **kw)
                dy_k, dp_k = o[7], o[4]
                dy_r, dp_r, _ = exp_gates.pglu_bwd_rows(dh_.float(), y, prow, cr, cc)
            # kernel d(prob) in token order; the reference is per grouped row (as the test's tok())
            dp_k = dp_k.reshape(-1).double()
            dp_r = torch.zeros(T, device=dev, dtype=torch.float64).index_copy_(
                0, src[live].long(), dp_r.reshape(-1)[live].double())
            mis = float((dy_k[live] != dy_r[live]).float().mean())
            res[tag] = dict(dy_mis=mis, dprob=rel(dp_k, dp_r))
            out.setdefault("_dprob_" + tag, {})[gname] = dp_k
            out.setdefault("_qa", {})[gname] = qa
        out[gname] = res
    bq = out["_qa"]
    out["bglu vs pglu"] = dict(
        Qh_bytes_differ=float((bq["bglu c=0"] != bq["pglu p=2"]).float().mean()),
        dprob_unc_rel=rel(out["_dprob_unc"]["bglu c=0"], out["_dprob_unc"]["pglu p=2"]),
        dprob_corr_rel=rel(out["_dprob_corr"]["bglu c=0"], out["_dprob_corr"]["pglu p=2"]))
    for k in [k for k in out if k.startswith("_")]:
        del out[k]
    return out


for name, case in {"shared 768 -> 2x448": ([4096], 768, 448), "3b dense 1024 -> 2x2560": ([4096], 1024, 2560),
                   "routed 384 -> 2x448, 16 experts": ([256 * i % 1000 + 128 for i in range(16)], 384, 448)}.items():
    for weighted in (False, True):
        r = run(case, weighted)
        print(f"== {name}, {'with' if weighted else 'without'} probabilities")
        for k, v in r.items():
            print(f"   {k:14s} {v}", flush=True)
print("DONE")
