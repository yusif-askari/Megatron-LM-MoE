"""Native (gfx950, ALTO kernels) row correction of the straight-through gradient, MXFP4_ROW_CORR=1
(megatron/core/mxfp4_alto.py; ALTO mxfp_grouped_gemm/row_corr.py, fused_spglu.py, fused_common.py,
mxfp_dual_quant.py). Every check prints PASS or FAIL with the measured error.

1. Input rows (ALTO row_corr), K = 384, 448, 768, 1920, rows with outliers, zero rows, zero blocks:
   dx_t + x_t (n_t·dx_t)/||x_t||², n = Q_K(x) - x, against an fp64 evaluation that takes Q_K(x) from the
   dequantized operand of the forward (dual_quantize). The row coefficient is compared per row, which fails if
   one element is rounded differently from the forward operand. Identities: x_t·dx'_t = Q_K(x_t)·dx_t, and
   v·dx'_t = v·dx_t for v perpendicular to x_t.
2. Weight-gradient operands from the rounded forward operands (part wgrad_qx): Q_T(H·Q_K(x)) of dual_quantize
   and Q_T(H·Q_K(h)) of the fused forward kernel against quantizing the dequantized forward operand; the
   forward operands themselves must not change.
3. Weight rows (ALTO weight_row_corr_), the 1.5B weight shapes, in place on fp32 gradients:
   dW_j + W_j (m_j·dW_j)/||W_j||², m = Q(W) - W (32x32 tiles), against fp64; identity W_j·dW'_j = Q(W)_j·dW_j.
4. fc2 input gradient inside the fused backward kernel (part fc2), for the split pglu gate, SwiGLU, pglu and bglu
   with p = 2 and slope shift c (exp_bglu_p2_c; ALTO fused_swiglu.py, GATE=1, 2): the kernel with the correction
   against the unfused order (fp32 dh from the fc2 dgrad GEMM, one coefficient per 32 rows x 32 features in fp64, then
   the gate backward: megatron/core/exp_gates.py for the learnable gates, the fp64 formulas for SwiGLU): dy, d(prob)
   and the gate parameter gradients, with and without router probabilities; and the patch identity
   Σ h·dh' = Σ Q(h)·dh. The pglu and bglu kernels evaluate the gate with fast approximations (ALTO_PGLU_FAST), so
   for pglu the corrected kernel's error must stay within twice the uncorrected kernel's error (or the fixed bound).
   bglu (p = 2, c) against an fp64 reference instead (h rounded once from the fp64 gate, coefficient and backward in
   fp64), with exp_gates' fp32 path measured against it too: the kernel within twice that path's error or the fixed
   bound, and dL/db, dL/dc as max |error| / sum |terms| per expert (the sums can nearly cancel).
5. Fused MLP through autograd: the correction once per token at the latent output (latent_corr_point) against
   the per-copy correction inside the routed MLP, summed over the copies.
6. Time of every kernel with and without its row-correction option at the 1.5B shapes.

--dump FILE: run the routed and the dense fused MLP forward and backward with the switch off (round to
nearest) and save every result. Run once on the code before this change and once on this code;
--compare A B then checks that the two are bit-identical (the switch-off test).

Run (one gfx950 GPU): ALTO_DIR=... python tests/mxfp4_row_corr/test_native_row_corr.py out.json
"""
import json
import statistics
import sys

import torch

from megatron.core import exp_gates
from megatron.core import mxfp4_alto as MX
from megatron.core import mxfp4_emulation as emu

dev = torch.device("cuda", 0)
QB = 32
RES, OK = {}, [True]
KEEP = []      # weights of finished runs: the step's weight cache is keyed by id(), which a freed tensor's successor reuses


def check(name, ok, **info):
    OK[0] &= bool(ok)
    RES[name] = dict(info, passed=bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: " + ", ".join(
        f"{k} {v:.3e}" if isinstance(v, float) else f"{k} {v}" for k, v in info.items()), flush=True)


def rel(a, r):
    return ((a.double() - r.double()).norm() / r.double().norm().clamp_min(1e-300)).item()


def vals(v, E):
    return torch.tensor(v, device=dev)[torch.arange(E, device=dev) % len(v)]


def inv_softplus(p):
    return torch.log(torch.expm1(p))


# gate parameters in the trained range: p_L 0.4 .. 2.0, p_R 0.05 .. 2, b 1 .. 3
PL_VALS = [1.0, 0.4, 2.0, 0.7, 1.3, 1.6, 0.5, 0.9]
PR_VALS = [1.0, 1.7, 0.05, 0.3, 2.0, 0.6, 0.15, 1.2]
B_VALS = [1.0, 3.0, 1.5, 2.2, 1.2, 2.7, 1.8, 2.0]


def gate_module(E):
    m = exp_gates.ExpPGLUSplit(num_local_experts=E).to(dev)
    with torch.no_grad():
        m.raw_p_l.copy_(inv_softplus(vals(PL_VALS, E)))
        m.raw_p_r.copy_(inv_softplus(vals(PR_VALS, E)))
        m.b.copy_(vals(B_VALS, E))
    return m


C_VALS = [0.0, 0.05, -0.02, 0.1, 0.01, -0.05, 0.2, 0.03]     # slope shift c of exp_bglu_p2_c


def pglu_module(E):
    m = exp_gates.ExpPGLU(num_local_experts=E).to(dev)
    with torch.no_grad():
        m.raw_p.copy_(inv_softplus(vals(PL_VALS, E)))
        m.b.copy_(vals(B_VALS, E))
    return m


def bglu_module(E):
    m = exp_gates.BGLUC_GATES["exp_bglu_p2_c"](num_local_experts=E).to(dev)
    with torch.no_grad():
        m.b.copy_(vals(B_VALS, E))
        m.c.copy_(vals(C_VALS, E))
    return m


def rough(t, k, gen, scale=1.0):
    """bf16 [t, k]: rows of very different size, a few outliers, zero rows and zero blocks of 32."""
    x = torch.randn(t, k, device=dev, generator=gen) * torch.exp(2 * torch.randn(t, 1, device=dev, generator=gen))
    out = torch.rand(t, k, device=dev, generator=gen) < 0.003
    x = torch.where(out, x * 30, x) * scale
    x[5] = 0
    x[t // 2] = 0
    x[64:96, 32:64] = 0
    x[7, :QB] = 0
    return x.bfloat16()


def timed(fn, rounds=5, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / iters)
    return dict(median=statistics.median(ts), lo=min(ts), hi=max(ts))


def operands(m, d, f, gen, weighted=True, k=None):
    """x [T, k] (k = fc1 input width, default d), fc1 [2f, k], fc2 [d, f], dout [T, d]."""
    k = k or d
    T, E = sum(m), len(m)
    x = torch.randn(T, k, device=dev, generator=gen).bfloat16()
    p = torch.rand(T, 1, device=dev, generator=gen) * 0.3 if weighted else None
    w1 = [(torch.randn(2 * f, k, device=dev, generator=gen) * k ** -0.5 * 2).bfloat16() for _ in range(E)]
    w2 = [(torch.randn(d, f, device=dev, generator=gen) * f ** -0.5).bfloat16() for _ in range(E)]
    dout = (torch.randn(T, d, device=dev, generator=gen) * 1e-3).bfloat16()
    return x, p, w1, w2, dout


def run_mlp(x, m, p, w1, w2, gm, dout, dense=False):
    """Fused MLP forward and backward (round to nearest): outputs and every gradient."""
    emu.set_backend("alto", "alto", "alto")
    xs = x.detach().clone().requires_grad_()
    ps = p.detach().clone().requires_grad_() if p is not None else None
    w1s = [w.detach().clone().requires_grad_() for w in w1]
    w2s = [w.detach().clone().requires_grad_() for w in w2]
    KEEP.extend(w1s + w2s)
    for t in (gm.parameters() if gm is not None else ()):
        t.grad = None
    if dense:
        o = MX.fused_swiglu_dense(xs, w1s[0], w2s[0], gate=gm)
    else:
        o = MX.fused_swiglu_mlp(xs, m, ps, w1s, w2s, gate=gm)
    o.backward(dout)
    r = {"out": o.detach(), "dx": xs.grad, "dw1": torch.stack([w.grad for w in w1s]),
         "dw2": torch.stack([w.grad for w in w2s])}
    if gm is not None:
        r.update({"d_" + n: t.grad.clone() for n, t in gm.named_parameters()})
    if ps is not None:
        r["dprobs"] = ps.grad
    return r


M16 = [0, 5, 37, 128, 300, 1000, 2048, 129, 64, 31, 4000, 700, 1, 255, 513, 3000]


def dump(path):
    """Switch-off reference: routed MLP (1.5B shape, 16 experts with uneven counts) and the dense MLPs."""
    assert not getattr(MX, "ROW_CORR", False), "run --dump without MXFP4_ROW_CORR"
    # Every autotuned kernel is pinned to the first tile of its list. The tile sets the order of the fp32 additions
    # (GEMM depth chunks, per-tile sums of the gate parameters), and the autotuner picks it by timing, so two
    # processes on the same code can pick different tiles and differ in the last bits (job 619405: dL/drho_L and
    # dL/drho_R of one MLP). With the tile pinned, a difference can only come from the code.
    import triton

    tuned = triton.autotune
    triton.autotune = lambda configs, key, **kw: tuned(configs=configs[:1], key=key, **kw)
    MX._alto()
    emu._FORCE_RNE = True
    gen = torch.Generator(device=dev).manual_seed(11)
    out = {}
    emu.set_backend("alto", "alto", "alto")
    emu.new_step()
    x, p, w1, w2, dout = operands(M16, 384, 448, gen)
    out["routed"] = run_mlp(x, M16, p, w1, w2, gate_module(16), dout)
    out["routed_swiglu"] = run_mlp(x, M16, p, w1, w2, None, dout)
    out["routed_pglu"] = run_mlp(x, M16, p, w1, w2, pglu_module(16), dout)
    out["routed_bglu_p2_c"] = run_mlp(x, M16, p, w1, w2, bglu_module(16), dout)
    for name, (d, f) in {"shared": (768, 448), "dense": (768, 1920)}.items():
        x, _, w1, w2, dout = operands([4096], d, f, gen, weighted=False)
        out[name] = run_mlp(x, [4096], None, w1, w2, gate_module(1), dout, dense=True)
        out[name + "_swiglu"] = run_mlp(x, [4096], None, w1, w2, None, dout, dense=True)
        out[name + "_pglu"] = run_mlp(x, [4096], None, w1, w2, pglu_module(1), dout, dense=True)
        out[name + "_bglu_p2_c"] = run_mlp(x, [4096], None, w1, w2, bglu_module(1), dout, dense=True)
    emu.end_step()
    torch.save({k: {n: t.cpu() for n, t in v.items()} for k, v in out.items()}, path)
    print("saved", path, flush=True)


def compare(a, b):
    ra, rb = torch.load(a), torch.load(b)
    bad, n = [], 0
    for k in ra:
        for name in ra[k]:
            n += 1
            if not torch.equal(ra[k][name], rb[k][name]):
                bad.append(f"{k}.{name} (relative difference {rel(rb[k][name], ra[k][name]):.1e})")
    ok = not bad
    print(f"{'PASS' if ok else 'FAIL'}  switch off, bit-identical to the code before the change: {n} tensors "
          f"compared, {len(bad)} differ {bad}", flush=True)
    return ok


def main(out_path):
    A = MX._alto()
    from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_spglu as SP
    from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_swiglu as FS
    from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import fused_swiglu_min as SW
    from alto.kernels.fp4.mxfp4.mxfp_grouped_gemm import row_corr as RC

    emu._FORCE_RNE = True
    emu.set_backend("alto", "alto", "alto")
    gen = torch.Generator(device=dev).manual_seed(0)
    H = MX._h_bf16(dev)
    deq = lambda q, s, twod=False: A.ops.convert_from_mxfp4(q, s, output_dtype=torch.float32, axis=-1,
                                                           is_2d_block=twod)

    # ------------------------------------------------------------------ 1. input rows
    for K in (384, 448, 768, 1920, 512, 576, 1024, 2560):
        T = 4096
        x = rough(T, K, gen)
        dx = torch.randn(T, K, device=dev, generator=gen)
        qa, sa, _, _ = A.dual_quantize(x, H)
        xq, x64, d64 = deq(qa, sa).double(), x.double(), dx.double()
        b = (x64 * x64).sum(-1, keepdim=True)
        coef = torch.where(b > 0, ((xq - x64) * d64).sum(-1, keepdim=True) / b.clamp_min(1e-300), 0.0)
        ref = d64 + coef * x64
        got = RC.row_corr(x, dx)
        live = (b > 0).squeeze(-1)
        cgot = ((got.double() - d64) * x64).sum(-1, keepdim=True) / b.clamp_min(1e-300)
        cerr = ((cgot - coef).abs()[live] / coef.abs()[live].clamp_min(1e-3 * coef.abs().max())).max().item()
        slope = rel((x64 * got.double()).sum(-1), (xq * d64).sum(-1))
        v = torch.randn(T, K, device=dev, generator=gen, dtype=torch.float64)
        v = v - x64 * (v * x64).sum(-1, keepdim=True) / b.clamp_min(1e-300)
        orth = rel((v * got.double()).sum(-1), (v * d64).sum(-1))
        zero_ok = bool(torch.equal(got[~live], dx[~live]))
        dxb = dx.bfloat16()
        gotb = RC.row_corr(x, dxb)
        refb = (dxb.double() + torch.where(b > 0, ((xq - x64) * dxb.double()).sum(-1, keepdim=True) /
                                           b.clamp_min(1e-300), 0.0) * x64).bfloat16()
        mism = int((gotb != refb).sum())
        size = rel(got, dx)
        check(f"1 input rows K={K}", rel(got, ref) < 1e-5 and cerr < 1e-3 and slope < 1e-5 and orth < 1e-5
              and zero_ok and mism / gotb.numel() < 1e-3,
              rel_err_fp32=rel(got, ref), max_row_coef_err=cerr, slope_identity=slope, orthogonal=orth,
              zero_rows_unchanged=zero_ok, bf16_mismatch=mism, of=gotb.numel(), correction_size=size)
    # a row count that is not a multiple of 32
    x, dx = rough(1000, 384, gen)[:997], torch.randn(997, 384, device=dev, generator=gen)
    xp = torch.zeros(1024, 384, device=dev, dtype=torch.bfloat16)
    xp[:997] = x
    qa, sa, _, _ = A.dual_quantize(xp, H)
    xq, x64, d64 = deq(qa, sa)[:997].double(), x.double(), dx.double()
    b = (x64 * x64).sum(-1, keepdim=True)
    ref = d64 + torch.where(b > 0, ((xq - x64) * d64).sum(-1, keepdim=True) / b.clamp_min(1e-300), 0.0) * x64
    check("1 input rows, 997 rows", rel(RC.row_corr(x, dx), ref) < 1e-5, rel_err_fp32=rel(RC.row_corr(x, dx), ref))

    # ------------------------------------------------------------------ 2. weight-gradient operands from Q_K(x)
    for K in (384, 768, 512, 1024):
        x = rough(4096, K, gen)
        qa, sa, qb, sb = A.dual_quantize(x, H)
        qa2, sa2, qb2, sb2 = A.dual_quantize(x, H, rot_rounded=True)
        xr = deq(qa, sa).bfloat16()
        exact = bool(torch.equal(xr.float(), deq(qa, sa)))
        _, _, qb3, sb3 = A.dual_quantize(xr, H)
        check(f"2 dual_quantize, rounded operand rotated, K={K}",
              torch.equal(qa, qa2) and torch.equal(sa, sa2) and torch.equal(qb2, qb3) and torch.equal(sb2, sb3)
              and exact,
              forward_operand_unchanged=bool(torch.equal(qa, qa2) and torch.equal(sa, sa2)),
              mismatch_vs_quantizing_Qx=int((qb2 != qb3).sum()) + int((sb2 != sb3).sum()),
              Qx_exact_in_bf16=exact, bytes_changed_by_the_option=int((qb2 != qb).sum()), of=qb.numel())

    def kernel_operands(m, x, p, w1, w2, dout, rot=False):
        rows_, idx, tp = MX._layout(m, dev)
        src = MX._src_rows(rows_, tp)
        xq, xsc, _, _ = A.dual_quantize(x, H, use_sr=False, src_rows=src)
        w1q, w1sc = MX._stack_tile(w1, "fc1")
        w2q, w2sc = MX._stack_tile(w2, "fc2")
        dq, dsc, _, _ = A.dual_quantize(dout, H, use_sr=False, src_rows=src)
        pp = (p if p is not None else torch.ones(x.shape[0], 1, device=dev)).reshape(-1).contiguous()
        return idx, src, tp, xq, xsc, w1q, w1sc, w2q, w2sc, dq, dsc, pp

    GATES = [g_ for g_ in ("split pglu", "SwiGLU", "pglu", "bglu p2 c")
             if g_ in (sys.argv[3].split(",") if len(sys.argv) > 3 else (g_,))]     # optional: python ... out.json --gates a,b
    cases4 = {"routed 384 -> 2x448, 16 experts": (M16, 384, 384, 448, True),
              "routed, no probabilities": (M16, 384, 384, 448, False),
              "shared 768 -> 2x448": ([4096], 768, 768, 448, False),
              "dense 768 -> 2x1920": ([4096], 768, 768, 1920, False),
              "3b routed 512 -> 2x576, 16 experts": (M16, 512, 512, 576, True),
              "3b shared 1024 -> 2x576": ([4096], 1024, 1024, 576, False),
              "3b dense 1024 -> 2x2560": ([4096], 1024, 1024, 2560, False)}
    for gate, (name, (m, k, d, f, weighted)) in ((g_, c_) for g_ in GATES for c_ in cases4.items()):
        E = len(m)
        x, p, w1, w2, dout = operands(m, d, f, gen, weighted=weighted, k=k)
        idx, src, tp, xq, xsc, w1q, w1sc, w2q, w2sc, dq, dsc, pp = kernel_operands(m, x, p, w1, w2, dout)
        rl, rr, b = inv_softplus(vals(PL_VALS, E)), inv_softplus(vals(PR_VALS, E)), vals(B_VALS, E)
        sp = (rl, rr, b)
        cv = vals(C_VALS, E)
        if gate == "SwiGLU":
            fwd = lambda **kw: SW.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, **kw)
        elif gate == "pglu":
            fwd = lambda **kw: FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, pglu=(rl, b), **kw)
        elif gate == "bglu p2 c":
            fwd = lambda **kw: FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, bglu2=(b, cv), **kw)
        else:
            fwd = lambda **kw: SP.fc1_spglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, spglu=sp, **kw)
        y, qa, sa, qbt, sbt = fwd()
        y2, qa2, sa2, qbt2, sbt2 = fwd(rot_q=True)
        hr = deq(qa, sa).bfloat16()
        _, _, qb3, sb3 = A.dual_quantize(hr, H)
        same_fwd = bool(torch.equal(y, y2) and torch.equal(qa, qa2) and torch.equal(sa, sa2))
        mis = int((qbt2 != qb3).sum()) + int((sbt2 != sb3).sum())
        if name != "routed, no probabilities":
            # the rotation's 32 additions can be ordered differently in the two kernels (one bf16 unit in the last
            # place of a rotated value), so a small number of bytes may differ
            check(f"2 fused forward, Q(h) rotated, {gate}, {name}", same_fwd and mis / qb3.numel() < 1e-3,
                  forward_outputs_unchanged=same_fwd, mismatch_vs_quantizing_Qh=mis, of=qb3.numel() + sb3.numel(),
                  bytes_changed_by_the_option=int((qbt2 != qbt).sum()))

        # -------------------------------------------------------------- 4. fc2 input gradient, 32x32 patches
        F_ = f
        live = src >= 0
        prow = torch.zeros(tp, 1, device=dev).masked_scatter_(live.unsqueeze(-1), pp[src[live].long()])
        dh = A.ops.mxfp4_grouped_gemm_backward_inputs(
            grad_output=dq, expert_weights=w2q, expert_indices=idx, go_scales=dsc, expert_weight_scales=w2sc,
            trans_weights=True, use_2dblock_x=False, use_2dblock_w=True, k_pack_w=False,
            output_dtype=torch.float32)
        g_, v_ = y[:, :F_], y[:, F_:]
        if gate == "SwiGLU":
            h_ref = (torch.nn.functional.silu(g_.float()) * v_.float() * prow).bfloat16()      # from the bf16 y
        elif gate in ("pglu", "bglu p2 c"):
            coef = exp_gates.pglu_coefficients(rl, b) if gate == "pglu" else exp_gates.bglu_coefficients(b, 2.0)
            cr = coef.index_select(0, idx.long())
            cc = cv.float().index_select(0, idx.long()).unsqueeze(-1) if gate == "bglu p2 c" else None
            h_ref = exp_gates._pglu_fwd(g_, v_, cr, prow, cc)
            if gate == "bglu p2 c":
                # fp64 reference (job 624575): gate(x) = F_2(x - b) - F_2(-b) + c x, F_2(u) = u / (1 + |u|), h rounded
                # once from fp64. exp_gates' fp32 h (h32) is one bf16 step off it in ~4e-4 of the elements without
                # probabilities (exact halfway products gate v, e.g. gate = 0.75), and the kernel's h in others; the
                # patch coefficient picks that up, so the kernel and exp_gates' fp32 path are each measured against
                # fp64 instead of against each other.
                bx64, bv64, bp64 = g_.double(), v_.double(), prow.double()
                bb64 = b.double().index_select(0, idx.long()).unsqueeze(-1)
                bc64 = cv.double().index_select(0, idx.long()).unsqueeze(-1)
                F2 = lambda u: u / (1 + u.abs())
                bD64, bB64 = 1 + (bx64 - bb64).abs(), 1 + bb64.abs()
                bgate64 = F2(bx64 - bb64) - F2(-bb64) + bc64 * bx64
                h32 = h_ref.double()
                h_ref = (bgate64 * bv64 * bp64).bfloat16()
        else:
            coef = exp_gates.spglu_coefficients(rl, rr, b)
            cr = coef.index_select(0, idx.long())
            h_ref = exp_gates._spglu_fwd(g_, v_, cr, prow)
        qh = deq(qa, sa).double()
        pat = lambda t: t.reshape(tp // QB, QB, F_ // QB, QB)
        h64, dh64 = h_ref.double(), dh.double()
        s2 = pat(h64 * h64).sum((1, 3), keepdim=True)
        c = torch.where(s2 > 0, pat((qh - h64) * dh64).sum((1, 3), keepdim=True) / s2.clamp_min(1e-300), 0.0)
        dh2 = (pat(dh64) + c * pat(h64)).reshape(tp, F_)
        if gate == "bglu p2 c":     # exp_gates' fp32 path corrects with its own h
            s2f = pat(h32 * h32).sum((1, 3), keepdim=True)
            cf = torch.where(s2f > 0, pat((qh - h32) * dh64).sum((1, 3), keepdim=True) / s2f.clamp_min(1e-300), 0.0)
            dh2_32 = (pat(dh64) + cf * pat(h32)).reshape(tp, F_)
        ident = rel(pat(h64 * dh2).sum((1, 3)), pat(qh * dh64).sum((1, 3)))
        seg = [int(-(-mm // 128) * 128) for mm in m]
        tok = lambda dpr: torch.zeros(x.shape[0], device=dev).index_copy_(0, src[live].long(),
                                                                         dpr.reshape(-1)[live].float())

        def reference(dh_):
            if gate == "SwiGLU":        # fp64 formulas of the SwiGLU backward
                g64, v64, p64 = g_.double(), v_.double(), prow.double()
                sg = torch.sigmoid(g64)
                dy = torch.cat([dh_ * p64 * v64 * sg * (1 + g64 * (1 - sg)), dh_ * p64 * g64 * sg], -1).bfloat16()
                return dy, tok((dh_ * g64 * sg * v64).sum(-1)), ()
            if gate == "pglu":
                dy, dpr, s_ = exp_gates.pglu_bwd_rows(dh_.float(), y, prow, cr)
                return dy, tok(dpr), exp_gates.pglu_param_grads(rl, exp_gates.segment_sum(s_, seg))
            if gate == "bglu p2 c":     # fp64 formulas
                d_out = dh_ * bp64
                dgate = d_out * bv64
                dy = torch.cat([dgate * (1 / (bD64 * bD64) + bc64), d_out * bgate64], -1).bfloat16()
                t_b, t_c = dgate * (1 / (bB64 * bB64) - 1 / (bD64 * bD64)), dgate * bx64
                ssum = lambda t: exp_gates.segment_sum(t.sum(-1, keepdim=True), seg)[:, 0]
                SCALE[0] = (ssum(t_b.abs()), ssum(t_c.abs()))      # sizes of the terms of dL/db, dL/dc
                return dy, tok((bgate64 * bv64 * dh_).sum(-1)), (ssum(t_b), ssum(t_c))
            dy, dpr, s_ = exp_gates.spglu_bwd_rows(dh_.float(), y, prow, cr)
            return dy, tok(dpr), exp_gates.spglu_param_grads(rl, rr, b, exp_gates.segment_sum(s_, seg))

        def kernel(corr):
            kw = dict(use_sr=False, src_rows=src, store_dy=True, **(dict(hq=qa, hs=sa) if corr else {}))
            if gate == "SwiGLU":
                o = SW.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, **kw)
                return o[5], o[4], ()
            if gate in ("pglu", "bglu p2 c"):
                o = FS.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H,
                                            **(dict(pglu=(rl, b)) if gate == "pglu" else dict(bglu2=(b, cv))), **kw)
                return o[7], o[4], o[5:7]
            o = SP.fc2_dgrad_spglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, sp, **kw)
            return o[8], o[4], o[5:8]

        def fp32_path(dh_):         # exp_gates (Megatron's unfused bglu backward), fp32
            dy, dpr, s_ = exp_gates.pglu_bwd_rows(dh_.float(), y, prow, cr, cc)
            tot = exp_gates.segment_sum(s_, seg)
            return dy, tok(dpr), (tot[:, 1], tot[:, 2])

        SCALE = [None]
        info, ok4, unc = {}, True, {}
        pnames = {"pglu": ("drho", "db"), "bglu p2 c": ("db", "dc")}.get(gate, ("drho_L", "drho_R", "db"))
        fast = gate in ("pglu", "bglu p2 c")      # fast gate approximations: bounds relative to the uncorrected kernel
        for tag, corr, dh_ in (("uncorrected", False, dh64), ("corrected", True, dh2)):
            dy_r, dp_r, pg_r = reference(dh_)
            dy_k, dp_k, pg_k = kernel(corr)
            mm = int((dy_k[live] != dy_r[live]).sum())
            e = dict(dy_mismatch=mm / dy_r[live].numel(), dy=rel(dy_k[live], dy_r[live]), dprob=rel(dp_k, dp_r))
            e.update({n_: rel(a_, r_) for n_, a_, r_ in zip(pnames, pg_k, pg_r)})
            if gate == "bglu p2 c":
                # dL/db, dL/dc: sums that can nearly cancel (|dL/dc| ~ 1e-3 of the sum of its terms' sizes), so
                # their error is measured against the size of the terms: max over experts |error| / sum |terms|
                cond = lambda a_, r_, sc: float(((a_.double() - r_.double()).abs() / sc.clamp_min(1e-300)).max())
                e.update({f"{n_}_of_terms": cond(a_, r_, sc) for n_, a_, r_, sc in zip(pnames, pg_k, pg_r, SCALE[0])})
                dy_f, dp_f, pg_f = fp32_path(dh2_32 if corr else dh64)
                ef = dict(dy_mismatch=float((dy_f[live] != dy_r[live]).float().mean()), dprob=rel(dp_f, dp_r))
                ef.update({f"{n_}_of_terms": cond(a_, r_, sc) for n_, a_, r_, sc in zip(pnames, pg_f, pg_r, SCALE[0])})
                info.update({f"{tag}_fp32path_{k_}": v_ for k_, v_ in ef.items()})
                # the kernel within twice exp_gates' fp32 path or a fixed bound, both against fp64
                lim2 = lambda k_, base: max(base, 2 * ef[k_])
                ok_b = (e["dy_mismatch"] < lim2("dy_mismatch", 2e-3) and e["dprob"] < lim2("dprob", 1e-3)
                        and all(e[f"{n_}_of_terms"] < lim2(f"{n_}_of_terms", 1e-5) for n_ in pnames))
                ok4 = ok4 and ok_b
            info.update({f"{tag}_{k_}": v_ for k_, v_ in e.items()})
            if gate == "bglu p2 c":
                if corr:
                    info["correction_size_dy"] = rel(dy_k[live], kernel(False)[0][live])
            elif not corr:
                unc = e
            else:
                lim = lambda k_, base: max(base, 2 * unc[k_]) if fast else base
                ok4 = e["dy_mismatch"] < lim("dy_mismatch", 2e-3) and all(
                    v_ < lim(k_, 1e-3) for k_, v_ in e.items() if k_ not in ("dy_mismatch", "dy"))
                info["correction_size_dy"] = rel(dy_k[live], kernel(False)[0][live])
        check(f"4 fc2 input gradient in the backward kernel, {gate}, {name}", ok4 and ident < 1e-9,
              patch_identity=ident, **info)

    # ------------------------------------------------------------------ 3. weight rows
    for name, (E, N, K) in {"routed fc1": (8, 896, 384), "routed fc2": (8, 384, 448), "shared fc1": (1, 896, 768),
                            "shared fc2": (1, 768, 448), "dense fc1": (1, 3840, 768),
                            "dense fc2": (1, 768, 1920), "3b routed fc1": (8, 1152, 512), "3b routed fc2": (8, 512, 576),
                            "3b shared fc1": (1, 1152, 1024), "3b shared fc2": (1, 1024, 576),
                            "3b dense fc1": (1, 5120, 1024), "3b dense fc2": (1, 1024, 2560)}.items():
        W = (torch.randn(E, N, K, device=dev, generator=gen)
             * torch.exp(torch.randn(E, N, 1, device=dev, generator=gen))).bfloat16()
        W[0, 3] = 0
        W[-1, 64:96] *= 40
        wq, ws = A.ops.convert_to_mxfp4(W, axis=-1, is_2d_block=True, blockscale_selection="default")
        Wq = torch.stack([deq(wq[e], ws[e], True) for e in range(E)]).double()
        for gdt in (torch.float32, torch.bfloat16):
            grads = [torch.randn(N, K, device=dev, generator=gen).to(gdt) for _ in range(E)]
            G = torch.stack(grads).double()
            W64 = W.double()
            b = (W64 * W64).sum(-1, keepdim=True)
            ref = G + torch.where(b > 0, ((Wq - W64) * G).sum(-1, keepdim=True) / b.clamp_min(1e-300), 0.0) * W64
            ptrs = torch.tensor([g.data_ptr() for g in grads], dtype=torch.int64, device=dev)
            RC.weight_row_corr_(W, wq, ws, ptrs, grads[0])
            got = torch.stack(grads)
            if gdt == torch.float32:
                slope = rel((W64 * got.double()).sum(-1), (Wq * G).sum(-1))
                check(f"3 weight rows, {name} [{E}, {N}, {K}]",
                      rel(got, ref) < 1e-5 and slope < 1e-5 and torch.equal(got[0, 3].double(), G[0, 3]),
                      rel_err_fp32=rel(got, ref), slope_identity=slope,
                      zero_row_unchanged=bool(torch.equal(got[0, 3].double(), G[0, 3])), correction_size=rel(got, G))
            else:
                mm = int((got != ref.bfloat16()).sum())
                check(f"3 weight rows, {name}, bf16 gradient", mm / got.numel() < 1e-3, bf16_mismatch=mm,
                      of=got.numel())

    # ------------------------------------------------------------------ 5. latent point against per-copy
    T0, topk, E, K, F_ = 2048, 4, 16, 384, 448
    scores = torch.rand(T0, E, device=dev, generator=gen)
    scores[:, 0] = -1                                           # expert 0 gets no tokens
    route = scores.topk(topk, dim=-1).indices                   # [T0, topk]
    tok = torch.arange(T0, device=dev).repeat_interleave(topk)
    order = torch.argsort(route.reshape(-1), stable=True)
    tok_of_row = tok[order]
    m = torch.bincount(route.reshape(-1), minlength=E).tolist()
    x_lat = rough(T0, K, gen, scale=0.3)
    _, p, w1, w2, dout = operands(m, K, F_, gen)
    gm = gate_module(E)
    saved = (MX.ROW_CORR, MX.RC_PARTS, MX._LATENT_ON[0])
    try:
        MX.ROW_CORR, MX.RC_PARTS = True, frozenset({"fc1"})
        emu.new_step()

        def mlp_grad(latent):
            MX._LATENT_ON[0] = False
            xl = x_lat.detach().clone().requires_grad_()
            xin = MX.latent_corr_point(xl) if latent else xl
            w1s = [w.detach().clone().requires_grad_() for w in w1]
            w2s = [w.detach().clone().requires_grad_() for w in w2]
            KEEP.extend(w1s + w2s)
            o = MX.fused_swiglu_mlp(xin.index_select(0, tok_of_row), m, p, w1s, w2s, gate=gm)
            o.backward(dout)
            return xl.grad

        g_copy, g_lat = mlp_grad(False), mlp_grad(True)
        MX.RC_PARTS = frozenset()
        g_none = mlp_grad(False)
        emu.end_step()
    finally:
        MX.ROW_CORR, MX.RC_PARTS = saved[0], saved[1]
        MX._LATENT_ON[0] = saved[2]
    check("5 latent point against the sum of per-copy corrections", rel(g_lat, g_copy) < 1e-2,
          rel_err=rel(g_lat, g_copy), correction_size=rel(g_copy, g_none))

    # ------------------------------------------------------------------ 6. time at the 1.5B shapes
    times = {}
    Tr, Kx, Fx, Dx, Ex = 131072, 384, 448, 384, 64
    m = [Tr // Ex] * Ex
    x, p, w1, w2, dout = operands(m, Dx, Fx, gen)
    idx, src, tp, xq, xsc, w1q, w1sc, w2q, w2sc, dq, dsc, pp = kernel_operands(m, x, p, w1, w2, dout)
    sp = (inv_softplus(vals(PL_VALS, Ex)), inv_softplus(vals(PR_VALS, Ex)), vals(B_VALS, Ex))
    times["routed fc1 input: dual quantization"] = dict(
        off=timed(lambda: A.dual_quantize(x, H, src_rows=src)),
        on=timed(lambda: A.dual_quantize(x, H, src_rows=src, rot_rounded=True)))
    times["split pglu: routed fc1 + gate + Q(h) (forward kernel)"] = dict(
        off=timed(lambda: SP.fc1_spglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, spglu=sp)),
        on=timed(lambda: SP.fc1_spglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, spglu=sp, rot_q=True)))
    y, qa, sa, _, _ = SP.fc1_spglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, spglu=sp)
    bw = lambda **kw: SP.fc2_dgrad_spglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, sp, use_sr=True, src_rows=src, **kw)
    t_off = timed(lambda: bw())
    cfg_off = dict(SP._fc2_dgrad_spglu_bwd_kernel.best_config.kwargs, warps=SP._fc2_dgrad_spglu_bwd_kernel.best_config.num_warps)
    t_on = timed(lambda: bw(hq=qa, hs=sa))
    cfg_on = dict(SP._fc2_dgrad_spglu_bwd_kernel.best_config.kwargs, warps=SP._fc2_dgrad_spglu_bwd_kernel.best_config.num_warps)
    times["split pglu: routed fc2 dgrad + gate backward (backward kernel)"] = dict(off=t_off, on=t_on, tile_off=cfg_off,
                                                                                     tile_on=cfg_on)
    times["SwiGLU: routed fc1 + gate + Q(h) (forward kernel)"] = dict(
        off=timed(lambda: SW.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src)),
        on=timed(lambda: SW.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, rot_q=True)))
    y, qa, sa, _, _ = SW.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src)
    bws = lambda **kw: SW.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, use_sr=True, src_rows=src, **kw)
    kcfg = lambda K_: dict(K_.best_config.kwargs, warps=K_.best_config.num_warps)
    t_off = timed(lambda: bws())
    cfg_off = kcfg(SW._fc2_dgrad_swiglu_bwd_kernel)
    t_on = timed(lambda: bws(hq=qa, hs=sa))
    times["SwiGLU: routed fc2 dgrad + gate backward (backward kernel)"] = dict(
        off=t_off, on=t_on, tile_off=cfg_off, tile_on=kcfg(SW._fc2_dgrad_swiglu_bwd_kernel))
    bv = vals(B_VALS, Ex)
    for gname, gkw in (("pglu", dict(pglu=(sp[0], bv))), ("bglu p2 c", dict(bglu2=(bv, vals(C_VALS, Ex))))):
        times[f"{gname}: routed fc1 + gate + Q(h) (forward kernel)"] = dict(
            off=timed(lambda: FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, **gkw)),
            on=timed(lambda: FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, rot_q=True, **gkw)))
        y, qa, sa, _, _ = FS.fc1_swiglu_quant(xq, xsc, w1q, w1sc, idx, pp, H, src_rows=src, **gkw)
        bwg = lambda **kw: FS.fc2_dgrad_swiglu_bwd(dq, dsc, w2q, w2sc, idx, y, pp, H, use_sr=True, src_rows=src,
                                                   **gkw, **kw)
        t_off = timed(lambda: bwg())
        cfg_off = kcfg(FS._fc2_dgrad_swiglu_bwd_kernel)
        t_on = timed(lambda: bwg(hq=qa, hs=sa))
        times[f"{gname}: routed fc2 dgrad + gate backward (backward kernel)"] = dict(
            off=t_off, on=t_on, tile_off=cfg_off, tile_on=kcfg(FS._fc2_dgrad_swiglu_bwd_kernel))
    for name, (t_, k_) in {"latent point [16384, 384]": (16384, 384), "shared / dense fc1 input [16384, 768]":
                           (16384, 768)}.items():
        xx, dd = rough(t_, k_, gen), torch.randn(t_, k_, device=dev, generator=gen).bfloat16()
        times[f"input rows, {name}"] = dict(on=timed(lambda: RC.row_corr(xx, dd)))
    for name, (E_, N_, K_) in {"routed fc1 [64, 896, 384]": (64, 896, 384), "routed fc2 [64, 384, 448]":
                               (64, 384, 448), "shared fc1 [1, 896, 768]": (1, 896, 768),
                               "shared fc2 [1, 768, 448]": (1, 768, 448), "dense fc1 [1, 3840, 768]": (1, 3840, 768),
                               "dense fc2 [1, 768, 1920]": (1, 768, 1920)}.items():
        W = torch.randn(E_, N_, K_, device=dev, generator=gen).bfloat16()
        wq, ws = A.ops.convert_to_mxfp4(W, axis=-1, is_2d_block=True, blockscale_selection="default")
        grads = [torch.randn(N_, K_, device=dev, generator=gen) * 1e-3 for _ in range(E_)]
        ptrs = torch.tensor([g.data_ptr() for g in grads], dtype=torch.int64, device=dev)
        times[f"weight rows, {name}"] = dict(on=timed(lambda: RC.weight_row_corr_(W, wq, ws, ptrs, grads[0])))
    for k_, v_ in times.items():
        off = f"off {v_['off']['median']:.3f} [{v_['off']['lo']:.3f}, {v_['off']['hi']:.3f}]  " if "off" in v_ else ""
        tiles = f"  tiles {v_['tile_off']} -> {v_['tile_on']}" if "tile_on" in v_ else ""
        print(f"TIME  {k_}: {off}on {v_['on']['median']:.3f} [{v_['on']['lo']:.3f}, {v_['on']['hi']:.3f}] ms{tiles}",
              flush=True)
    RES["times_ms"] = times
    RES["all_passed"] = OK[0]
    json.dump(RES, open(out_path, "w"), indent=1)
    print("ALL PASS" if OK[0] else "SOME FAILED", "->", out_path, flush=True)
    return OK[0]


if __name__ == "__main__":
    if sys.argv[1] == "--dump":
        dump(sys.argv[2])
    elif sys.argv[1] == "--compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    else:
        sys.exit(0 if main(sys.argv[1]) else 1)
