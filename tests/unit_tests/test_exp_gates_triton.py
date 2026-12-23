"""EXP_GATE_TRITON: the Triton kernels of megatron/core/exp_gates_triton.py against exp_gates' torch path and an
fp64 truth, at the 1.5B shapes, and the time of both paths. Standalone: python test_exp_gates_triton.py [out.json]

Gates: exp_pglu (learnable p, b), exp_bglu_p2_c (p = 2, learnable b, c), exp_pglu_split (p_L, p_R, b).
Shapes per GPU and micro batch of the 1.5B run: routed MLP 131,072 rows over 64 local experts (uneven counts,
two experts empty), F = 448, router probabilities; shared expert 16,384 rows, one expert, no probabilities.

fp64 truth: the gate written directly, F_p(u) = sign(u) ((1 + |u|)^(1 - p) - 1) / (1 - p), g(x) = F_p(x - b) -
F_p(-b) (+ c x), split pglu with H(u) = F_pL(u) for u < 0 and F_pR(u) for u >= 0; h and every gradient by
autograd in fp64 from the same bf16 inputs and fp32 parameters.
Measured per output: relative error ||a - t|| / ||t|| of the torch path and of the Triton path against the truth
(h, dy gate half, dy value half, dprob, each parameter gradient), and the fraction of bf16 outputs (h, dy) that
are bit-identical between the two paths.
Pass: the Triton error is at most max(1.5 x the torch path's error, 1e-6) for every output.
Times: forward and backward of the gate (h = weighted_glu(y); h.backward(dh)), median of 30 after 10 warm-up
calls, each path.
"""
import json
import statistics
import sys

import torch
import torch.nn.functional as F

from megatron.core import exp_gates as EG

dev = "cuda"
torch.manual_seed(0)


def counts_uneven(n, e, gen):
    w = torch.rand(e, generator=gen) + 0.3
    w[3] = 0.0
    w[17] = 0.0
    c = torch.floor(w / w.sum() * n).long()
    c[0] += n - int(c.sum())
    return [int(x) for x in c]


def F_p(u, p):
    q = 1.0 - p
    return torch.sign(u) * (torch.pow(1.0 + u.abs(), q) - 1.0) / q


def truth(kind, y, prob, params, counts):
    """h (fp64) and the gradients by autograd; params: dict of fp32 [E] tensors (raw values)."""
    y64 = y.double().requires_grad_(True)
    pr64 = prob.double().requires_grad_(True) if prob is not None else None
    P = {k: v.double().requires_grad_(True) for k, v in params.items()}
    cnt = torch.as_tensor(counts, device=y.device)
    rows = lambda t: torch.repeat_interleave(t, cnt, output_size=y.shape[0]).unsqueeze(-1)
    g, v = torch.chunk(y64, 2, dim=-1)
    if kind == "pglu":
        p, b = rows(F.softplus(P["raw_p"])), rows(P["b"])
        gate = F_p(g - b, p) - F_p(-b, p)
    elif kind == "bglu_p2_c":
        b, c = rows(P["b"]), rows(P["c"])
        gate = F_p(g - b, torch.full_like(b, 2.0)) - F_p(-b, torch.full_like(b, 2.0)) + c * g
    else:
        pl, pr, b = rows(F.softplus(P["raw_p_l"])), rows(F.softplus(P["raw_p_r"])), rows(P["b"])
        H = lambda u: torch.where(u < 0, F_p(u, pl), F_p(u, pr))
        gate = H(g - b) - H(-b)
    h = gate * v * (pr64 if pr64 is not None else 1.0)
    return h, y64, pr64, P


def make_gate(kind, E, gen):
    if kind == "pglu":
        m = EG.ExpPGLU(num_local_experts=E)
        m.raw_p.data = (torch.rand(E, generator=gen) * 3.0 - 2.5)          # p = softplus: 0.08 .. 0.97
        m.b.data = torch.rand(E, generator=gen) * 3.0 - 1.0
        names = ["raw_p", "b"]
    elif kind == "bglu_p2_c":
        m = EG.BGLUC_GATES["exp_bglu_p2_c"](num_local_experts=E)
        m.b.data = torch.rand(E, generator=gen) * 3.0 - 1.0
        m.c.data = (torch.rand(E, generator=gen) - 0.5) * 0.1
        names = ["b", "c"]
    else:
        m = EG.ExpPGLUSplit(num_local_experts=E)
        m.raw_p_l.data = torch.rand(E, generator=gen) * 3.0 - 2.5
        m.raw_p_r.data = torch.rand(E, generator=gen) * 3.0 - 2.5
        m.b.data = torch.rand(E, generator=gen) * 3.0 - 1.0
        names = ["raw_p_l", "raw_p_r", "b"]
    return m.to(dev), names


def run_path(m, names, y, prob, counts, dh, triton):
    EG.TRITON = triton
    yy = y.clone().requires_grad_(True)
    pp = prob.clone().requires_grad_(True) if prob is not None else None
    for n in names:
        getattr(m, n).grad = None
    h = m.weighted_glu(yy, pp, counts if len(counts) > 1 else None)
    h.backward(dh)
    return dict(h=h.detach(), dy=yy.grad, dprob=None if pp is None else pp.grad,
                **{n: getattr(m, n).grad.clone() for n in names})


def rel(a, t):
    a, t = a.double(), t.double()
    return float((a - t).norm() / t.norm().clamp(min=1e-300))


def timeit(fn, n=30, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else None
    gen = torch.Generator().manual_seed(1)
    shapes = {"routed": (131072, 64, 448, True), "shared": (16384, 1, 448, False)}
    res, ok = {}, True
    for sname, (N, E, Fd, with_prob) in shapes.items():
        counts = counts_uneven(N, E, gen) if E > 1 else [N]
        y = (torch.randn(N, 2 * Fd, generator=gen) * 1.5).to(torch.bfloat16).to(dev)
        prob = (torch.rand(N, 1, generator=gen) * 0.3).to(dev) if with_prob else None
        dh = (torch.randn(N, Fd, generator=gen) * 1e-3).to(torch.bfloat16).to(dev)
        for kind in ("pglu", "bglu_p2_c", "split_pglu"):
            m, names = make_gate(kind, E, gen)
            params = {n: getattr(m, n).detach().float() for n in names}
            h64, y64, pr64, P = truth("split" if kind == "split_pglu" else kind, y, prob, params, counts)
            h64.backward(dh.double())
            T = dict(h=h64.detach(), dy=y64.grad, dprob=None if pr64 is None else pr64.grad,
                     **{n: P[n].grad for n in names})
            A = run_path(m, names, y, prob, counts, dh, triton=False)
            B = run_path(m, names, y, prob, counts, dh, triton=True)
            key = f"{sname} {kind}"
            r = {}
            for o in ["h", "dy gate half", "dy value half", "dprob"] + names:
                if o == "dprob" and prob is None:
                    continue
                pick = (lambda d: d["dy"][:, :Fd]) if o == "dy gate half" else \
                       (lambda d: d["dy"][:, Fd:]) if o == "dy value half" else (lambda d, o=o: d[o])
                ea, eb = rel(pick(A), pick(T)), rel(pick(B), pick(T))
                passed = eb <= max(1.5 * ea, 1e-6)
                ok &= passed
                r[o] = dict(torch_path=ea, triton=eb, passed=passed)
                print(f"{key:24s} {o:14s} rel. error vs fp64: torch path {ea:.3e}  triton {eb:.3e}  "
                      f"{'ok' if passed else 'FAIL'}", flush=True)
            for o in ("h", "dy"):
                same = float((A[o].view(torch.int16) == B[o].view(torch.int16)).double().mean())
                r[f"{o} bit-identical fraction"] = same
                print(f"{key:24s} {o:14s} bit-identical to the torch path: {same:.6f}", flush=True)
            # times
            for path, tri in (("torch path", False), ("triton", True)):
                EG.TRITON = tri
                yy = y.clone().requires_grad_(True)
                pp = prob.clone().requires_grad_(True) if prob is not None else None
                cnt = counts if len(counts) > 1 else None
                tf = timeit(lambda: m.weighted_glu(yy, pp, cnt))
                hh = m.weighted_glu(yy, pp, cnt)
                tb = timeit(lambda: torch.autograd.grad(hh, [yy] + ([pp] if pp is not None else [])
                                                        + [getattr(m, n) for n in names], dh, retain_graph=True))
                r[f"time {path}"] = dict(forward_ms=tf, backward_ms=tb)
                print(f"{key:24s} time {path:10s} forward {tf:.3f} ms  backward {tb:.3f} ms", flush=True)
            res[key] = r
    EG.TRITON = False
    print("ALL PASS" if ok else "SOME FAILED", flush=True)
    if out:
        json.dump(dict(results=res, all_passed=ok), open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
