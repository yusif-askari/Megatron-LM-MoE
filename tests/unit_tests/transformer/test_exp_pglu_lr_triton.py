"""exp_pglu_lr on the Triton kernels (exp_gates_triton.WeightedPGLULR) against the torch path (exp_gates._WeightedPGLULR,
eager and torch.compile): h, dy, dprob and the per-expert dL/d raw_pL, dL/d raw_pR, dL/db, plus an fp64 check of
the gradients through autograd of the plain definition, and bitwise reproducibility.

Self-contained (loads exp_gates.py by path); needs one GPU:
    srun ... python tests/unit_tests/transformer/test_exp_pglu_lr_triton.py
"""
import contextlib
import importlib.util
import os

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
spec = importlib.util.spec_from_file_location("exp_gates", os.path.join(REPO, "megatron/core/exp_gates.py"))
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)
tg = eg._triton_gates()
DEV = "cuda"
COUNTS = [0, 37, 128, 300, 5, 248, 129, 64, 200, 90]                 # 10 local experts, one empty
# per expert (pL, pR, b): b > 0, b < 0, b = 0, tiny |b|, large b, p from 0.001 to 4, pL = pR, p ~ 1, the trained regime
PLB = [(1.0, 1.0, 1.0), (1.6, 0.35, 2.1), (0.05, 2.0, -0.4), (2.0, 0.5, 0.0), (1.0001, 0.9999, 1e-4),
       (0.43, 0.008, 2.9), (4.0, 0.001, -3.0), (0.37, 1.3, 2.2), (0.999, 1.0, 0.3), (0.3, 3.0, -1e-4)]
FAIL = []


@contextlib.contextmanager
def compiled():
    eg._COMPILED.clear()
    orig = eg._fused
    cache = {}
    eg._fused = lambda fn: cache.setdefault(fn, torch.compile(fn, dynamic=True))
    try:
        yield
    finally:
        eg._fused = orig
        eg._COMPILED.clear()


def rho(p):
    return torch.log(torch.expm1(torch.as_tensor(p, dtype=torch.float64))).float()


def make(counts, plb, F_, scale, seed, with_prob=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = sum(counts)
    y = (torch.randn(N, 2 * F_, generator=g) * scale).to(torch.bfloat16)
    b = torch.tensor([t[2] for t in plb], dtype=torch.float32)
    # inputs exactly at the peak b (bf16 of b) and at 0
    rows = torch.repeat_interleave(b.to(torch.bfloat16), torch.tensor(counts))
    y[:, 0] = rows
    y[:, 1] = 0
    prob = torch.rand(N, 1, generator=g) if with_prob else None
    dh = (torch.randn(N, F_, generator=g)).to(torch.bfloat16)
    rl = rho([t[0] for t in plb])
    rr = rho([t[1] for t in plb])
    to = lambda t: None if t is None else t.to(DEV)
    return to(y), to(prob), to(dh), to(rl), to(rr), to(b)


def run(fn, y, prob, dh, rl, rr, b, counts):
    y = y.clone().requires_grad_()
    pr = prob.clone().requires_grad_() if prob is not None else None
    params = [t.clone().requires_grad_() for t in (rl, rr, b)]
    h = fn.apply(y, pr, *params, counts)
    h.backward(dh)
    return h.detach(), y.grad, None if pr is None else pr.grad, [p.grad for p in params]


def ref64(y, prob, dh, rl, rr, b, counts):
    """fp64 autograd of g(x) = H(x - b) - H(-b), H(u) = F_pL(u) (u < 0), F_pR(u) (u >= 0)."""
    rl, rr, b = (t.double().clone().requires_grad_() for t in (rl, rr, b))
    pl, pr = F.softplus(rl), F.softplus(rr)
    idx = torch.repeat_interleave(torch.arange(len(counts), device=DEV), torch.tensor(counts, device=DEV))
    gx, v = torch.chunk(y.double(), 2, dim=-1)
    PL, PR, B = pl[idx, None], pr[idx, None], b[idx, None]

    def Fp(u, p):
        l = torch.log1p(u.abs())
        z = (1.0 - p) * l
        small = z.abs() < 1e-6
        zs = torch.where(small, torch.ones_like(z), z)
        return torch.sign(u) * l * torch.where(small, 1.0 + z * (0.5 + z / 6.0), torch.expm1(zs) / zs)

    def H(u):
        return torch.where(u < 0, Fp(u, PL), Fp(u, PR))

    gate = H(gx - B) - H(-B)
    h = gate * v * (prob.double() if prob is not None else 1.0)
    h.backward(dh.double())
    return [t.grad for t in (rl, rr, b)]


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def check(name, cond, msg):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}: {msg}")
    if not cond:
        FAIL.append(name)


def compare(label, counts, plb, F_, scale, seed, with_prob=True, noncontig_dh=False):
    print(f"\n{label}: N = {sum(counts)}, E = {len(counts)}, F = {F_}, input std {scale}, prob {with_prob}")
    args = make(counts, plb, F_, scale, seed, with_prob)
    y, prob, dh, rl, rr, b = args
    if noncontig_dh:
        dh = torch.cat([dh, dh], dim=-1)[:, ::2]
        assert not dh.is_contiguous()
    tri = run(tg.WeightedPGLULR, y, prob, dh, rl, rr, b, counts)
    tri2 = run(tg.WeightedPGLULR, y, prob, dh, rl, rr, b, counts)
    eager = run(eg._WeightedPGLULR, y, prob, dh, rl, rr, b, counts)
    with compiled():
        comp = run(eg._WeightedPGLULR, y, prob, dh, rl, rr, b, counts)
    same = all(torch.equal(a, c) for a, c in zip(tri[:3] + tuple(tri[3]), tri2[:3] + tuple(tri2[3])) if a is not None)
    check("reproducible", same, "two runs bitwise equal" if same else "runs differ")
    for ref_name, ref in (("eager", eager), ("compiled", comp)):
        h_diff = (tri[0].float() - ref[0].float()).abs()
        ne = (tri[0] != ref[0]).float().mean().item()
        # bf16 outputs: at most one rounding step apart (fp32 results differ in the last bits)
        ulp = ref[0].float().abs().clamp_min(1e-30) * 2.0 ** -7
        check(f"h vs {ref_name}", bool((h_diff <= ulp * 1.01 + 1e-30).all()),
              f"{ne:.2e} of elements differ, max |diff| / bf16 step {(h_diff / ulp).max().item():.2f}")
        d_diff = (tri[1].float() - ref[1].float()).abs()
        ulp = ref[1].float().abs().clamp_min(1e-30) * 2.0 ** -7
        check(f"dy vs {ref_name}", bool((d_diff <= ulp * 1.01 + 1e-30).all()),
              f"{(tri[1] != ref[1]).float().mean().item():.2e} of elements differ, "
              f"max |diff| / bf16 step {(d_diff / ulp).max().item():.2f}")
        if prob is not None:
            r = rel(tri[2], ref[2])
            check(f"dprob vs {ref_name}", r < 1e-5, f"relative difference {r:.2e}")
        for pn, a, c in zip(("raw_pL", "raw_pR", "b"), tri[3], ref[3]):
            r = (a.double() - c.double()).abs().max().item() / c.double().abs().max().clamp_min(1e-30).item()
            check(f"d{pn} vs {ref_name}", r < 1e-4, f"max difference / max |grad| {r:.2e}")
    g64 = ref64(y, prob, dh, rl, rr, b, counts)
    for pn, a, c, e in zip(("raw_pL", "raw_pR", "b"), tri[3], g64, eager[3]):
        r = (a.double() - c).abs().max().item() / c.abs().max().clamp_min(1e-30).item()
        r_e = (e.double() - c).abs().max().item() / c.abs().max().clamp_min(1e-30).item()
        check(f"d{pn} vs fp64 autograd", r < max(1e-3, 2 * r_e),
              f"max difference / max |grad| {r:.2e} (torch path {r_e:.2e})")


def check_coefficients():
    print("\ncoefficient table")
    rl = rho([t[0] for t in PLB]).to(DEV)
    rr = rho([t[1] for t in PLB]).to(DEV)
    b = torch.tensor([t[2] for t in PLB], device=DEV)
    a = tg.coefficients(rl, rr, b)
    ref = eg._pglu_lr_coefficients(rl, rr, b)
    d = ((a - ref).abs() / ref.abs().clamp_min(1e-6)).max().item()
    check("table vs eager", d < 1e-5, f"max relative difference {d:.2e}")


def main():
    torch.manual_seed(0)
    check_coefficients()
    compare("10 experts, one empty", COUNTS, PLB, 448, 1.0, 1)
    compare("10 experts, MXFP4-scale inputs", COUNTS, PLB, 448, 30.0, 2)
    compare("10 experts, F not a multiple of the block, non-contiguous dh", COUNTS, PLB, 200, 3.0, 3,
            noncontig_dh=True)
    compare("one expert, no prob (shared expert / dense layer)", [4096], [(1.6, 0.35, 2.1)], 448, 1.0, 4,
            with_prob=False)
    g = torch.Generator().manual_seed(5)
    counts = torch.distributions.Multinomial(131072, torch.ones(64)).sample().long().tolist()
    plb = [(0.4 + 1.6 * torch.rand(1, generator=g).item(), 0.01 + 1.0 * torch.rand(1, generator=g).item(),
            -1.0 + 4.0 * torch.rand(1, generator=g).item()) for _ in range(64)]
    compare("64 experts, 1.5B shape", counts, plb, 448, 1.0, 6)
    print("\nALL PASSED" if not FAIL else f"\nFAILED: {FAIL}")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
