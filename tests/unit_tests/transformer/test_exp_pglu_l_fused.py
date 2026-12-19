"""exp_pglu_l (exp_gates.ExpPGLUL): identity right of the peak b, slope (1 + |x - b|)^-p left of it, learnable
p = softplus(rho) and b per expert (split PGLU with p_R = 0), on fused kernels (fp32 coefficients, h rounded to bf16
once, analytic backward, per-expert dL/drho, dL/db). Checked against fp64 autograd of the plain definition
g(x) = G(x - b) - G(-b), G(u) = u (u >= 0), F_p(u) (u < 0), on the eager and the torch.compile path, and against
exp_pglu_lr with p_R -> 0 (an independent kernel).

Self-contained (loads exp_gates.py by path); needs one GPU:
    srun ... python tests/unit_tests/transformer/test_exp_pglu_l_fused.py
"""
import contextlib
import importlib.util
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
spec = importlib.util.spec_from_file_location("exp_gates", os.path.join(REPO, "megatron/core/exp_gates.py"))
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)
DEV = "cuda"
NAME = "exp_pglu_l"
COUNTS = [0, 37, 128, 300, 5, 248, 129, 64, 200, 90]                 # 10 local experts, one empty
# per expert (p, b): b > 0, b < 0, b = 0, tiny |b|, large b, p from 0.001 to 4 incl. p ~ 1, the 3B regime
PB = [(1.0, 1.0), (0.64, 6.7), (0.05, -0.4), (2.0, 0.0), (1.0001, 1e-4), (0.001, 10.0), (4.0, -3.0), (0.37, 2.2),
      (0.999, 0.3), (0.3, -1e-4)]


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


def _Fneg64(u, p):
    """F_p(u) for u <= 0 in fp64: -((1 - u)^(1-p) - 1)/(1 - p), ln at p = 1 (autograd slope 1 at u = 0)."""
    t = -u
    l = torch.log1p(t)
    z = (1.0 - p) * l
    small = z.abs() < 1e-6
    zs = torch.where(small, torch.ones_like(z), z)
    return -l * torch.where(small, 1.0 + z * (0.5 + z / 6.0), torch.expm1(zs) / zs)


def _G64(u, p):
    return torch.where(u >= 0, u, _Fneg64(torch.clamp(u, max=0.0), p))


def _gate64(x, b, p):
    return _G64(x - b, p) - _G64(-b, p)


def _truth(y, prob, raw_p, b, counts):
    leaf = lambda t: t.double().detach().requires_grad_()
    lv = dict(y=leaf(y), prob=leaf(prob), raw_p=leaf(raw_p), b=leaf(b))
    rep = lambda t: torch.repeat_interleave(t, torch.as_tensor(counts, device=y.device)).unsqueeze(-1)
    p, br = rep(F.softplus(lv["raw_p"])), rep(lv["b"])
    g, v = lv["y"].chunk(2, -1)
    return _gate64(g, br, p) * v * lv["prob"], lv


def _rel(a, r):
    return ((a.double() - r).norm() / r.norm().clamp_min(1e-300)).item()


def _model(pb):
    m = eg.GATES[NAME](num_local_experts=len(pb)).to(DEV)
    t = torch.tensor(pb, device=DEV, dtype=torch.float64)
    with torch.no_grad():
        m.raw_p.copy_(torch.log(torch.expm1(t[:, 0]))); m.b.copy_(t[:, 1])
    return m


def _inputs(seed, b, scale):
    torch.manual_seed(seed)
    n, f = sum(COUNTS), 256
    y = (torch.randn(n, 2 * f, device=DEV) * scale).bfloat16()
    br = torch.repeat_interleave(b, torch.tensor(COUNTS, device=DEV)).unsqueeze(-1).expand(n, f)
    near = torch.rand(n, f, device=DEV) < 0.2
    y[:, :f][near] = (br[near] + torch.randn_like(br[near])).bfloat16()
    tie = torch.rand(n, f, device=DEV) < 0.02
    y[:, :f][tie] = br[tie].bfloat16()
    y[:, :f][torch.rand(n, f, device=DEV) < 0.01] = 0
    small = torch.rand(n, f, device=DEV) < 0.02
    y[:, :f][small] = (torch.randn_like(br[small]) * 1e-3).bfloat16()
    prob = torch.rand(n, 1, device=DEV) * 0.3
    dh = (torch.randn(n, f, device=DEV) * 1e-2).bfloat16()
    return y, prob, dh


def _check(m, y, prob, dh, tol_param=1e-4):
    yy, pr = y.clone().requires_grad_(True), prob.clone().requires_grad_(True)
    h = m.weighted_glu(yy, pr, COUNTS)
    assert h.dtype == torch.bfloat16
    h.backward(dh)
    h_t, lv = _truth(y, prob, m.raw_p.detach(), m.b.detach(), COUNTS)
    h_t.backward(dh.double())
    hb = h_t.detach().to(torch.bfloat16)
    mism = (h != hb).float().mean().item()
    ulp = torch.exp2(torch.floor(torch.log2(hb.float().abs().clamp_min(2.0 ** -126))) - 7)
    maxulp = ((h.float() - h_t.detach().float()).abs() / ulp).max().item()
    assert mism < 5e-4, mism
    assert maxulp <= 0.51, maxulp
    assert _rel(yy.grad, lv["y"].grad) < 1.8e-3, _rel(yy.grad, lv["y"].grad)
    assert _rel(pr.grad, lv["prob"].grad) < 1e-5, _rel(pr.grad, lv["prob"].grad)
    for name in ("raw_p", "b"):
        g = getattr(m, name).grad
        r = _rel(g, lv[name].grad)
        assert r < tol_param, (name, r)
        nz = lv[name].grad.abs() > 1e-12 * lv[name].grad.abs().max()
        assert (torch.sign(g[nz]) == torch.sign(lv[name].grad[nz].float())).all(), name
        assert g[0].item() == 0.0, name
        assert getattr(m, name).dtype == torch.float32 and getattr(m, name).keep_fp32
    return mism, maxulp


def test_vs_fp64_eager_and_compiled():
    for scale in (2.0, 100.0, 500.0):
        for mode in ("eager", "compiled"):
            ctx = compiled() if mode == "compiled" else contextlib.nullcontext()
            with ctx:
                m = _model(PB)
                y, prob, dh = _inputs(1, m.b.detach(), scale)
                mism, maxulp = _check(m, y, prob, dh)
            print(f"   scale {scale:5.0f} {mode:8s}: h != bf16(truth) {mism:.1e}, max {maxulp:.2f} ulp")


def test_gate_slope_and_cancellation():
    """Gate alone and the backward kernel's slope vs fp64: g(0) = 0, slope 1 at and right of b,
    (1 + |x - b|)^-p left of it; relative accuracy of g down to |x| = 1e-6 (no cancellation)."""
    m = _model(PB)
    E = len(PB)
    bb = m.b.detach().double()
    pp = F.softplus(m.raw_p.detach().double())
    eps = torch.tensor([-1e-3, 0.0, 1e-3], device=DEV)
    xs = torch.cat([(m.b.detach().unsqueeze(-1) + eps).reshape(-1),
                    torch.linspace(-500, 500, 401, device=DEV).repeat(E),
                    (torch.logspace(-6, -1, 11, device=DEV) * torch.tensor([[1.0], [-1.0]], device=DEV))
                    .reshape(-1).repeat(E)])
    ids = torch.cat([torch.arange(E, device=DEV).repeat_interleave(3), torch.arange(E, device=DEV).repeat_interleave(401),
                     torch.arange(E, device=DEV).repeat_interleave(22)])
    x64, b64, p64 = xs.double(), bb[ids], pp[ids]
    coef = eg.pglu_coefficients(m.raw_p, m.b).index_select(0, ids)
    g_in = xs.unsqueeze(-1).float()
    d_g, _, _, _ = eg._pglu_l_bwd(torch.ones_like(g_in), g_in, torch.ones_like(g_in), coef, torch.ones(1, 1, device=DEV))
    slope = d_g.double().squeeze(-1)
    want = torch.where(x64 < b64, (1 + (b64 - x64)) ** (-p64), torch.ones_like(x64))
    err_s = ((slope - want).abs() / want).max().item()
    gate = m(xs, expert_ids=ids).double()
    g64 = _gate64(x64, b64, p64)
    err_g = ((gate - g64).abs() / g64.abs().clamp_min(1e-30)).max().item()
    print(f"   slope vs fp64: max relative error {err_s:.1e}; gate vs fp64 (incl. |x| down to 1e-6): {err_g:.1e}")
    assert err_s < 2e-6, err_s
    assert err_g < 2e-6, err_g
    assert ((slope[:3 * E].reshape(E, 3) - 1.0).abs() < 2e-2).all()  # continuous at b (p up to 4, step 1e-3)
    assert m(torch.zeros(E, device=DEV), expert_ids=torch.arange(E, device=DEV)).abs().max().item() == 0.0


def test_matches_split_pglu_with_pr_to_zero():
    """exp_pglu_lr with p_L = p, p_R = 1e-7 is the same function up to O(1e-7): an independent kernel."""
    m = _model(PB)
    lr = eg.ExpPGLULR(num_local_experts=len(PB)).to(DEV)
    with torch.no_grad():
        lr.raw_pl.copy_(m.raw_p); lr.raw_pr.fill_(float(torch.log(torch.expm1(torch.tensor(1e-7, dtype=torch.float64)))))
        lr.b.copy_(m.b)
    y, prob, dh = _inputs(7, m.b.detach(), 50.0)
    outs = []
    for mod in (m, lr):
        yy, pr = y.clone().requires_grad_(True), prob.clone().requires_grad_(True)
        h = mod.weighted_glu(yy, pr, COUNTS)
        h.backward(dh)
        outs.append((h, yy.grad, pr.grad, mod.b.grad))
    hm = (outs[0][0] != outs[1][0]).float().mean().item()
    rb = _rel(outs[0][3], outs[1][3].double())
    rp = _rel(m.raw_p.grad, lr.raw_pl.grad.double())
    print(f"   vs exp_pglu_lr (p_R = 1e-7): h differs in {hm:.1e} of entries; dL/db {rb:.1e}, dL/drho {rp:.1e}")
    assert hm < 1e-3 and _rel(outs[0][1], outs[1][1].double()) < 1e-3 and rb < 1e-4 and rp < 1e-4


def test_single_expert_and_coefficients():
    m = eg.GATES[NAME]().to(DEV)
    assert NAME in eg.LEARNABLE_GATES
    c = m.coefficients()
    assert set(c) == {"pL", "b"} and abs(c["pL"].item() - 1) < 1e-6 and c["b"].item() == 1.0
    torch.manual_seed(5)
    y = (torch.randn(1000, 512, device=DEV) * 3).bfloat16()
    yy = y.clone().requires_grad_(True)
    h = m.weighted_glu(yy)
    g64 = _gate64(y[:, :256].double(), torch.tensor(1.0, device=DEV, dtype=torch.float64),
                  F.softplus(m.raw_p.detach().double()))
    assert (h != (g64 * y[:, 256:].double()).to(torch.bfloat16)).float().mean().item() < 5e-4
    h.float().sum().backward()
    assert m.b.grad is not None and m.raw_p.grad is not None and torch.isfinite(yy.grad.float()).all()


if __name__ == "__main__":
    torch.manual_seed(0)
    fails = 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                           # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - fails}/{len(tests)} passed")
    sys.exit(1 if fails else 0)
