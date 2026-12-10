"""exp_floorglu_p0.75 (exp_gates.ExpFloorGLU): identity right of the peak b, slope c + (1 - c)(1 + |x - b|)^-3/4
left of it, learnable b and c = sigmoid(gamma) per expert, on fused kernels (fp32 coefficients, h rounded to bf16
once, analytic backward, per-expert dL/dgamma, dL/db). Checked against fp64 autograd of the plain definition
g(x) = G(x - b) - G(-b), G(u) = u (u >= 0), c u - 4 (1 - c)((1 - u)^(1/4) - 1) (u < 0), on the eager and the
torch.compile path.

Self-contained (loads exp_gates.py by path); needs one GPU:
    srun ... python tests/unit_tests/transformer/test_exp_floorglu_fused.py
"""
import contextlib
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
spec = importlib.util.spec_from_file_location("exp_gates", os.path.join(REPO, "megatron/core/exp_gates.py"))
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)
DEV = "cuda"
NAME = "exp_floorglu_p0.75"
COUNTS = [0, 37, 128, 300, 5, 248, 129, 64, 200, 90]                 # 10 local experts, one empty
# per expert (b, c): b > 0, b < 0, b = 0, tiny b, large b, c near 0 and 1, the fitted 3B regime (b ~ 6, c ~ 0.04;
# b ~ -0.4, c ~ 0.75)
BC = [(1.0, 0.1), (6.7, 0.04), (-0.4, 0.75), (0.0, 0.3), (1e-4, 0.5), (10.0, 0.001), (-3.0, 0.999), (2.2, 0.17),
      (0.3, 0.6), (-1e-4, 0.05)]


@contextlib.contextmanager
def compiled():
    """Run the fused functions under torch.compile (as in training, where Megatron's jit_fuser is torch.compile)."""
    eg._COMPILED.clear()
    orig = eg._fused
    cache = {}
    eg._fused = lambda fn: cache.setdefault(fn, torch.compile(fn, dynamic=True))
    try:
        yield
    finally:
        eg._fused = orig
        eg._COMPILED.clear()


def _G64(u, c):
    """G(u) in fp64: u right of the peak, c u - 4 (1 - c)((1 - u)^(1/4) - 1) left of it (autograd slope 1 at u = 0)."""
    um = torch.clamp(u, max=0.0)
    return torch.where(u >= 0, u, c * um - 4.0 * (1.0 - c) * ((1.0 - um) ** 0.25 - 1.0))


def _gate64(x, b, c):
    return _G64(x - b, c) - _G64(-b, c)


def _truth(y, prob, raw_c, b, counts):
    leaf = lambda t: t.double().detach().requires_grad_()
    lv = dict(y=leaf(y), prob=leaf(prob), raw_c=leaf(raw_c), b=leaf(b))
    rep = lambda t: torch.repeat_interleave(t, torch.as_tensor(counts, device=y.device)).unsqueeze(-1)
    c, br = rep(torch.sigmoid(lv["raw_c"])), rep(lv["b"])
    g, v = lv["y"].chunk(2, -1)
    return _gate64(g, br, c) * v * lv["prob"], lv


def _rel(a, r):
    return ((a.double() - r).norm() / r.norm().clamp_min(1e-300)).item()


def _model(bc):
    m = eg.GATES[NAME](num_local_experts=len(bc)).to(DEV)
    t = torch.tensor(bc, device=DEV, dtype=torch.float64)
    with torch.no_grad():
        m.b.copy_(t[:, 0]); m.raw_c.copy_(torch.log(t[:, 1] / (1 - t[:, 1])))
    return m


def _inputs(seed, b, scale):
    torch.manual_seed(seed)
    n, f = sum(COUNTS), 256
    y = (torch.randn(n, 2 * f, device=DEV) * scale).bfloat16()
    br = torch.repeat_interleave(b, torch.tensor(COUNTS, device=DEV)).unsqueeze(-1).expand(n, f)
    near = torch.rand(n, f, device=DEV) < 0.2                       # near the peak
    y[:, :f][near] = (br[near] + torch.randn_like(br[near])).bfloat16()
    tie = torch.rand(n, f, device=DEV) < 0.02                       # exactly at bf16(b)
    y[:, :f][tie] = br[tie].bfloat16()
    y[:, :f][torch.rand(n, f, device=DEV) < 0.01] = 0
    small = torch.rand(n, f, device=DEV) < 0.02                     # near x = 0 (cancellation region)
    y[:, :f][small] = (torch.randn_like(br[small]) * 1e-3).bfloat16()
    prob = torch.rand(n, 1, device=DEV) * 0.3
    dh = (torch.randn(n, f, device=DEV) * 1e-2).bfloat16()
    return y, prob, dh


def _check(m, y, prob, dh, tol_param=1e-4):
    yy, pr = y.clone().requires_grad_(True), prob.clone().requires_grad_(True)
    h = m.weighted_glu(yy, pr, COUNTS)
    assert h.dtype == torch.bfloat16
    h.backward(dh)
    h_t, lv = _truth(y, prob, m.raw_c.detach(), m.b.detach(), COUNTS)
    h_t.backward(dh.double())
    hb = h_t.detach().to(torch.bfloat16)
    mism = (h != hb).float().mean().item()
    ulp = torch.exp2(torch.floor(torch.log2(hb.float().abs().clamp_min(2.0 ** -126))) - 7)    # one bf16 ulp
    maxulp = ((h.float() - h_t.detach().float()).abs() / ulp).max().item()
    assert mism < 5e-4, mism                                         # one rounding: ties only
    assert maxulp <= 0.51, maxulp
    assert _rel(yy.grad, lv["y"].grad) < 1.8e-3, _rel(yy.grad, lv["y"].grad)     # bf16 rounding of d(y)
    assert _rel(pr.grad, lv["prob"].grad) < 1e-5, _rel(pr.grad, lv["prob"].grad)
    for name in ("raw_c", "b"):
        g = getattr(m, name).grad
        r = _rel(g, lv[name].grad)
        assert r < tol_param, (name, r)
        nz = lv[name].grad.abs() > 1e-12 * lv[name].grad.abs().max()
        assert (torch.sign(g[nz]) == torch.sign(lv[name].grad[nz].float())).all(), name
        assert g[0].item() == 0.0, name                              # empty expert
        assert getattr(m, name).dtype == torch.float32 and getattr(m, name).keep_fp32
    return mism, maxulp


def test_vs_fp64_eager_and_compiled():
    for scale in (2.0, 100.0, 500.0):
        for mode in ("eager", "compiled"):
            ctx = compiled() if mode == "compiled" else contextlib.nullcontext()
            with ctx:
                m = _model(BC)
                y, prob, dh = _inputs(1, m.b.detach(), scale)
                mism, maxulp = _check(m, y, prob, dh)
            print(f"   scale {scale:5.0f} {mode:8s}: h != bf16(truth) {mism:.1e}, max {maxulp:.2f} ulp")


def test_gate_slope_and_cancellation():
    """Gate alone and the backward kernel's slope vs fp64: g(0) = 0, slope 1 at and right of b, -> c far left,
    c + (1 - c)(1 + |x - b|)^-3/4 in between; relative accuracy of g near x = 0 (no cancellation)."""
    m = _model(BC)
    E = len(BC)
    bb = m.b.detach().double()
    cc = torch.sigmoid(m.raw_c.detach().double())
    eps = torch.tensor([-1e-3, 0.0, 1e-3], device=DEV)
    xs = torch.cat([(m.b.detach().unsqueeze(-1) + eps).reshape(-1),                         # around each peak
                    torch.linspace(-500, 500, 401, device=DEV).repeat(E),                   # wide range
                    (torch.logspace(-6, -1, 11, device=DEV) * torch.tensor([[1.0], [-1.0]], device=DEV))
                    .reshape(-1).repeat(E)])                                                # near x = 0, both signs
    ids = torch.cat([torch.arange(E, device=DEV).repeat_interleave(3), torch.arange(E, device=DEV).repeat_interleave(401),
                     torch.arange(E, device=DEV).repeat_interleave(22)])
    x64, b64, c64 = xs.double(), bb[ids], cc[ids]
    coef = eg.floor_coefficients(m.raw_c, m.b).index_select(0, ids)
    g_in = xs.unsqueeze(-1).float()
    d_g, _, _, _ = eg._floor_bwd(torch.ones_like(g_in), g_in, torch.ones_like(g_in), coef, torch.ones(1, 1, device=DEV))
    slope = d_g.double().squeeze(-1)
    want = torch.where(x64 < b64, c64 + (1 - c64) * (1 + (b64 - x64)) ** -0.75, torch.ones_like(x64))
    err_s = ((slope - want).abs() / want).max().item()
    gate = m(xs, expert_ids=ids).double()
    g64 = _gate64(x64, b64, c64)
    err_g = ((gate - g64).abs() / g64.abs().clamp_min(1e-30)).max().item()
    print(f"   slope vs fp64: max relative error {err_s:.1e}; gate vs fp64 (incl. |x| down to 1e-6): {err_g:.1e}")
    assert err_s < 2e-6, err_s
    assert err_g < 2e-6, err_g                                      # fp32: no cancellation near x = 0
    assert ((slope[:3 * E].reshape(E, 3) - 1.0).abs() < 2e-3).all()  # continuous at b
    assert (slope >= c64.float().double() * (1 - 1e-6)).all()        # never below the floor
    assert m(torch.zeros(E, device=DEV), expert_ids=torch.arange(E, device=DEV)).abs().max().item() == 0.0


def test_single_expert_and_coefficients():
    """Dense / shared MLP (one expert, no probs), init (b = 1, c = 0.1), coefficients() for glu-stats, registry."""
    m = eg.GATES[NAME]().to(DEV)
    assert NAME in eg.LEARNABLE_GATES
    c = m.coefficients()
    assert set(c) == {"c", "b"} and abs(c["c"].item() - 0.1) < 1e-6 and c["b"].item() == 1.0
    torch.manual_seed(5)
    y = (torch.randn(1000, 512, device=DEV) * 3).bfloat16()
    yy = y.clone().requires_grad_(True)
    h = m.weighted_glu(yy)
    g64 = _gate64(y[:, :256].double(), torch.tensor(1.0, device=DEV, dtype=torch.float64),
                  torch.sigmoid(m.raw_c.detach().double()))
    ref = (g64 * y[:, 256:].double()).to(torch.bfloat16)
    assert (h != ref).float().mean().item() < 5e-4
    h.float().sum().backward()
    assert m.b.grad is not None and m.raw_c.grad is not None and torch.isfinite(yy.grad.float()).all()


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
