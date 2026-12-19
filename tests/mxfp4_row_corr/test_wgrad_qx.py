#!/usr/bin/env python3
"""Unit test of MXFP4_ROW_CORR_WGRAD_QX in megatron/core/mxfp4_emulation.py (GPU).

With the switch on, the wgrad GEMM of every weight that gets the row correction takes Q_K(x), the forward's
rounded input, in place of the bf16 x. Checks, with stochastic rounding replaced by round-to-nearest:
  1. switch off: forward, dx and dW (before and after apply_weight_row_corr) are bit-identical to the file of
     commit fa672373 (MXFP4_EMULATION_REF_FA67, else `git show fa672373:...`), with the correction off and on,
     dense and grouped GEMMs, recipes plain and alto;
  2. the Q_K(x) the backward recomputes is bit-identical to the forward's rounded operand (debug counts of
     MXFP4_ROW_CORR_WGRAD_QX_CHECK) for the placements of the model: routed fc1 behind the latent correction
     point, routed fc2 behind the weighted SwiGLU (fused dx correction), shared-expert fc1 / fc2 and the dense
     MLP fc1 / fc2 (dense GEMMs, SwiGLU in between);
  3. weight-row slope: after apply_weight_row_corr, W_j·dW_j' against the true S_j = sum_t dY_tj Y_tj, with
     Y_tj = Q_K(x_t)·Q(W)_j in fp32. Reported as the relative error ||slope - S|| / ||S|| and the regression
     coefficient beta = slope·S / S·S (1 = no systematic error), with the switch off and on. With the switch on
     the remaining difference must be the token-axis rounding of the two wgrad operands alone: the slope from
     Q_tok(H·dY)ᵀ Q_tok(H·Q_K(x)) computed here directly must match up to the bf16 rounding of dW (checked to 2e-2 of ||S||, as test_row_corr.py checks W·dW_corr). The parts of
     that rounding (H·dY rounded alone, H·Q_K(x) rounded alone) are reported;
  4. switch on, correction off: gradients unchanged (the switch only acts on corrected weights).
Run: python3 test_wgrad_qx.py   (prints PASS / FAIL per check with the measured error, exit 1 on any failure)
"""
import importlib.util
import os
import subprocess
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
NEW = os.path.join(ROOT, "megatron", "core", "mxfp4_emulation.py")
REF = os.environ.get("MXFP4_EMULATION_REF_FA67")
if REF is None:
    src = subprocess.run(["git", "-C", ROOT, "show", "fa672373:megatron/core/mxfp4_emulation.py"],
                         check=True, capture_output=True, text=True).stdout
    REF = os.path.join(tempfile.mkdtemp(), "mxfp4_emulation_fa672373.py")
    open(REF, "w").write(src)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M, O = load(NEW, "mx_new"), load(REF, "mx_fa67")
for mod in (M, O):
    mod._FORCE_RNE = True
dev = "cuda"
FAIL = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)
    if not ok:
        FAIL.append(name)


def reset(mod):
    mod._H.clear()
    mod._H_GEN.manual_seed(20261006)
    mod._OFFERS.clear()
    mod._WREG.clear()


def run_linear(mod, corr, x0, w0, dy, recipe):
    mod._ROW_CORR = corr
    reset(mod)
    x, w = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    y = mod.linear(x, w, "alto", recipe)
    y.backward(dy)
    pre = w.grad.clone()
    mod.apply_weight_row_corr()
    return y.detach(), x.grad, pre, w.grad


def run_grouped(mod, corr, x0, ws0, dy, splits, recipe):
    mod._ROW_CORR = corr
    reset(mod)
    x = x0.clone().requires_grad_(True)
    ws = [w.clone().requires_grad_(True) for w in ws0]
    y = mod.grouped_linear(x, splits, ws, "alto", recipe)
    y.backward(dy)
    pre = torch.stack([w.grad for w in ws]).clone()
    mod.apply_weight_row_corr()
    return y.detach(), x.grad, pre, torch.stack([w.grad for w in ws])


def data(T, K, N):
    x = (torch.randn(T, K, device=dev) * torch.exp(torch.randn(T, 1, device=dev))).bfloat16()
    w = (torch.randn(N, K, device=dev) / K ** 0.5).bfloat16()
    return x, w


torch.manual_seed(0)
splits = [37, 64, 0, 101, 300]
# ---------------- 1 and 4: switch off == fa672373; switch on without correction unchanged
for recipe in ("plain", "alto"):
    x0, w0 = data(300, 256, 192)
    dy = torch.randn(300, 192, device=dev).bfloat16()
    xg, _ = data(sum(splits), 96, 64)
    wsg = [data(1, 96, 64)[1] for _ in splits]
    dyg = torch.randn(sum(splits), 64, device=dev).bfloat16()
    for corr in (False, True):
        M._WGRAD_QX = False
        a, b = run_linear(M, corr, x0, w0, dy, recipe), run_linear(O, corr, x0, w0, dy, recipe)
        check(f"switch off == fa672373, linear/{recipe}, correction {'on' if corr else 'off'}",
              all(torch.equal(u, v) for u, v in zip(a, b)))
        a, b = run_grouped(M, corr, xg, wsg, dyg, splits, recipe), run_grouped(O, corr, xg, wsg, dyg, splits, recipe)
        check(f"switch off == fa672373, grouped/{recipe}, correction {'on' if corr else 'off'}",
              all(torch.equal(u, v) for u, v in zip(a, b)))
    M._WGRAD_QX = True
    a, b = run_linear(M, False, x0, w0, dy, recipe), run_linear(O, False, x0, w0, dy, recipe)
    c, d = run_grouped(M, False, xg, wsg, dyg, splits, recipe), run_grouped(O, False, xg, wsg, dyg, splits, recipe)
    check(f"switch on, correction off == fa672373, {recipe}",
          all(torch.equal(u, v) for u, v in zip(a + c, b + d)))

# ---------------- 2: Q_K(x) of the backward == the forward's, in the model's placements
from megatron.core.fusions import fused_bias_swiglu as S  # noqa: E402

# the fused SwiGLU path talks to the package module megatron.core.mxfp4_emulation; use that one here
from megatron.core import mxfp4_emulation as P  # noqa: E402

P._FORCE_RNE = True
P._ROW_CORR, P._WGRAD_QX, P._QX_CHECK_ON, P._ACT_RULE = True, True, True, "alto"
for recipe in ("plain", "alto"):
    reset(P)
    P._QX_CHECK.clear()
    E, topk, Tt, D, F = 8, 4, 200, 384, 448
    # routed: latent point -> grouped fc1 -> weighted SwiGLU -> grouped fc2
    lat = (torch.randn(Tt, D, device=dev) * torch.exp(torch.randn(Tt, 1, device=dev))).bfloat16().requires_grad_(True)
    route = torch.stack([torch.randperm(E, device=dev)[:topk] for _ in range(Tt)])
    flat = route.flatten()
    order = torch.argsort(flat, stable=True)
    tok = torch.arange(Tt, device=dev).repeat_interleave(topk)[order]
    sp = torch.bincount(flat, minlength=E).tolist()
    w1 = [(torch.randn(2 * F, D, device=dev) / D ** 0.5).bfloat16().requires_grad_(True) for _ in range(E)]
    w2 = [(torch.randn(D, F, device=dev) / F ** 0.5).bfloat16().requires_grad_(True) for _ in range(E)]
    prob = torch.rand(len(tok), 1, device=dev, requires_grad=True)
    xr = P.latent_corr_point(lat)
    z = P.grouped_linear(xr[tok], sp, w1, "alto", recipe, ("routed", 2, "fc1"), False)
    h = S.weighted_bias_swiglu_impl(z, None, prob)
    claimed = P._claim_offer(h)
    out_r = P.grouped_linear(h, sp, w2, "alto", recipe, ("routed", 2, "fc2"), not claimed)
    # shared expert and dense MLP: dense GEMMs with SwiGLU in between (fc2 dx fused into the SwiGLU backward)
    outs = []
    for site in ("shared", "dense"):
        x = (torch.randn(Tt, D, device=dev)).bfloat16().requires_grad_(True)
        v1 = (torch.randn(2 * F, D, device=dev) / D ** 0.5).bfloat16().requires_grad_(True)
        v2 = (torch.randn(D, F, device=dev) / F ** 0.5).bfloat16().requires_grad_(True)
        zz = P.linear(x, v1, "alto", recipe, (site, 1 if site == "dense" else 2, "fc1"))
        hh = S.bias_swiglu_impl(zz, None)
        cl = P._claim_offer(hh)
        outs.append(P.linear(hh, v2, "alto", recipe, (site, 1 if site == "dense" else 2, "fc2"), not cl))
    loss = out_r.float().pow(2).sum() + sum(o.float().pow(2).sum() for o in outs)
    loss.backward()
    got = {k: tuple(v) for k, v in P._QX_CHECK.items()}
    want = {("routed", "fc1"), ("routed", "fc2"), ("shared", "fc1"), ("shared", "fc2"), ("dense", "fc1"), ("dense", "fc2")}
    for k in sorted(want):
        n, ok = got.get(k, (0, 0))
        check(f"Q_K(x) in wgrad == forward's, {k[0]} {k[1]}/{recipe}", n > 0 and ok == n, f"{ok}/{n} GEMMs bit-identical")
    check(f"fused placements active/{recipe}", claimed and P._LATENT_POINT)
    P.apply_weight_row_corr()
    P._LATENT_POINT = False
P._QX_CHECK_ON = False


# ---------------- 3: weight-row slope against S_j = sum_t dY_tj Y_tj
def slope_report(tag, x0, ws0, sp, recipe):
    """ws0: list of expert weights (one entry = dense GEMM). dY = Y / rms(Y) + noise, so S is not ~0."""
    grouped = len(ws0) > 1 or sp is not None
    W = torch.stack(ws0).float()
    xq = M.qdq(x0, "alto", dim=-1).float()
    wq = (M.qdq_tile(torch.stack(ws0), "alto") if recipe == "alto" else M.qdq(torch.stack(ws0), "alto", dim=-1)).float()
    seg = torch.repeat_interleave(torch.arange(len(ws0), device=dev),
                                  torch.tensor(sp if grouped else [x0.shape[0]], device=dev))
    Y = torch.einsum("tk,tnk->tn", xq, wq[seg])
    dy = (Y / Y.pow(2).mean().sqrt() + torch.randn_like(Y)).bfloat16()
    Strue = torch.zeros(len(ws0), Y.shape[1], device=dev).index_add_(0, seg, dy.float() * Y)
    res = {}
    for on in (False, True):
        M._WGRAD_QX = on
        if grouped:
            _, _, pre, post = run_grouped(M, True, x0, ws0, dy, sp, recipe)
        else:
            _, _, pre, post = run_linear(M, True, x0, ws0[0], dy, recipe)
            pre, post = pre[None], post[None]
        sl = (W * post.float()).sum(-1)
        res[on] = sl
        e = ((sl - Strue).norm() / Strue.norm()).item()
        beta = ((sl * Strue).sum() / Strue.pow(2).sum()).item()
        print(f"      {tag}/{recipe}, switch {'on ' if on else 'off'}: ||slope-S||/||S|| = {e:.2e}, beta = {beta:.4f}",
              flush=True)
        res[(on, "e")], res[(on, "beta")] = e, beta
    # the remaining error with the switch on, computed directly (alto: H along tokens; plain: no H)
    reset(M)
    parts = {}
    xqb = M.qdq(x0, "alto", dim=-1)
    xs, dys = [], []
    for i, n in enumerate(sp if grouped else [x0.shape[0]]):
        m = -(-n // 32) * 32
        xs.append(torch.nn.functional.pad(xqb[seg == i], (0, 0, 0, m - n)))
        dys.append(torch.nn.functional.pad(dy[seg == i], (0, 0, 0, m - n)))
    for part in ("dY", "Q_K(x)", "both"):
        tot = []
        for xi, di in zip(xs, dys):
            if xi.shape[0] == 0:
                tot.append(torch.zeros(Y.shape[1], xq.shape[1], device=dev))
                continue
            if recipe == "alto":
                xi, di = M.rotate_tokens(xi), M.rotate_tokens(di)
            if part in ("dY", "both"):
                di = M.qdq(di, "alto", dim=0)
            if part in ("Q_K(x)", "both"):
                xi = M.qdq(xi, "alto", dim=0)
            tot.append(di.float().t() @ xi.float())
        sl = (wq * torch.stack(tot)).sum(-1)                     # corrected slope = Q(W)_j·dW_j
        parts[part] = sl
    pe = {k: ((v - Strue).norm() / Strue.norm()).item() for k, v in parts.items()}
    print(f"      {tag}/{recipe}, switch on, token-axis rounding: of H·dY alone {pe['dY']:.2e}, "
          f"of H·Q_K(x) alone {pe['Q_K(x)']:.2e}, both {pe['both']:.2e}", flush=True)
    res["match"] = ((res[True] - parts["both"]).norm() / Strue.norm()).item()
    return res


for recipe in ("plain", "alto"):
    x0, w0 = data(4096, 256, 192)
    r = slope_report("linear", x0, [w0], None, recipe)
    check(f"slope linear/{recipe}: switch on closer to S than off", r[(True, "e")] < r[(False, "e")],
          f"off {r[(False, 'e')]:.2e} beta {r[(False, 'beta')]:.4f}, on {r[(True, 'e')]:.2e} beta {r[(True, 'beta')]:.4f}")
    check(f"slope linear/{recipe}: switch on, error = token-axis rounding alone", r["match"] < 2e-2,
          f"||slope - slope(token rounding only)||/||S|| = {r['match']:.1e}")
    sp = [700, 1500, 0, 1896]
    xg, _ = data(sum(sp), 256, 128)
    wsg = [data(1, 256, 128)[1] for _ in sp]
    r = slope_report("grouped", xg, wsg, sp, recipe)
    check(f"slope grouped/{recipe}: switch on closer to S than off", r[(True, "e")] < r[(False, "e")],
          f"off {r[(False, 'e')]:.2e} beta {r[(False, 'beta')]:.4f}, on {r[(True, 'e')]:.2e} beta {r[(True, 'beta')]:.4f}")
    check(f"slope grouped/{recipe}: switch on, error = token-axis rounding alone", r["match"] < 2e-2,
          f"||slope - slope(token rounding only)||/||S|| = {r['match']:.1e}")

print(f"\n{len(FAIL)} failures" + (": " + ", ".join(FAIL) if FAIL else ""))
sys.exit(1 if FAIL else 0)
