#!/usr/bin/env python3
"""Unit test of the row correction in megatron/core/mxfp4_emulation.py (GPU).

Checks, for _MXFP4Linear and _MXFP4GroupedLinear (ragged expert segments), recipes plain and alto, with
stochastic rounding forced to round-to-nearest so that both runs see the same rounding:
  1. forward unchanged by the correction, and the correction-off path bit-identical to the unmodified file
     (the parent commit's mxfp4_emulation.py, or the file in MXFP4_EMULATION_OFF_REF);
  2. dx_corr = dx + x (n·dx)/||x||² per token row (n = Q_K(x) - x);
  3. x_t·dx_corr_t = Q(x_t)·dx_t (the row slope of the scale-equivariant quantizer);
  4. directions orthogonal to x_t unchanged;
  5. the wgrad GEMM is the off path's (bf16 x), and apply_weight_row_corr (once per step) turns it into
     dW + W (m·dW)/||W||² per weight row, with W_j·dW_corr_j = Q(W_j)·dW_j;
  6. corr_x=False (dense linear) leaves dx as in the off path.
Run: python3 test_row_corr.py   (prints PASS / FAIL per check, exits 1 on any failure)
"""
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
NEW = os.path.join(ROOT, "megatron", "core", "mxfp4_emulation.py")
# the file without the row correction: MXFP4_EMULATION_OFF_REF, else the version in this branch's parent commit
OLD = os.environ.get("MXFP4_EMULATION_OFF_REF")
if OLD is None:
    import subprocess
    import tempfile

    src = subprocess.run(["git", "-C", ROOT, "show", "HEAD~1:megatron/core/mxfp4_emulation.py"],
                         check=True, capture_output=True, text=True).stdout
    OLD = os.path.join(tempfile.mkdtemp(), "mxfp4_emulation_off.py")
    open(OLD, "w").write(src)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M, O = load(NEW, "mx_new"), load(OLD, "mx_old")
for mod in (M, O):
    mod._FORCE_RNE = True          # deterministic: both runs round identically
dev = "cuda"
FAIL = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)
    if not ok:
        FAIL.append(name)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def rowcorr_ref(v, qv, g):
    v, qv, g = v.float(), qv.float(), g.float()
    c = ((qv - v) * g).sum(-1, keepdim=True) / (v * v).sum(-1, keepdim=True).clamp_min(1e-30)
    return g + c * v


def reset_h(mod):
    """Same token Hadamard in every run: drop the cached one and reseed its generator."""
    mod._H.clear()
    mod._H_GEN.manual_seed(20261006)


def run_linear(mod, corr, x0, w0, dy, recipe, corr_x=True, step=True):
    mod._ROW_CORR = corr
    reset_h(mod)
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    y = mod.linear(x, w, "alto", recipe, None, corr_x) if mod is M else mod.linear(x, w, "alto", recipe)
    y.backward(dy)
    dw_pre = w.grad.clone()
    if mod is M and step:
        mod.apply_weight_row_corr()
    return y.detach(), x.grad, w.grad, dw_pre


def run_grouped(mod, corr, x0, ws0, dy, splits, recipe):
    mod._ROW_CORR = corr
    reset_h(mod)
    x = x0.clone().requires_grad_(True)
    ws = [w.clone().requires_grad_(True) for w in ws0]
    y = mod.grouped_linear(x, splits, ws, "alto", recipe)
    y.backward(dy)
    dw_pre = torch.stack([w.grad for w in ws])
    if mod is M:
        mod.apply_weight_row_corr()
    return y.detach(), x.grad, torch.stack([w.grad for w in ws]), dw_pre


torch.manual_seed(0)
for recipe in ("plain", "alto"):
    # ---------------- dense linear: T not a multiple of 32
    T, K, N = 300, 256, 192
    x0 = (torch.randn(T, K, device=dev) * torch.exp(torch.randn(T, 1, device=dev))).bfloat16()
    w0 = (torch.randn(N, K, device=dev) / K ** 0.5).bfloat16()
    dy = torch.randn(T, N, device=dev).bfloat16()
    yo, dxo, dwo, _ = run_linear(O, False, x0, w0, dy, recipe)
    y0, dx0, dw0, _ = run_linear(M, False, x0, w0, dy, recipe)
    y1, dx1, dw1, pre1 = run_linear(M, True, x0, w0, dy, recipe)
    _, dx2, _, _ = run_linear(M, True, x0, w0, dy, recipe, corr_x=False)
    check(f"linear/{recipe}: corr_x=False leaves dx as off", torch.equal(dx2, dx0))
    check(f"linear/{recipe}: off path == unmodified file", torch.equal(yo, y0) and torch.equal(dxo, dx0) and torch.equal(dwo, dw0))
    check(f"linear/{recipe}: forward unchanged", torch.equal(y0, y1))
    xq = M.qdq(x0, "alto", dim=-1)
    e = rel(dx1, rowcorr_ref(x0, xq, dx0))
    check(f"linear/{recipe}: dx = dx + x (n·dx)/|x|²", e < 1e-2, f"rel err {e:.1e}")
    lhs = (x0.float() * dx1.float()).sum(-1)
    rhs = (xq.float() * dx0.float()).sum(-1)
    e = rel(lhs, rhs)
    check(f"linear/{recipe}: x·dx_corr = Q(x)·dx", e < 2e-2, f"rel err {e:.1e}")
    v = torch.randn_like(x0.float())
    v = v - x0.float() * (v * x0.float()).sum(-1, keepdim=True) / x0.float().pow(2).sum(-1, keepdim=True)
    e = rel((v * dx1.float()).sum(-1), (v * dx0.float()).sum(-1))
    check(f"linear/{recipe}: orthogonal directions unchanged", e < 1e-2, f"rel err {e:.1e}")
    wf = M._weight_fwd(id(w0), lambda: w0, "alto", recipe)
    pre = dw0
    check(f"linear/{recipe}: wgrad GEMM unchanged (bf16 x)", torch.equal(pre1, dw0))
    e = rel(dw1, rowcorr_ref(w0, wf, pre))
    check(f"linear/{recipe}: per-step dW = dW + W (m·dW)/|W|²", e < 1e-2, f"rel err {e:.1e}")
    e = rel((w0.float() * dw1.float()).sum(-1), (wf.float() * pre.float()).sum(-1))
    check(f"linear/{recipe}: W·dW_corr = Q(W)·dW", e < 2e-2, f"rel err {e:.1e}")

    # ---------------- grouped: ragged segments, one empty expert
    splits, K, N = [37, 64, 0, 101], 96, 64
    T = sum(splits)
    x0 = (torch.randn(T, K, device=dev) * torch.exp(torch.randn(T, 1, device=dev))).bfloat16()
    ws0 = [(torch.randn(N, K, device=dev) / K ** 0.5).bfloat16() for _ in splits]
    dy = torch.randn(T, N, device=dev).bfloat16()
    yo, dxo, dwo, _ = run_grouped(O, False, x0, ws0, dy, splits, recipe)
    y0, dx0, dw0, _ = run_grouped(M, False, x0, ws0, dy, splits, recipe)
    y1, dx1, dw1, pre1 = run_grouped(M, True, x0, ws0, dy, splits, recipe)
    check(f"grouped/{recipe}: off path == unmodified file", torch.equal(yo, y0) and torch.equal(dxo, dx0) and torch.equal(dwo, dw0))
    check(f"grouped/{recipe}: forward unchanged", torch.equal(y0, y1))
    xq = M.qdq(x0, "alto", dim=-1)
    e = rel(dx1, rowcorr_ref(x0, xq, dx0))
    check(f"grouped/{recipe}: dx = dx + x (n·dx)/|x|²", e < 1e-2, f"rel err {e:.1e}")
    W = torch.stack(ws0)
    wf = M.qdq_tile(W, "alto") if recipe == "alto" else M.qdq(W, "alto", dim=-1)
    pre = dw0
    check(f"grouped/{recipe}: wgrad GEMM unchanged (bf16 x)", torch.equal(pre1, dw0))
    e = rel(dw1, rowcorr_ref(W, wf, pre))
    check(f"grouped/{recipe}: per-step dW = dW + W (m·dW)/|W|²", e < 1e-2, f"rel err {e:.1e}")
    e = rel((W.float() * dw1.float()).sum(-1), (wf.float() * pre.float()).sum(-1))
    check(f"grouped/{recipe}: W·dW_corr = Q(W)·dW", e < 2e-2, f"rel err {e:.1e}")
    check(f"grouped/{recipe}: empty expert has zero grad", dw1[2].abs().max().item() == 0)

print(f"\n{len(FAIL)} failures" + (": " + ", ".join(FAIL) if FAIL else ""))
sys.exit(1 if FAIL else 0)
