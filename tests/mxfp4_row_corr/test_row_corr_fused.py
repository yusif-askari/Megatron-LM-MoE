#!/usr/bin/env python3
"""Unit test of the fused placements of the MXFP4 row correction (GPU).

Each fused path must give the same gradients as the plain placement (the GEMM corrects its own dx):
  1. SwiGLU -> fc2 (dense linear): the SwiGLU backward corrects dh; fc2 leaves dx alone.
  2. weighted SwiGLU (router probabilities p) -> grouped fc2: same, and dp unchanged.
  3. latent point: the correction of the gradient summed over a token's top-k copies equals the sum of
     the per-copy corrections done by the grouped fc1.
  4. guard: when the fc2 input is not the offered tensor (a copy), the activation does not correct and
     the fc2 does, so the result again equals the plain placement (no double correction).
Run: python3 test_row_corr_fused.py   (PASS / FAIL per check, exit 1 on any failure)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402

from megatron.core import mxfp4_emulation as M  # noqa: E402
from megatron.core.fusions import fused_bias_swiglu as S  # noqa: E402

M._FORCE_RNE = True
M._ROW_CORR = True
M._ACT_RULE = "alto"
dev = "cuda"
FAIL = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}", flush=True)
    if not ok:
        FAIL.append(name)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def reset():
    M._H.clear()
    M._H_GEN.manual_seed(20261006)
    M._OFFERS.clear()
    M._WREG.clear()


def fc2_dense(h, w, recipe, mode):
    """mode: 'fused' (handshake as in _te_linear_forward), 'plain' (no offer, fc2 corrects), 'copy'."""
    if mode == "copy":
        h = h.clone()
    claimed = M._claim_offer(h) if mode != "plain" else False
    return M.linear(h, w, "alto", recipe, None, not claimed), claimed


torch.manual_seed(0)
for recipe in ("plain", "alto"):
    # ---- 1 / 4: SwiGLU -> dense fc2
    T, F, N = 320, 448, 256
    z0 = (torch.randn(T, 2 * F, device=dev) * 2).bfloat16()
    w0 = (torch.randn(N, F, device=dev) / F ** 0.5).bfloat16()
    dy = torch.randn(T, N, device=dev).bfloat16()
    res = {}
    for mode in ("plain", "fused", "copy"):
        reset()
        z = z0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        if mode == "plain":
            M._ROW_CORR = False                     # no offer from the activation
            h = S.bias_swiglu_impl(z, None)
            M._ROW_CORR = True
        else:
            h = S.bias_swiglu_impl(z, None)
        y, claimed = fc2_dense(h, w, recipe, mode)
        y.backward(dy)
        res[mode] = (z.grad.clone(), claimed)
    e = rel(res["fused"][0], res["plain"][0])
    check(f"swiglu->fc2/{recipe}: fused == plain placement", res["fused"][1] and e < 2e-2, f"rel err {e:.1e}")
    e = rel(res["copy"][0], res["plain"][0])
    check(f"swiglu->fc2/{recipe}: guard (copy) == plain, no double correction",
          not res["copy"][1] and e < 1e-6, f"rel err {e:.1e}")

    # ---- 2: weighted SwiGLU -> grouped fc2
    splits, F, N = [64, 37, 0, 155], 448, 384
    T = sum(splits)
    z0 = (torch.randn(T, 2 * F, device=dev) * 2).bfloat16()
    p0 = torch.rand(T, 1, device=dev)
    ws0 = [(torch.randn(N, F, device=dev) / F ** 0.5).bfloat16() for _ in splits]
    dy = torch.randn(T, N, device=dev).bfloat16()
    res = {}
    for mode in ("plain", "fused"):
        reset()
        z = z0.clone().requires_grad_(True)
        p = p0.clone().requires_grad_(True)
        ws = [x.clone().requires_grad_(True) for x in ws0]
        M._ROW_CORR = mode == "fused"
        h = S.weighted_bias_swiglu_impl(z, None, p)
        M._ROW_CORR = True
        claimed = M._claim_offer(h) if mode == "fused" else False
        y = M.grouped_linear(h, splits, ws, "alto", recipe, None, not claimed)
        y.backward(dy)
        res[mode] = (z.grad.clone(), p.grad.clone(), claimed)
    e = rel(res["fused"][0], res["plain"][0])
    check(f"wswiglu->grouped fc2/{recipe}: dz fused == plain", res["fused"][2] and e < 2e-2, f"rel err {e:.1e}")
    e = rel(res["fused"][1], res["plain"][1])
    check(f"wswiglu->grouped fc2/{recipe}: dp fused == plain", e < 2e-2, f"rel err {e:.1e}")

    # ---- 3: latent point vs per-copy correction in the grouped fc1
    E, topk, Tt, K, N = 8, 4, 200, 384, 256
    lat0 = (torch.randn(Tt, K, device=dev) * torch.exp(torch.randn(Tt, 1, device=dev))).bfloat16()
    route = torch.stack([torch.randperm(E, device=dev)[:topk] for _ in range(Tt)])     # [Tt, topk]
    flat = route.flatten()
    order = torch.argsort(flat, stable=True)
    tok = (torch.arange(Tt, device=dev).repeat_interleave(topk))[order]               # copy -> token
    splits = torch.bincount(flat, minlength=E).tolist()
    ws0 = [(torch.randn(N, K, device=dev) / K ** 0.5).bfloat16() for _ in range(E)]
    dy = torch.randn(len(tok), N, device=dev).bfloat16()
    res = {}
    for mode in ("plain", "point"):
        reset()
        lat = lat0.clone().requires_grad_(True)
        ws = [x.clone().requires_grad_(True) for x in ws0]
        x = M.latent_corr_point(lat) if mode == "point" else lat
        y = M.grouped_linear(x[tok], splits, ws, "alto", recipe, None, mode == "plain")
        y.backward(dy)
        res[mode] = lat.grad.clone()
    e = rel(res["point"], res["plain"])
    check(f"latent point/{recipe}: per-token == sum of per-copy corrections", e < 2e-2, f"rel err {e:.1e}")
    M._LATENT_POINT = False

# ---- 5: Triton kernels against the eager (uncompiled) formulas, on the same inputs
tk = M._triton()
check("triton kernels available", tk is not None)
if tk is not None:
    for F in (384, 448, 1920):
        T = 1000
        y = (torch.randn(T, 2 * F, device=dev) * 2).bfloat16()
        g = torch.randn(T, F, device=dev).bfloat16()
        w = torch.rand(T, 1, device=dev)
        for rule in ("alto", "floor"):
            dz_e, dp_e = M._wswiglu_back_corr(g, y, w, rule)
            dz_t, dp_t = tk.swiglu_back_corr(g, y, w, rule)
            e1, e2 = rel(dz_t, dz_e), rel(dp_t, dp_e)
            check(f"triton weighted SwiGLU bwd F={F} {rule}", e1 < 1e-2 and e2 < 1e-2, f"dz {e1:.1e} dp {e2:.1e}")
            e = rel(tk.swiglu_back_corr(g, y, None, rule)[0], M._swiglu_back_corr(g, y, rule))
            check(f"triton SwiGLU bwd F={F} {rule}", e < 1e-2, f"rel err {e:.1e}")
            x = (torch.randn(T, F, device=dev) * torch.exp(torch.randn(T, 1, device=dev))).bfloat16()
            x[3] = 0                                         # zero row stays unchanged
            e = rel(tk.row_corr(x, g, rule), M._row_corr_q(x, g, rule))
            check(f"triton row_corr K={F} {rule}", e < 1e-3, f"rel err {e:.1e}")

# ---- 6: in-place weight kernel on Megatron-like buffers (experts back to back, reversed order)
if tk is not None:
    for rev in (True, False):
        # one step per case: the cached Q(W) is keyed by id(first weight), which the second case's
        # new tensors may reuse once the first case's are freed
        M.new_step()
        E_, N_, K_ = 6, 96, 448
        W0 = (torch.randn(E_, N_, K_, device=dev) / K_ ** 0.5).bfloat16()
        G0 = torch.randn(E_, N_, K_, device=dev)
        order = list(range(E_))[::-1] if rev else list(range(E_))
        pbuf = W0[order].contiguous().view(-1)
        gbuf = G0[order].contiguous().view(-1)
        ws = []
        for e in range(E_):
            k = order.index(e)
            w = torch.nn.Parameter(pbuf[k * N_ * K_:(k + 1) * N_ * K_].view(N_, K_))
            w.main_grad = gbuf[k * N_ * K_:(k + 1) * N_ * K_].view(N_, K_)
            ws.append(w)
        M._WREG[id(ws[0])] = (tuple(ws), "alto", "alto", True)
        M.apply_weight_row_corr()
        ref = M._row_corr(W0, M.qdq_tile(W0, "alto"), G0)
        got = torch.stack([w.main_grad for w in ws])
        e = rel(got, ref)
        check(f"in-place weight kernel, experts {'reversed' if rev else 'forward'} in the buffer", e < 1e-5,
              f"rel err {e:.1e}")
        M.end_step()

print(f"\n{len(FAIL)} failures" + (": " + ", ".join(FAIL) if FAIL else ""))
sys.exit(1 if FAIL else 0)
