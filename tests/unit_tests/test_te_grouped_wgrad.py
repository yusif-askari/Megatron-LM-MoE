"""Test of megatron/core/te_grouped_wgrad.py (TE_GROUPED_WGRAD_TRITON=1) on one GPU.

1. Kernel accuracy: main_grad[e] += dy_eᵀ x_e by grouped_wgrad_accumulate_ against an fp64 reference
   (main_grad0 + dy_eᵀ x_e from the same bf16 operands), for the 1.5B and 3B expert shapes with ragged
   per-expert row counts (empty experts included). The same is computed as an fp32 GEMM per expert of the same bf16
   values (fp32 sums, as hipBLASLt's bf16 GEMM with fp32 output) for scale. Pass: max |error| / max |reference| of the kernel is at most
   2x that of the fp32 GEMM + 1e-6 and below 1e-5, and the kernel's result is identical on a second run (deterministic).
2. TE GroupedLinear end to end (fuse_wgrad_accumulation, main_grad as Megatron sets it): forward + backward with the
   patch installed and without it; the main_grads of both against the fp64 reference, the input gradients equal,
   and the patch's counter shows that the weight gradient ran on the Triton kernel.
3. Timing of the weight gradient, TE's GroupedLinear backward with and without the patch (median of 20; the
   backward as the median of forward + backward minus the median of the forward).
Writes a JSON summary to argv[1] if given; the last line is ALL PASS or SOME FAILED."""
import json
import os
import sys

import torch

os.environ.setdefault("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
os.environ.setdefault("NVTE_USE_CK_GROUPED_GEMM", "1")

from megatron.core import te_grouped_wgrad as TW  # noqa: E402

dev = torch.device("cuda")
RESULTS, FAILED = [], []


def report(name, ok, **vals):
    RESULTS.append(dict(name=name, ok=bool(ok), **vals))
    if not ok:
        FAILED.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: " + ", ".join(
        f"{k} {v:.3e}" if isinstance(v, float) else f"{k} {v}" for k, v in vals.items()), flush=True)


def splits(E, mean, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(E, generator=g) ** 2
    w[torch.randperm(E, generator=g)[: max(1, E // 16)]] = 0.0          # some empty experts
    m = (w / w.sum() * mean * E).round().long()
    m[0] += 7                                                            # a count that is not a multiple of any tile
    return m.tolist()


SHAPES = {   # name: (E, N, K, mean rows per expert); N = out_features, K = in_features of the weight [N, K]
    "1p5b fc1 768->2x448": (64, 896, 768, 2048),
    "1p5b fc2 448->768": (64, 768, 448, 2048),
    "3b fc1 1024->2x576": (64, 1152, 1024, 2048),
    "3b fc2 576->1024": (64, 1024, 576, 2048),
    "1 gpu 256 experts fc1": (256, 896, 768, 512),
}

# ---- 1. kernel accuracy ----------------------------------------------------------------------------------------
for name, (E, N, K, mean) in SHAPES.items():
    ms = splits(E, mean, seed=E + N + K)
    T = sum(ms)
    torch.manual_seed(0)
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(T, N, device=dev, dtype=torch.bfloat16) * 0.01
    mg0 = torch.randn(E, N, K, device=dev, dtype=torch.float32) * 0.1
    mg = [mg0[e].clone() for e in range(E)]
    TW.grouped_wgrad_accumulate_(x, dy, ms, mg)
    mg_b = [mg0[e].clone() for e in range(E)]
    TW.grouped_wgrad_accumulate_(x, dy, ms, mg_b)
    det = all(torch.equal(a, b) for a, b in zip(mg, mg_b))
    xs, dys = torch.split(x, ms), torch.split(dy, ms)
    err_k = err_h = scale = 0.0
    for e in range(E):
        ref = mg0[e].double() + dys[e].double().t() @ xs[e].double()
        hip = mg0[e].clone()            # fp32 GEMM of the same bf16 values (exact products, fp32 sums)
        if ms[e]:
            hip += dys[e].t().float() @ xs[e].float()
        err_k = max(err_k, (mg[e].double() - ref).abs().max().item())
        err_h = max(err_h, (hip.double() - ref).abs().max().item())
        scale = max(scale, ref.abs().max().item())
    rk, rh = err_k / scale, err_h / scale
    report(f"1 kernel vs fp64, {name}, {T} rows", rk <= 2 * rh + 1e-6 and rk < 1e-5 and det,
           kernel_rel=rk, fp32_gemm_rel=rh, deterministic=det, config=str(TW._CFG.get((N, K, K, 1))))
    del x, dy, mg0, mg, mg_b

# ---- 2. TE GroupedLinear end to end ----------------------------------------------------------------------------
import transformer_engine.pytorch as te  # noqa: E402


def te_run(E, N, K, ms, patched, seed=1):
    torch.manual_seed(seed)
    lin = te.GroupedLinear(E, K, N, bias=False, params_dtype=torch.bfloat16, device="cuda",
                           fuse_wgrad_accumulation=True)
    for p in lin.parameters():
        p.main_grad = torch.zeros(p.shape, dtype=torch.float32, device=dev)
        p.grad_added_to_main_grad = False
    T = sum(ms)
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    gy = torch.randn(T, N, device=dev, dtype=torch.bfloat16) * 0.01
    (TW.install if patched else TW.uninstall)()
    c0 = TW.CALLS[0]
    y = lin(x, ms)
    y.backward(gy)
    torch.cuda.synchronize()
    ws = [getattr(lin, f"weight{e}") for e in range(E)]
    return x, gy, ws, TW.CALLS[0] - c0, lin


for name in ("1p5b fc1 768->2x448", "3b fc2 576->1024"):
    E, N, K, mean = SHAPES[name]
    ms = splits(E, mean, seed=5)
    xa, gy, wa, ca, _ = te_run(E, N, K, ms, patched=True)
    xb, _, wb, cb, _ = te_run(E, N, K, ms, patched=False)
    xs, gys = torch.split(xa.detach(), ms), torch.split(gy, ms)
    err_a = err_b = scale = 0.0
    for e in range(E):
        ref = gys[e].double().t() @ xs[e].double()
        err_a = max(err_a, (wa[e].main_grad.double() - ref).abs().max().item())
        err_b = max(err_b, (wb[e].main_grad.double() - ref).abs().max().item())
        scale = max(scale, ref.abs().max().item())
    dx_eq = torch.equal(xa.grad, xb.grad)
    ra, rb = err_a / scale, err_b / scale
    report(f"2 TE GroupedLinear, {name}", ca == 1 and cb == 0 and dx_eq and ra <= 2 * rb + 1e-6 and ra < 1e-5,
           triton_calls_patched=ca, triton_calls_unpatched=cb, patched_rel=ra, te_rel=rb, input_grad_equal=dx_eq)

# ---- 3. timing ---------------------------------------------------------------------------------------------------
def bench(fn, n=20):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[n // 2]


for name in ("1p5b fc1 768->2x448", "1p5b fc2 448->768", "3b fc1 1024->2x576"):
    E, N, K, mean = SHAPES[name]
    ms = splits(E, mean, seed=5)
    T = sum(ms)
    x = torch.randn(T, K, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(T, N, device=dev, dtype=torch.bfloat16)
    mg = [torch.zeros(N, K, device=dev) for _ in range(E)]
    t_k = bench(lambda: TW.grouped_wgrad_accumulate_(x, dy, ms, mg))
    out = {}
    for patched in (True, False):
        _, gy, _, _, lin = te_run(E, N, K, ms, patched)
        xx = torch.randn(T, K, device=dev, dtype=torch.bfloat16, requires_grad=True)

        def fwd():
            return lin(xx, ms)

        def fwd_bwd():       # TE frees its saved tensors in backward: one forward per backward
            torch.autograd.grad(lin(xx, ms), xx, gy)
        out[patched] = bench(fwd_bwd) - bench(fwd)
    report(f"3 time, {name}", True, kernel_ms=t_k, te_backward_patched_ms=out[True],
           te_backward_unpatched_ms=out[False])

print("ALL PASS" if not FAILED else "SOME FAILED: " + "; ".join(FAILED))
if len(sys.argv) > 1:
    json.dump(dict(results=RESULTS, failed=FAILED), open(sys.argv[1], "w"), indent=1)
