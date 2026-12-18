#!/usr/bin/env python3
"""GPU cost of the MXFP4 row correction at the 1.5B shapes, in its final placement (one GPU, one
micro-batch, EP = 4), against the time that FP4 GEMMs would save over bf16 GEMMs.

1.5B rung: hidden 768, MBS 2 x 8192 = 16384 tokens per rank, 256 experts top-8 on latent 384 with EP 4
-> 64 local experts and 131072 routed token-rows per rank, expert FFN 448, shared expert 448, dense
layer-1 MLP 1920; 9 MoE layers + 1 dense layer; 8 micro-batches per step and GPU (GBS 128 / (8 x 2)).

Placement of the correction (mxfp4_emulation docstring, Triton kernels):
  routed fc1 dx   once per token at the latent output: one pass over [16384, 384]
  routed fc2 dx   fused into the weighted SwiGLU backward (replaces megatron's kernel)
  shared fc2 dx   fused into the SwiGLU backward (same)
  dense fc2 dx    fused into the SwiGLU backward (same)
  shared, dense fc1 dx   none (frozen uniform-γ RMSNorm in front: exact no-op)
  weights         once per step, in place on the reduced gradient: per-step time / 8 per micro-batch
Every time is given twice: "launch" = CUDA events around eager calls (includes the CPU launch time
when the kernel is shorter than its launch), "GPU" = per call inside a replayed CUDA graph (GPU time
only; in training the CPU runs ahead of the GPU, so this is what a kernel adds to the step unless the
step is CPU-bound).
"""
import statistics
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch  # noqa: E402

from megatron.core import mxfp4_emulation as M  # noqa: E402
from megatron.core.fusions import fused_bias_swiglu as S  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
WARM, ITERS, N_MB, TOK, E = 10, 30, 8, 16384, 64
ROUTED = E * 2048
GRAPH_CALLS = 10


def _events(fn, n):
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def timeit(fn):
    """(launch, GPU) median ms per call."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(WARM):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    launch = _events(fn, ITERS)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(GRAPH_CALLS):
            fn()
    gpu = _events(g.replay, ITERS) / GRAPH_CALLS
    return launch, gpu


def act(T, K, spread=True):
    x = torch.randn(T, K, device=dev)
    if spread:
        x = x * torch.exp(0.5 * torch.randn(T, 1, device=dev))
    return x.bfloat16()


def fmt(t):
    return f"{t[1]:.3f} ms GPU ({t[0]:.3f} launch)"


M.new_step()

# ---- bf16 GEMMs per micro-batch (forward + dgrad + wgrad), the quantity FP4 would speed up
GEMMS = [("routed_fc1", "g", ROUTED, 384, 896, 9), ("routed_fc2", "g", ROUTED, 448, 384, 9),
         ("shared_fc1", "l", TOK, 768, 896, 9), ("shared_fc2", "l", TOK, 448, 768, 9),
         ("dense_fc1", "l", TOK, 768, 3840, 1), ("dense_fc2", "l", TOK, 1920, 768, 1)]
bf16 = [0.0, 0.0]
weights = {}
for name, kind, T, K, N, count in GEMMS:
    x, dy = act(T, K), (torch.randn(T, N, device=dev) * 1e-3).bfloat16()
    if kind == "g":
        W = (torch.randn(E, N, K, device=dev) / K ** 0.5).bfloat16()
        offs = M._offsets([T // E] * E, dev)

        def f():
            torch._grouped_mm(x, W.transpose(1, 2), offs=offs)
            torch._grouped_mm(dy, W, offs=offs)
            torch._grouped_mm(dy.t(), x, offs=offs)
        # as in Megatron's DDP buffers: parameters and fp32 main_grads back to back, reversed order
        pbuf = W.flip(0).contiguous().view(-1)
        gbuf = torch.randn(E * N * K, device=dev)
        ws = [torch.nn.Parameter(pbuf[(E - 1 - e) * N * K:(E - e) * N * K].view(N, K)) for e in range(E)]
        for e, w in enumerate(ws):
            w.main_grad = gbuf[(E - 1 - e) * N * K:(E - e) * N * K].view(N, K)
        weights[name] = ws
    else:
        W = (torch.randn(N, K, device=dev) / K ** 0.5).bfloat16()

        def f():
            x @ W.t()
            dy @ W
            dy.t() @ x
        w = torch.nn.Parameter(W.clone())
        w.main_grad = torch.randn(N, K, device=dev)
        weights[name] = [w]
    t = timeit(f)
    bf16 = [b + count * v for b, v in zip(bf16, t)]
    print(f"bf16 GEMMs {name:11s} {fmt(t)} x {count}", flush=True)
    del x, dy

# ---- dx corrections
lat, g_lat = act(TOK, 384), act(TOK, 384, False)
t_lat = timeit(lambda: M.row_corr_act(lat, g_lat, "alto"))
print(f"latent point [16384, 384]: {fmt(t_lat)}, {3 * TOK * 384 * 2 / (t_lat[1] * 1e6):.0f} GB/s", flush=True)
xr, gr = act(ROUTED, 384), act(ROUTED, 384, False)
t_copy = timeit(lambda: M.row_corr_act(xr, gr, "alto"))
print(f"(replaced) per-copy routed fc1 kernel [131072, 384]: {fmt(t_copy)}", flush=True)
del xr, gr

fused = {}
for name, T, F, count, weighted in (("routed_fc2", ROUTED, 448, 9, True), ("shared_fc2", TOK, 448, 9, False),
                                    ("dense_fc2", TOK, 1920, 1, False)):
    z = (torch.randn(T, 2 * F, device=dev) * 2).bfloat16()
    g = (torch.randn(T, F, device=dev) * 1e-3).bfloat16()
    if weighted:
        p = torch.rand(T, 1, device=dev)
        t0 = timeit(lambda: S.weighted_swiglu_back(g, z, p))
        t1 = timeit(lambda: M.wswiglu_back_corr(g, z, p, "alto"))
    else:
        t0 = timeit(lambda: S.swiglu_back(g, z))
        t1 = timeit(lambda: M.swiglu_back_corr(g, z, "alto"))
    fused[name] = (t0, t1, count)
    print(f"{name:11s} SwiGLU backward: megatron's {fmt(t0)}; with correction {fmt(t1)}", flush=True)
    del z, g

# ---- weights, once per step
t_w = [0.0, 0.0]
for name, kind, T, K, N, count in GEMMS:
    ws = weights[name]
    M._weight_fwd(id(ws[0]), lambda: torch.stack([w.detach() for w in ws]) if kind == "g" else ws[0].detach(),
                  "alto", "alto")                                   # Q(W), cached by the forward

    def f():
        M._WREG[id(ws[0])] = (tuple(ws), "alto", "alto", kind == "g")
        M.apply_weight_row_corr()
    t = timeit(f)
    t_w = [a + count * b for a, b in zip(t_w, t)]
    print(f"weight correction {name:11s} {fmt(t)} per step x {count}", flush=True)

for i, lab in ((1, "GPU time"), (0, "launch-inclusive time")):
    per_mb = {
        "routed fc1 (latent point)": 9 * t_lat[i],
        "routed fc2 (in weighted SwiGLU bwd)": 9 * (fused["routed_fc2"][1][i] - fused["routed_fc2"][0][i]),
        "shared fc2 (in SwiGLU bwd)": 9 * (fused["shared_fc2"][1][i] - fused["shared_fc2"][0][i]),
        "dense fc2 (in SwiGLU bwd)": fused["dense_fc2"][1][i] - fused["dense_fc2"][0][i],
        "weights (per step / 8)": t_w[i] / N_MB,
    }
    total = sum(per_mb.values())
    print(f"\nper micro-batch, whole model, {lab} (negative = the fused kernel is faster than megatron's):")
    for k, v in per_mb.items():
        print(f"  {k:38s} {v:+.3f} ms")
    print(f"  {'total change from the correction':38s} {total:+.3f} ms")
    print(f"  bf16 MLP GEMMs {bf16[i]:.2f} ms")
    for f_, lab2 in ((2, "FP4 GEMMs at 1/2 of bf16 time"), (4, "FP4 GEMMs at 1/4 of bf16 time")):
        save = bf16[i] * (1 - 1 / f_)
        print(f"  {lab2}: FP4 saves {save:.2f} ms; the correction changes the step by {100 * total / save:+.1f}% "
              "of that saving")
