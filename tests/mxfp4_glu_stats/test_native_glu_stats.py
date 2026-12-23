"""--log-glu-stats on the fused MXFP4 MLPs of the alto backend (megatron/core/mxfp4_alto.py, _record_glu_stats;
megatron/core/transformer/glu_stats.py is the unchanged module of the Megatron-LM-MoE fork). One gfx950 GPU.

For the routed MLP (16 experts with uneven token counts, some of them not multiples of 128 and one empty, with and
without the token-order map), the shared-expert shape and the dense shape, with SwiGLU and with the split pglu:
 1. the tensors handed to glu_stats.record_glu have one row per token (no padding rows), in expert order: z2 and
    z1 are compared per expert with fc1 evaluated in fp32 without quantization (correlation; the MXFP4 rounding of x
    and W leaves a correlation of about 0.985), and f(z2), h with the gate applied to those z;
 2. the logged RMS of z1, z2 and h equal the RMS of the handed tensors computed here in fp64;
 3. the learned-gate tags carry the fork's names (pL, pR, b) and the means of the module's parameters;
 4. the MLP output and every gradient are bit-identical with and without recording, and nothing is recorded on a
    step that is not a logging step.
Run: ALTO_DIR=... python tests/mxfp4_glu_stats/test_native_glu_stats.py
"""
import sys
import types

import torch
import torch.nn.functional as F

from megatron.core import exp_gates
from megatron.core import mxfp4_alto as MX
from megatron.core import mxfp4_emulation as emu
from megatron.core.transformer import glu_stats as GS

dev = torch.device("cuda", 0)
OK = [True]
KEEP = []
M16 = [0, 5, 37, 128, 300, 1000, 2048, 129, 64, 31, 4000, 700, 1, 255, 513, 3000]


def check(name, ok, detail):
    OK[0] &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def gate_module(E):
    m = exp_gates.ExpPGLUSplit(num_local_experts=E).to(dev)
    with torch.no_grad():
        m.raw_p_l.copy_(torch.log(torch.expm1(torch.linspace(0.4, 2.0, E, device=dev))))
        m.raw_p_r.copy_(torch.log(torch.expm1(torch.linspace(0.1, 1.8, E, device=dev))))
        m.b.copy_(torch.linspace(1.0, 3.0, E, device=dev))
    return m


def operands(m, d, f, gen, weighted, k):
    T, E = sum(m), len(m)
    x = torch.randn(T, k, device=dev, generator=gen).bfloat16()
    p = torch.rand(T, 1, device=dev, generator=gen) * 0.3 if weighted else None
    w1 = [(torch.randn(2 * f, k, device=dev, generator=gen) * k ** -0.5 * 2).bfloat16() for _ in range(E)]
    w2 = [(torch.randn(d, f, device=dev, generator=gen) * f ** -0.5).bfloat16() for _ in range(E)]
    dout = (torch.randn(T, d, device=dev, generator=gen) * 1e-3).bfloat16()
    return x, p, w1, w2, dout


def owner_of(w1s, w2s, grouped):
    fc1, fc2 = types.SimpleNamespace(), types.SimpleNamespace()
    if grouped:
        for i, (a, b) in enumerate(zip(w1s, w2s)):
            setattr(fc1, f"weight{i}", a)
            setattr(fc2, f"weight{i}", b)
    else:
        fc1.weight, fc2.weight = w1s[0], w2s[0]
    return types.SimpleNamespace(linear_fc1=fc1, linear_fc2=fc2, ep_group=None)


def run(site, x, m, p, w1, w2, gm, dout, active, layer, row_map=True):
    """One fused MLP call (forward + backward). Returns the results and what record_glu was handed."""
    emu.set_backend("alto", "alto", "alto")
    emu._FORCE_RNE = True
    emu._H_GEN.manual_seed(20261006)     # the step's Hadamard matrix is drawn per step: the same one in every run
    MX.ROW_MAP = row_map
    xs = x.detach().clone().requires_grad_()
    ps = p.detach().clone().requires_grad_() if p is not None else None
    w1s = [w.detach().clone().requires_grad_() for w in w1]
    w2s = [w.detach().clone().requires_grad_() for w in w2]
    KEEP.extend(w1s + w2s)
    got = []
    real = GS.record_glu

    def spy(site_, z1, z2, gate, h, gate_fn, tokens_per_expert=None, fc1_out=None, module=None):
        got.append((site_, z1.clone(), z2.clone(), gate.clone(), h.clone(), tokens_per_expert))
        return real(site_, z1, z2, gate, h, gate_fn, tokens_per_expert, fc1_out=fc1_out, module=module)

    GS.record_glu = spy
    try:
        GS.begin_step(active, 10, len(m) if site == "routed" else 1)
        GS.set_layer(layer)
        emu.new_step()
        if site == "routed":
            o = MX.fused_swiglu_mlp(xs, m, ps, w1s, w2s, gate=gm, owner=owner_of(w1s, w2s, True))
        else:
            MX._GS_SITE[0] = (site, gm, owner_of(w1s, w2s, False))
            o = MX.fused_swiglu_dense(xs, w1s[0], w2s[0], gate=gm)
        o.backward(dout)
        emu.end_step()
        scalars = GS.reduce_and_log(1) if active else {}
    finally:
        GS.record_glu = real
    res = {"out": o.detach(), "dx": xs.grad, "dw1": torch.stack([w.grad for w in w1s]),
           "dw2": torch.stack([w.grad for w in w2s])}
    if ps is not None:
        res["dprobs"] = ps.grad
    if gm is not None:
        for n, t in gm.named_parameters():
            res["d_" + n] = t.grad.clone()
            t.grad = None
    return res, got, scalars


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return ((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300)).item()


def rms(t):
    return t.double().pow(2).mean().sqrt().item()


def case(name, site, m, d, f, k, gm, gen, layer, row_map=True):
    weighted = site == "routed"
    x, p, w1, w2, dout = operands(m, d, f, gen, weighted, k)
    run(site, x, m, p, w1, w2, gm, dout, False, layer, row_map)      # warm-up: the kernels' autotuning picks its tiles
    r_off, got_off, _ = run(site, x, m, p, w1, w2, gm, dout, False, layer, row_map)
    r_on, got, sc = run(site, x, m, p, w1, w2, gm, dout, True, layer, row_map)
    T = sum(m)
    check(f"{name}: nothing recorded off a logging step", not got_off, f"{len(got_off)} calls")
    diff = [key for key in r_off if not torch.equal(r_on[key], r_off[key])]
    check(f"{name}: output and gradients bit-identical with recording", not diff,
          f"{len(r_off)} tensors, differing: {diff or 'none'}")
    if not check_one(name, got, site, T, f):
        return
    _, z1, z2, g, h, counts = got[0]
    # fp32 reference without quantization, per expert
    worst = {"z1": 1.0, "z2": 1.0, "g": 1.0, "h": 1.0}
    s = 0
    for e, n in enumerate(m):
        if n == 0:
            continue
        y = x[s:s + n].float() @ w1[e].float().t()
        r2, r1 = y[:, :f], y[:, f:]
        if gm is None:
            rg = F.silu(r2)
        else:
            rg = gm(r2, expert_ids=torch.full((n,), e, device=dev, dtype=torch.long))
        for key, a, b in (("z1", z1[s:s + n], r1), ("z2", z2[s:s + n], r2), ("g", g[s:s + n], rg),
                          ("h", h[s:s + n], rg * r1)):
            if n >= 31:                                       # a correlation over very few rows is noisy
                worst[key] = min(worst[key], corr(a, b))
        s += n
    # MXFP4 rounding of x and W leaves a correlation of about 0.985 for z and 0.97 for h (job 620023); rows of
    # another expert or padding rows would give a correlation near 0
    check(f"{name}: handed tensors are the tokens in expert order",
          min(worst["z1"], worst["z2"], worst["g"]) > 0.95 and worst["h"] > 0.93,
          "smallest per-expert correlation with unquantized fp32: "
          + ", ".join(f"{k_} {v:.5f}" for k_, v in worst.items()))
    check(f"{name}: token counts", (counts is None) == (site != "routed")
          and (counts is None or [int(c) for c in counts] == list(m)), f"{'none' if counts is None else 'per expert'}")
    for key, t in (("z1", z1), ("z2", z2), ("h", h), ("g", g)):
        tag = f"gate-moments/{site}/{key}_rms"
        v = sc.get(tag)
        ok = v is not None and abs(v - rms(t)) <= 1e-5 * rms(t)
        check(f"{name}: logged {tag}", ok, f"logged {v if v is None else round(v, 6)}, from the tensor {rms(t):.6f}")
    if gm is not None:
        co = gm.coefficients()
        for alps, here in (("pL", "p_l"), ("pR", "p_r"), ("b", "b")):
            tag = f"learned-gate/{site}/{alps}_mean"
            v, ref = sc.get(tag), co[here].double().mean().item()
            check(f"{name}: logged {tag}", v is not None and abs(v - ref) < 1e-6,
                  f"logged {v if v is None else round(v, 6)}, module mean {ref:.6f}")
    return sc


def check_one(name, got, site, T, f):
    ok = len(got) == 1 and got[0][0] == site and tuple(got[0][1].shape) == (T, f) and tuple(got[0][2].shape) == (T, f)
    check(f"{name}: one record_glu call with one row per token", ok,
          f"{len(got)} calls" + (f", site {got[0][0]}, z1 {tuple(got[0][1].shape)}, expected ({T}, {f})" if got else ""))
    return ok


def main():
    MX._alto()
    gen = torch.Generator(device=dev).manual_seed(3)
    sc = case("routed SwiGLU", "routed", M16, 384, 448, 384, None, gen, 3)
    case("routed SwiGLU, no token-order map", "routed", M16, 384, 448, 384, None, gen, 3, row_map=False)
    sc_g = case("routed split pglu", "routed", M16, 384, 448, 384, gate_module(16), gen, 4)
    case("routed split pglu, aligned counts", "routed", [128, 256, 0, 1024], 384, 448, 384, gate_module(4), gen, 5)
    case("shared SwiGLU", "shared", [4096], 768, 448, 768, None, gen, 2)
    case("shared split pglu", "shared", [4096], 768, 448, 768, gate_module(1), gen, 2)
    case("dense SwiGLU", "dense", [4096], 768, 1920, 768, None, gen, 1)
    case("dense split pglu", "dense", [4096], 768, 1920, 768, gate_module(1), gen, 1)
    if sc_g:
        print(f"\n{len(sc_g)} scalars logged for the routed split pglu call; the moments and learned-gate tags:")
        for k_ in sorted(sc_g):
            if k_.startswith(("gate-moments/", "learned-gate/")):
                print(f"   {k_} = {sc_g[k_]:.6g}")
    print("ALL PASS" if OK[0] else "SOME CHECKS FAILED")
    sys.exit(0 if OK[0] else 1)


if __name__ == "__main__":
    main()
