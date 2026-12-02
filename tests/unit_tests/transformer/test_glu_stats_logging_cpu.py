# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Standalone CPU tests of glu_stats_logging, avoiding Megatron/TE/CUDA imports.

Each piece is checked against an independent reference (the ALTO exponent from its float
definition, round-to-nearest-even by brute force over the E2M1 grid, stochastic rounding by
Monte Carlo, relative error by an explicit quantize-dequantize).

Run: python tests/unit_tests/transformer/test_glu_stats_logging_cpu.py
"""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "glu_stats_logging", ROOT / "megatron/core/transformer/glu_stats_logging.py"
)
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)

GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def make_config(**overrides):
    cfg = dict(
        gated_linear_unit=True,
        use_te_activation_func=False,
        activation_func=F.silu,
        activation_func_clamp_value=None,
        glu_linear_offset=0.0,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def make_mlp(site="routed", layer=0, **config):
    return SimpleNamespace(config=make_config(**config), glu_stats_site=site, glu_stats_layer=layer)


def reference_exponent(amax: float) -> float:
    """ALTO: floor(log2 amax) - 2, plus 1 when the significand is >= 1.75."""
    if amax == 0:
        return -126.0
    k = math.floor(math.log2(amax))
    return k - 2 + (1 if amax / 2.0 ** k >= 1.75 else 0)


def reference_rn(a: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 value of |y| (clamped at 6), ties to the even code (even grid index)."""
    a = a.double().clamp(max=6.0)
    dist_ = (a.unsqueeze(-1) - GRID).abs()
    best = dist_.min(-1, keepdim=True).values
    tied = dist_ == best
    # among tied codes prefer the even index
    even = tied & (torch.arange(8) % 2 == 0)
    idx = torch.where(even.any(-1), even.float().argmax(-1), tied.float().argmax(-1))
    return GRID[idx]


def reference_qdq_rn(x: torch.Tensor) -> torch.Tensor:
    """Explicit MXFP4 round-to-nearest of x [rows, D] (D multiple of 32), in float64."""
    xb = x.reshape(x.shape[0], -1, 32)
    amax = xb.abs().amax(-1)
    e = torch.tensor([[reference_exponent(float(a)) for a in row] for row in amax.float()],
                     dtype=torch.float64)
    scale = (2.0 ** e).unsqueeze(-1)
    y = xb.double() / scale
    return (torch.sign(y) * reference_rn(y.abs()) * scale).reshape(x.shape)


def run_step(mlp, fc1_output, value_weight=None):
    """One sampled step: observe inside the forward scope, then backward through the GLU."""
    gs.set_active(True)
    with gs.forward_scope():
        gs.observe_fc1(mlp, fc1_output)
        half = fc1_output.shape[-1] // 2
        z2, z1 = fc1_output[..., :half], fc1_output[..., half:]
        h = mlp.config.activation_func(z2) * z1
    w = value_weight if value_weight is not None else torch.ones_like(h)
    (h * w).sum().backward()
    return gs.collect(4, torch.device("cpu")), h


class TestBlockArithmetic(unittest.TestCase):
    def test_alto_exponent_matches_definition(self):
        g = torch.Generator().manual_seed(0)
        vals = torch.cat([
            torch.exp(torch.randn(2000, generator=g, dtype=torch.float64) * 20).float(),
            torch.tensor([0.0, 1.0, 1.75, 1.7499, 3.5, 6.0, 2.0 ** -130, 1e30]),
        ])
        for dtype in (torch.float32, torch.bfloat16):
            v = vals.to(dtype)
            got = gs.alto_scale_exponent(v)
            ref = torch.tensor([max(reference_exponent(float(a)), -126.0) for a in v.float()])
            self.assertTrue(torch.equal(got, ref), f"{dtype}")
            # every block max above the exponent clamp lands in [3.5, 7) after scaling
            ok = (v.float() > 2.0 ** -120)
            y = v.float()[ok] / torch.exp2(got[ok])
            self.assertTrue(((y >= 3.5) & (y < 7.0)).all())

    def test_round_to_nearest_even(self):
        y = torch.linspace(0, 7, 7001, dtype=torch.float32)
        y = torch.cat([y, GRID.float(), torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])])
        nonzero, rn_flush, _, rn_err2, _ = gs.e2m1_rounding(y)
        ref = reference_rn(y)
        self.assertTrue(torch.allclose(rn_err2.double(), (ref - y.double()) ** 2, atol=1e-10))
        self.assertTrue(torch.equal(rn_flush, (ref == 0) & (y > 0)))
        self.assertTrue(torch.equal(nonzero, y > 0))

    def test_stochastic_rounding_expectations(self):
        g = torch.Generator().manual_seed(1)
        y = torch.tensor([0.1, 0.3, 0.49, 0.8, 1.3, 2.6, 3.9, 5.1, 6.3])
        _, _, p0, _, sr_err2 = gs.e2m1_rounding(y)
        n = 400_000
        a = y.double().clamp(max=6.0).unsqueeze(0).expand(n, -1)
        i = (torch.bucketize(a, GRID, right=True) - 1).clamp(0, 6)
        lo, hi = GRID[i], GRID[i + 1]
        up = torch.rand(a.shape, generator=g, dtype=torch.float64) < (a - lo) / (hi - lo)
        q = torch.where(up, hi, lo)
        mc_p0 = (q == 0).double().mean(0)
        mc_err2 = ((q - y.double()) ** 2).mean(0)
        self.assertTrue(torch.allclose(p0.double(), mc_p0, atol=4e-3))
        self.assertTrue(torch.allclose(sr_err2.double(), mc_err2, rtol=2e-2, atol=1e-4))

    def test_block_kurtosis_extremes(self):
        x = torch.zeros(1, 96)
        x[0, :32] = 0.7  # constant block -> kappa 1
        x[0, 40] = -3.0  # one non-zero value -> kappa 32; third block all zero -> skipped
        s = dict(zip(gs._TENSOR_SUMS, gs.tensor_sums(x).tolist()))
        self.assertEqual(s["blocks"], 2)
        self.assertAlmostEqual(s["kurtosis_sum"], 33.0, places=4)
        self.assertEqual(s["kurtosis_gt8"], 1)
        # the spike block has median 0 -> counts above every max/median threshold
        self.assertEqual(s["maxmed_gt28"], 1)

    def test_gaussian_block_kurtosis(self):
        g = torch.Generator().manual_seed(2)
        x = torch.randn(4096, 256, generator=g)
        s = dict(zip(gs._TENSOR_SUMS, gs.tensor_sums(x).tolist()))
        self.assertAlmostEqual(s["kurtosis_sum"] / s["blocks"], 2.8, delta=0.05)


class TestRecording(unittest.TestCase):
    def setUp(self):
        gs.set_active(False)

    def test_end_to_end_matches_explicit_quantization(self):
        g = torch.Generator().manual_seed(3)
        fc1 = (torch.randn(300, 2 * 128, generator=g) * torch.rand(300, 1, generator=g) * 4)
        fc1 = fc1.bfloat16().requires_grad_(True)
        w = torch.randn(300, 128, generator=g).bfloat16()
        stats, h = run_step(make_mlp(layer=2), fc1, w)
        key = "glu_stats/routed/{}_layer_2"

        h64 = h.detach().double()
        self.assertAlmostEqual(stats[key.format("h_rms")], h64.square().mean().sqrt().item(),
                               places=6)
        ref = reference_qdq_rn(h.detach())
        relerr = ((ref - h64).square().sum() / h64.square().sum()).sqrt().item()
        self.assertAlmostEqual(stats[key.format("h_mxfp4alto_rn_relerr")], relerr, places=6)
        flush = ((ref == 0) & (h64 != 0)).sum().item() / (h64 != 0).sum().item()
        self.assertAlmostEqual(stats[key.format("h_mxfp4alto_rn_flush")], flush, places=9)

        dz2 = fc1.grad[:, :128].double()
        self.assertAlmostEqual(stats[key.format("dz2_rms")], dz2.square().mean().sqrt().item(),
                               places=6)
        ref = reference_qdq_rn(fc1.grad[:, :128])
        relerr = ((ref - dz2).square().sum() / dz2.square().sum()).sqrt().item()
        self.assertAlmostEqual(stats[key.format("dz2_mxfp4alto_rn_relerr")], relerr, places=6)

        # dead zone of the slope f'(z2) with each block's own scale
        z = fc1.detach()[:, :128].float().requires_grad_(True)
        (slope,) = torch.autograd.grad(F.silu(z).sum(), z)
        ref = reference_qdq_rn(slope)
        frac = ((ref == 0) & (slope != 0)).sum().item() / (slope != 0).sum().item()
        self.assertAlmostEqual(stats[key.format("deadzone_fp4blk_rn")], frac, places=9)
        blkmax = slope.abs().reshape(300, -1, 32).amax(-1)
        self.assertAlmostEqual(stats[key.format("deadzone_ref_slope_blkmax")],
                               blkmax.mean().item(), places=5)
        # only this (site, layer) is reported
        self.assertTrue(all(k.startswith("glu_stats/routed/") and k.endswith("_layer_2")
                            for k in stats))

    def test_inactive_and_sampling(self):
        mlp = make_mlp()
        fc1 = torch.randn(8, 64, requires_grad=True)
        with gs.forward_scope():
            gs.observe_fc1(mlp, fc1)
        self.assertEqual(gs._acc, {})
        self.assertEqual(gs.collect(1, torch.device("cpu")), {})
        self.assertTrue(gs.should_log(200, 100))
        self.assertFalse(gs.should_log(150, 100))
        self.assertFalse(gs.should_log(100, 0))
        with self.assertRaises(ValueError):
            gs.should_log(1, -1)

    def test_recompute_counted_once(self):
        """A checkpointed MLP runs its forward twice. The first, under no_grad inside the
        scheduled forward, records h; the recomputation in backward, outside it, registers the
        dz2 hook. The pooled sums equal those of a single uncheckpointed pass."""
        g = torch.Generator().manual_seed(4)
        data = torch.randn(64, 128, generator=g)
        plain = make_mlp()
        fc1 = data.clone().requires_grad_(True)
        expected, _ = run_step(plain, fc1)

        gs.set_active(True)
        with gs.forward_scope(), torch.no_grad():
            gs.observe_fc1(plain, data.clone())  # first forward: h only
        fc1 = data.clone().requires_grad_(True)
        gs.observe_fc1(plain, fc1)  # recomputation: dz2 hook only
        z2, z1 = fc1[:, :64], fc1[:, 64:]
        (F.silu(z2) * z1).sum().backward()
        got = gs.collect(4, torch.device("cpu"))
        self.assertEqual(got.keys(), expected.keys())
        for k in expected:
            self.assertAlmostEqual(got[k], expected[k], places=12, msg=k)

    def test_reset_attempt_discards(self):
        gs.set_active(True)
        with gs.forward_scope():
            gs.observe_fc1(make_mlp(), torch.randn(8, 64))
        gs.reset_attempt()
        self.assertEqual(gs.collect(1, torch.device("cpu")), {})

    def test_unsupported_gates_and_unassigned_layers_record_nothing(self):
        gs.set_active(True)
        with gs.forward_scope():
            gs.observe_fc1(make_mlp(pnglu=True), torch.randn(8, 64))
            gs.observe_fc1(make_mlp(gated_linear_unit=False), torch.randn(8, 64))
            gs.observe_fc1(make_mlp(use_te_activation_func=True), torch.randn(8, 64))
            gs.observe_fc1(make_mlp(layer=None), torch.randn(8, 64))
        self.assertEqual(gs._acc, {})
        gs.set_active(False)

    def test_clamp_and_offset_follow_the_glu(self):
        g = torch.Generator().manual_seed(5)
        fc1 = torch.randn(32, 128, generator=g) * 5
        mlp = make_mlp(activation_func_clamp_value=2.0, glu_linear_offset=1.0)
        gs.set_active(True)
        with gs.forward_scope():
            gs.observe_fc1(mlp, fc1)
        stats = gs.collect(1, torch.device("cpu"))
        h = F.silu(fc1[:, :64].clamp(max=2.0)) * (fc1[:, 64:].clamp(-2.0, 2.0) + 1.0)
        self.assertAlmostEqual(stats["glu_stats/routed/h_rms_layer_0"],
                               h.double().square().mean().sqrt().item(), places=6)

    def test_assign_layer_walks_submodules(self):
        class Leaf(torch.nn.Module):
            glu_stats_site = "routed"

        outer = torch.nn.Sequential(Leaf(), torch.nn.Sequential(Leaf()), torch.nn.Linear(2, 2))
        gs.assign_layer(outer, 7)
        self.assertEqual([m.glu_stats_layer for m in outer.modules() if isinstance(m, Leaf)],
                         [7, 7])


def distributed_worker(rank, rendezvous, data):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        gs.set_active(True)
        with gs.forward_scope():
            # unequal token counts per rank; layer 1 only on rank 1 (a PP stage that owns it)
            gs.observe_fc1(make_mlp(layer=0), data[:50] if rank == 0 else data[50:])
            if rank == 1:
                gs.observe_fc1(make_mlp(site="shared", layer=1), data)
        stats = gs.collect(2, torch.device("cpu"))
        torch.save(stats, f"{rendezvous[len('file://'):]}.rank{rank}")
    finally:
        dist.destroy_process_group()


class TestDistributed(unittest.TestCase):
    def test_pooled_over_ranks_equals_one_tensor(self):
        data = torch.randn(70, 128, generator=torch.Generator().manual_seed(6))
        gs.set_active(True)
        with gs.forward_scope():
            gs.observe_fc1(make_mlp(layer=0), data)
            gs.observe_fc1(make_mlp(site="shared", layer=1), data)
        expected = gs.collect(2, torch.device("cpu"))
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = f"file://{tmp}/rendezvous"
            mp.spawn(distributed_worker, args=(rendezvous, data), nprocs=2, join=True)
            got = [torch.load(f"{tmp}/rendezvous.rank{r}") for r in range(2)]
        self.assertEqual(got[0], got[1])
        self.assertEqual(got[0].keys(), expected.keys())
        for k in expected:
            self.assertAlmostEqual(got[0][k], expected[k], places=12, msg=k)


if __name__ == "__main__":
    unittest.main()
