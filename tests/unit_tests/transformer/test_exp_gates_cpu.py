# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU tests of the learnable GLU gates of megatron/core/exp_gates.py (--exp-gate).

The training path of every gate, weighted_glu (fc1 output y = [y_gate | y_value] -> fc2 input
h = bf16(gate(y_gate) * y_value * prob)), and its analytic backward are compared with fp64
autograd of the defining formulas. With F_p(t) = ((1 + t)^(1-p) - 1) / (1 - p) for t >= 0,

    H(u) = F_{p_R}(u) for u >= 0,  -F_{p_L}(-u) for u < 0,
    gate(x) = H(x - b) - H(-b) + c x,

where pglu has p_L = p_R = softplus(rho), bglu a fixed p, split pglu its own p_L and p_R, and
c = 0 unless the gate has the slope shift c. Each expert has its own coefficients; the rows of y
are sorted by expert in segments of tokens_per_expert.

Run: python tests/unit_tests/transformer/test_exp_gates_cpu.py
"""

import unittest

import torch
import torch.nn.functional as F

from megatron.core import exp_gates

COUNTS = [0, 5, 37, 128, 3, 100, 64]  # uneven, one expert without tokens
P_L = [1.0, 0.3, 2.5, 1.0001, 0.05, 4.0, 0.999]
P_R = [1.0, 1.7, 0.4, 0.999, 3.0, 0.2, 1.6]
B = [1.0, 0.0, -0.7, 3.0, -2.0, 6.0, 0.25]
C = [0.0, 0.1, -0.05, 0.3, 0.0, 0.02, 0.2]
WIDTH = 96


def _f64(t, p):
    """F_p(t) for t >= 0 in fp64: l exprel((1 - p) l), l = ln(1 + t)."""
    l = torch.log1p(t)
    z = (1.0 - p) * l
    small = z.abs() < 1e-6
    zs = torch.where(small, torch.ones_like(z), z)
    return l * torch.where(small, 1.0 + z * (0.5 + z / 6.0), torch.expm1(zs) / zs)


def _h64(u, p_l, p_r):
    """H(u) in fp64. torch.where routes the gradient, so autograd gives the slope 1 at u = 0."""
    zero = torch.zeros_like(u)
    return torch.where(
        u >= 0, _f64(torch.where(u >= 0, u, zero), p_r), -_f64(torch.where(u < 0, -u, zero), p_l)
    )


def gate64(x, p_l, p_r, b, c):
    return _h64(x - b, p_l, p_r) - _h64(-b, p_l, p_r) + c * x


def per_expert(values, n=None):
    return torch.tensor([values[i % len(values)] for i in range(n or len(COUNTS))])


def rows(t):
    """Per-expert [E] -> per-row [N, 1] fp64."""
    return torch.repeat_interleave(t.detach().double(), torch.tensor(COUNTS)).unsqueeze(-1)


def segment(t):
    """Per-row [N, 1] -> per-expert sums [E]."""
    return exp_gates.segment_sum(t, COUNTS).squeeze(-1)


def rel(a, ref):
    a, ref = a.double(), ref.double()
    return ((a - ref).norm() / ref.norm().clamp_min(1e-300)).item()


def inputs(seed):
    """bf16 fc1 output with a wide range of gate inputs, some exactly at the expert's b."""
    gen = torch.Generator().manual_seed(seed)
    n = sum(COUNTS)
    y = torch.randn(n, 2 * WIDTH, generator=gen) * 2.0
    y[:, :WIDTH] *= torch.rand(n, 1, generator=gen) * 4.0
    y = y.bfloat16()
    b_rows = rows(per_expert(B)).bfloat16()
    y[:, :4] = b_rows  # gate input == b, where the slope is 1 from both sides
    prob = torch.rand(n, 1, generator=gen) * 0.3
    dh = (torch.randn(n, WIDTH, generator=gen) * 1e-2).bfloat16()
    return y, prob, dh


def inv_softplus(p):
    return torch.log(torch.expm1(p.double())).float()


def build(name):
    """The gate `name` with per-expert coefficients from P_L, P_R, B, C, and a function
    (y, prob, dh) -> fp64 truth: h and the gradients wrt y, prob and each parameter."""
    E = len(COUNTS)
    gate = exp_gates.LEARNABLE_GATES[name](num_local_experts=E)
    p_l, p_r, b, c = per_expert(P_L), per_expert(P_R), per_expert(B), per_expert(C)
    params = dict(gate.named_parameters())
    with torch.no_grad():
        gate.b.copy_(b)
        if "raw_p" in params:
            gate.raw_p.copy_(inv_softplus(p_l))
        if "raw_p_l" in params:
            gate.raw_p_l.copy_(inv_softplus(p_l))
            gate.raw_p_r.copy_(inv_softplus(p_r))
        if "c" in params:
            gate.c.copy_(c)

    def truth(y, prob, dh):
        leaves = {k: rows(v).requires_grad_() for k, v in gate.named_parameters()}
        y64 = y.double().requires_grad_()
        pr = prob.double().requires_grad_()
        if "raw_p" in leaves:
            pl = pr_ = F.softplus(leaves["raw_p"])
        elif "raw_p_l" in leaves:
            pl, pr_ = F.softplus(leaves["raw_p_l"]), F.softplus(leaves["raw_p_r"])
        else:
            pl = pr_ = torch.full_like(rows(gate.b), float(gate.p))
        cc = leaves["c"] if "c" in leaves else torch.zeros_like(rows(gate.b))
        g, v = y64.chunk(2, -1)
        h = gate64(g, pl, pr_, leaves["b"], cc) * v * pr
        (h * dh.double()).sum().backward()
        return h.detach(), y64.grad, pr.grad, {k: segment(t.grad) for k, t in leaves.items()}

    return gate, truth


class TestLearnableGates(unittest.TestCase):
    def check(self, name, seed):
        gate, truth = build(name)
        y, prob, dh = inputs(seed)
        h_ref, dy_ref, dprob_ref, dparam_ref = truth(y, prob, dh)

        yy, pp = y.clone().requires_grad_(), prob.clone().requires_grad_()
        h = gate.weighted_glu(yy, pp, COUNTS)
        h.backward(dh)

        self.assertEqual(h.dtype, torch.bfloat16)
        # one rounding from the exact value: at most a few elements off by one bf16 step
        self.assertLess((h != h_ref.bfloat16()).sum().item(), 1e-3 * h.numel(), name)
        self.assertLess((yy.grad != dy_ref.bfloat16()).sum().item(), 2e-3 * yy.numel(), name)
        self.assertLess(rel(pp.grad, dprob_ref), 1e-5, name)
        for k, param in gate.named_parameters():
            self.assertEqual(param.dtype, torch.float32)
            self.assertTrue(param.keep_fp32)
            self.assertLess(rel(param.grad, dparam_ref[k]), 1e-5, f"{name} d{k}")
            self.assertEqual(param.grad[0].item(), 0.0, f"{name} d{k} of the empty expert")

    def test_pglu(self):
        self.check("exp_pglu", 0)

    def test_pglu_with_slope_shift(self):
        self.check("exp_pglu_c", 1)

    def test_bglu_p2_with_slope_shift(self):
        self.check("exp_bglu_p2_c", 2)

    def test_split_pglu(self):
        self.check("exp_pglu_split", 3)

    def test_slope_is_one_at_b(self):
        """The input gradient at gate input == b is prob * y_value (slope 1), not 0."""
        gate, _ = build("exp_pglu_split")
        y, prob, _ = inputs(4)
        yy = y.clone().requires_grad_()
        gate.weighted_glu(yy, prob, COUNTS).sum().backward()
        expected = (prob * y[:, WIDTH:WIDTH + 4].float()).bfloat16()
        b_rows = rows(gate.b).squeeze(-1)
        at_b = b_rows.bfloat16().double() == b_rows  # experts whose b is a bf16 number
        self.assertGreater(at_b.sum().item(), 0)
        torch.testing.assert_close(yy.grad[at_b, :4], expected[at_b], rtol=0, atol=0)

    def test_dense_mlp_has_one_coefficient_set(self):
        """num_local_experts = 1 (dense and shared MLPs): no tokens_per_expert, no prob."""
        gate = exp_gates.LEARNABLE_GATES["exp_pglu"](num_local_experts=1)
        y = torch.randn(50, 2 * WIDTH).bfloat16()
        g, v = y.double().chunk(2, -1)
        one = torch.ones(1, dtype=torch.float64)
        ref = gate64(g, one, one, one, 0.0) * v  # init p = 1, b = 1
        h = gate.weighted_glu(y)
        self.assertLess((h != ref.bfloat16()).sum().item(), 1e-3 * h.numel())

    def test_split_equals_pglu_when_exponents_match(self):
        split, _ = build("exp_pglu_split")
        pglu, _ = build("exp_pglu")
        with torch.no_grad():
            split.raw_p_r.copy_(split.raw_p_l)
        x = torch.randn(sum(COUNTS), WIDTH) * 4.0
        with torch.no_grad():
            self.assertLess(rel(split(x, COUNTS), pglu(x, COUNTS)), 1e-6)

    def test_every_gate_is_zero_at_zero(self):
        x = torch.zeros(4, 8)
        for name, fn in exp_gates.GATES.items():
            gate = fn(num_local_experts=1) if isinstance(fn, type) else fn
            with torch.no_grad():
                self.assertEqual(gate(x).abs().max().item(), 0.0, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
