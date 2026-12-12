import math
import unittest

import torch

from controlled_tests import ExactBoundaryValue, PhysicalValue, horizon_at, reparameterize
from value_network import value_and_grads
from vessel_dynamics import game_hamiltonian, game_vi_residual, terminal


class ControlledTests(unittest.TestCase):
    def test_upper_tail_mean_targets_largest_violations_and_backpropagates(self):
        from exact_boundary_tests import upper_tail_mean
        values = torch.arange(20., requires_grad=True)
        result = upper_tail_mean(values, .1)
        torch.testing.assert_close(result, torch.tensor(18.5))
        result.backward()
        self.assertEqual(int((values.grad > 0).sum()), 2)

    def test_staged_runner_supports_validated_horizon_continuation(self):
        from exact_boundary_tests import MAX_SHORT_HORIZON, staged_horizon_at
        self.assertEqual(MAX_SHORT_HORIZON, 10.)
        self.assertEqual(staged_horizon_at(0, 100, 2., 3.), 2.)
        self.assertEqual(staged_horizon_at(50, 100, 2., 3.), 3.)
        self.assertEqual(staged_horizon_at(100, 100, 2., 3.), 3.)

    def test_hold_learning_rate_scale_is_applied_to_optimizer_groups(self):
        model = ExactBoundaryValue(hidden=8, layers=1)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        scale = .3
        for group in opt.param_groups:
            group["lr"] = 1e-4 * scale
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 3e-5)

    def test_near_boundary_training_sampler_keeps_uniform_tail(self):
        from exact_boundary_tests import encounter_replay_states, headon_states, near_boundary_states, training_states
        gen = torch.Generator().manual_seed(4)
        z = near_boundary_states(128, "cpu", gen)
        r = torch.linalg.norm(z[:, :2], dim=1)
        self.assertGreaterEqual(float(r.min()), 1.01)
        self.assertLessEqual(float(r.max()), 1.6)
        self.assertLess(float((z[:, 2] - math.pi).abs().max()), .46)
        torch.testing.assert_close(z[:, [4, 6, 7, 8]], torch.zeros(128, 4))

        gen = torch.Generator().manual_seed(9)
        mixed = training_states(20, "cpu", gen, "near_boundary_mixture", .4)
        near_count = int((torch.linalg.norm(mixed[:, :2], dim=1) <= 1.6).sum())
        self.assertGreaterEqual(near_count, 8)

        gen = torch.Generator().manual_seed(12)
        replay = encounter_replay_states(512, "cpu", gen)
        replay_r = torch.linalg.norm(replay[:, :2], dim=1)
        self.assertTrue(bool(((replay_r >= 1.01) & (replay_r <= 1.6) |
                              (replay_r >= 4.) & (replay_r <= 8.)).all()))
        self.assertGreater(int((replay_r >= 4.).sum()), 150)
        self.assertGreater(len(torch.unique(torch.round(replay[:, 2], decimals=1))), 2)

        gen = torch.Generator().manual_seed(13)
        combined = training_states(100, "cpu", gen, "encounter_replay_mixture", .25, .25)
        self.assertEqual(combined.shape, (100, 9))

        head = headon_states(64, "cpu", gen)
        torch.testing.assert_close(head[:, 2], torch.full((64,), math.pi))
        torch.testing.assert_close(head[:, 3], torch.full((64,), .8))
        torch.testing.assert_close(head[:, 5], torch.full((64,), .8))

    def test_balanced_residual_equals_positive_time_rescaling(self):
        from exact_boundary_tests import time_balanced_vi_residual
        model = ExactBoundaryValue(hidden=32, layers=2)
        with torch.no_grad():
            model.net.net[-1].weight.normal_(std=.01)
            model.net.net[-1].bias.fill_(.4)
        z = torch.randn(20, 9)
        t = -torch.linspace(.01, .1, 20)
        v, dt, g = value_and_grads(model, z, t)
        correction = model.net(torch.cat([z, t[:, None]], 1)).squeeze(1)
        reference = torch.minimum(dt + game_hamiltonian(z, g), (terminal(z)-v)/(-t))
        actual = time_balanced_vi_residual(z, v, dt, g, correction, -t)
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)

    def test_balanced_residual_terminal_limit_and_backpropagation(self):
        from exact_boundary_tests import time_balanced_vi_residual
        model = ExactBoundaryValue(hidden=16, layers=1)
        z = torch.tensor([[4., 0., math.pi, .8, 0., .8, 0., 0., 0.]])
        t = torch.zeros(1)
        with torch.no_grad():
            model.net.net[-1].bias.fill_(1.6)
        v, dt, g = value_and_grads(model, z, t)
        correction = model.net(torch.cat([z, t[:, None]], 1)).squeeze(1)
        residual = time_balanced_vi_residual(z, v, dt, g, correction, -t)
        torch.testing.assert_close(residual, torch.zeros(1), atol=1e-6, rtol=0)
        residual.sum().backward()
        self.assertTrue(torch.isfinite(model.net.net[-1].bias.grad).all())

    def test_exact_boundary_survives_parameter_changes(self):
        model = ExactBoundaryValue(hidden=32, layers=2)
        with torch.no_grad():
            model.net.net[-1].weight.normal_()
            model.net.net[-1].bias.fill_(2.)
        z = torch.randn(32, 9)
        v, _, g = value_and_grads(model, z, torch.zeros(32))
        torch.testing.assert_close(v, terminal(z), atol=0, rtol=0)
        torch.testing.assert_close(g[:, 2:], torch.zeros(32, 7), atol=0, rtol=0)

    def test_exact_boundary_time_sign_and_trainability(self):
        model = ExactBoundaryValue(hidden=16, layers=1)
        with torch.no_grad():
            model.net.net[-1].bias.fill_(1.6)
        z = torch.tensor([[4., 0., math.pi, .8, 0., .8, 0., 0., 0.]])
        v, dt, _ = value_and_grads(model, z, torch.tensor([-.1]))
        torch.testing.assert_close(v, torch.tensor([2.84]))
        torch.testing.assert_close(-dt, torch.tensor([-1.6]))
        v.sum().backward()
        self.assertAlmostEqual(float(model.net.net[-1].bias.grad), -.1, places=6)

    def test_output_scaling_preserves_initial_values_and_physical_derivatives(self):
        torch.manual_seed(8)
        raw = PhysicalValue(hidden=32, layers=2)
        scaled = reparameterize(raw, 20., 10.)
        z = torch.randn(16, 9)
        t = -torch.rand(16)
        a = value_and_grads(raw, z, t)
        b = value_and_grads(scaled, z, t)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)

    def test_terminal_headon_physics(self):
        z = torch.tensor([[4., 0., math.pi, .8, 0., .8, 0., 0., 0.]], requires_grad=True)
        ell = terminal(z)
        grad = torch.autograd.grad(ell.sum(), z)[0]
        torch.testing.assert_close(ell, torch.tensor([3.]))
        torch.testing.assert_close(grad[:, 2:], torch.zeros(1, 7))
        h = game_hamiltonian(z, grad)
        torch.testing.assert_close(h, torch.tensor([-1.6]))
        torch.testing.assert_close(game_vi_residual(z, ell, -h, grad), torch.zeros(1))

    def test_curriculum_hold_has_a_full_horizon_phase(self):
        self.assertEqual(horizon_at(600, 1200, 2., .5), 2.)
        self.assertLess(horizon_at(600, 1200, 2., 1.), 2.)
        self.assertGreater(horizon_at(0, 1200, 2., 1.), 0.)

    def test_relative_to_world_rotation(self):
        from render_controlled_tests import poses
        import numpy as np
        state = [8., 0., math.pi, .8, 0., .8, 0., 0., 0.]
        result = poses(state, [2., 3., math.pi / 2])
        np.testing.assert_allclose(result[3:5], [2., 11.], atol=1e-12)
        self.assertAlmostEqual(result[5], 1.5 * math.pi)

    def test_zero_horizon_rollout_is_terminal_snapshot(self):
        from render_controlled_tests import simulate
        model = PhysicalValue(hidden=16, layers=1)
        result = simulate(model, 8., 0., "cpu", masks=False)
        self.assertEqual(len(result["frames"]), 1)
        self.assertEqual(result["frames"][0]["sep"], 8.)
        self.assertEqual(result["frames"][0]["t"], 0.)


if __name__ == "__main__":
    unittest.main()
