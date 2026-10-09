"""Body-frame geometry checks: x forward, y starboard, z down.
Run: .venv/bin/python -m unittest discover -s tests -p 'test_thruster_mapping.py'
"""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from thruster import Thruster
from controller import WaypointController
from apf_evader import APFEvader
from hjb_torch import HJBTorch
from dynamics import VesselDynamics
from maneuvers import cmd


class ThrusterMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / 'config/vessel_config.yaml').open() as f:
            cls.cfg = yaml.safe_load(f)
        with (ROOT / 'config/game_config.yaml').open() as f:
            cls.game = yaml.safe_load(f)
        cls.thr = Thruster(cls.cfg, ROOT / 'config')

    def geometry(self, fp_kgf, fs_kgf):
        # Moment from r cross F, independently of the allocator formula.
        forces = np.array([[fp_kgf*self.thr.g, 0., 0.],
                           [fs_kgf*self.thr.g, 0., 0.]])
        positions = np.array([[0., -self.thr.arm, 0.],
                              [0., self.thr.arm, 0.]])
        moment = np.cross(positions, forces).sum(axis=0)
        return np.array([forces[:, 0].sum(), 0., moment[2]])

    def test_forward_map_matches_thruster_geometry(self):
        for fp, fs in [(0, 0), (.6, .6), (.6, 0), (0, .6), (1.2, .4), (-1, 3)]:
            with self.subTest(fp=fp, fs=fs):
                tau, applied = self.thr.allocate(fp, fs)
                np.testing.assert_allclose(tau, self.geometry(*applied), atol=1e-12)
                self.assertTrue(all(0 <= x <= self.thr.f_max_kgf for x in applied))

    def test_port_and_starboard_initial_turn_directions(self):
        dyn = VesselDynamics(self.cfg)
        for fp, fs, sign in [(.6, 0, 1), (0, .6, -1)]:
            tau, _ = self.thr.allocate(fp, fs)
            self.assertGreater(sign * tau[2], 0)
            self.assertGreater(sign * dyn.nu_dot(np.zeros(3), tau)[2], 0)

    def test_controller_inverse_round_trip_and_saturation(self):
        controller = WaypointController(self.cfg, self.thr)
        for tu, tr in [(12, 0), (12, 1.2356379), (12, -1.2356379), (0, 5), (100, -10)]:
            with self.subTest(tu=tu, tr=tr):
                applied, forces = controller._allocate(tu, tr)
                np.testing.assert_allclose(applied, self.geometry(*forces), atol=1e-12)
                self.assertTrue(all(0 <= x <= self.thr.f_max_kgf for x in forces))
                if tu == 12:
                    np.testing.assert_allclose(applied, [tu, 0, tr], atol=1e-12)
                # Both thrusters can saturate at maximum, leaving zero yaw authority.
                if tr > 0:
                    self.assertGreaterEqual(forces[0], forces[1])
                if tr < 0:
                    self.assertGreaterEqual(forces[1], forces[0])

    def test_apf_matches_geometric_allocation(self):
        evader = APFEvader(self.game, self.thr)
        controller = WaypointController(self.cfg, self.thr)
        for tu, tr in [(12, 1.2), (12, -1.2), (0, 5), (100, -10)]:
            _, forces = controller._allocate(tu, tr)
            np.testing.assert_allclose(evader._allocate_clamp(tu, tr),
                                       self.geometry(*forces), atol=1e-12)

    def test_torch_apf_matches_geometric_allocation(self):
        physics = HJBTorch(self.cfg, self.game)
        evader = APFEvader(self.game, self.thr)
        controller = WaypointController(self.cfg, self.thr)
        states = np.zeros((4, 9))
        states[:, :2] = [[5, 2], [5, -2], [0, 5], [0, -5]]
        states[:, 3] = [0, 0, 3, 3]
        tu, tr = physics._apf_tau(torch.tensor(states, dtype=torch.float64))
        for i, state in enumerate(states):
            command = evader.command(state)
            _, forces = controller._allocate(command[0], command[2])
            np.testing.assert_allclose([tu[i].item(), 0, tr[i].item()],
                                       self.geometry(*forces), atol=1e-12)

    def test_maneuver_differential_is_port_minus_starboard(self):
        for diff in [.6, -.6, 3., -3.]:
            fp, fs = cmd(.9, diff)
            tau, _ = self.thr.allocate(fp, fs)
            self.assertGreater(np.sign(diff)*(fp-fs), 0)
            self.assertGreater(np.sign(diff)*tau[2], 0)


if __name__ == '__main__':
    unittest.main()
