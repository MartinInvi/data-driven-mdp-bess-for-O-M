"""Resale calibration and its integration with weekly rewards and results."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import main as runner
from data_driven_mdp_bess import parameters as par
from data_driven_mdp_bess.resale import resale_value, reventa, CURVES
from data_driven_mdp_bess.mdp import make_mdp_kernel
from data_processing.demand import DemandBank
from data_processing.montecarlo import build_weekly_rewards


class ResaleTests(unittest.TestCase):
    def test_linear_reference_and_shapes(self):
        damage = np.array([[0, 0.05], [0.1, 0.2]])
        np.testing.assert_allclose(resale_value(damage, 6300, 0.2),
                                   [[6300, 4725], [3150, 0]])
        for curve in CURVES:
            self.assertEqual(resale_value(damage, 6300, 0.2, curve).shape, damage.shape)
            self.assertAlmostEqual(float(resale_value(0, 6300, 0.2, curve)), 6300)

    def test_nonlinear_calibration_and_original_curve(self):
        np.testing.assert_allclose(resale_value([0, 0.02, 0.2], 6300, 0.2, "codo"),
                                   [6300, 4410, 0])
        np.testing.assert_allclose(resale_value([0, 0.02, 0.135, 0.2], 6300, 0.2, "tanh"),
                                   [6300, 4095, 2205, 0])
        self.assertAlmostEqual(float(resale_value(0.1, 6300, 0.2, "codo")),
                               2446.1324461941645)
        self.assertAlmostEqual(float(reventa(0.1, 0.2, "codo", 6300)),
                               2446.1324461941645)

    def test_bounds_and_monotonicity(self):
        for curve in CURVES:
            values = resale_value(np.linspace(-0.01, 0.21, 10001), 6300, 0.2, curve)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(((values >= 0) & (values <= 6300)).all())
            self.assertTrue((np.diff(values) <= 1e-9).all())
            self.assertEqual(values[0], 6300)
            self.assertEqual(values[-1], 0)

    def test_configuration_is_read_from_parameters(self):
        with patch.dict(par.CAIDAS, {"codo": (0.2, 0.8)}):
            self.assertAlmostEqual(float(resale_value(0.02, 6300, 0.2, "codo")), 5040)
        with patch.object(par, "MESETA", (0.97, 0.865)):
            self.assertAlmostEqual(float(resale_value(0.03, 6300, 0.2, "codo")), 4410)

    def test_invalid_inputs_are_rejected(self):
        for d, cost, end, curve in [(np.nan, 6300, 0.2, "linear"),
                                     (0.1, -1, 0.2, "codo"),
                                     (0.1, np.inf, 0.2, "tanh"),
                                     (0.1, 6300, 0, "linear"),
                                     (0.1, 6300, 0.1, "tanh"),
                                     (0.1, 6300, 0.2, "unknown")]:
            with self.assertRaises(ValueError):
                resale_value(d, cost, end, curve)
        with patch.dict(par.CAIDAS, {"codo": (0.3, 0.8)}):
            with self.assertRaises(ValueError):
                resale_value(0.1, 6300, 0.2, "codo")

    def test_rewards_solution_and_saved_resale_are_consistent(self):
        grid = np.array([0, 0.1, 0.2])
        actions = np.array([0, 0.25])
        weekly = np.zeros((3, 2, 3))
        weekly[:, 0] = np.eye(3)
        weekly[0, 1] = [0.9, 0.1, 0]
        weekly[1, 1] = [0, 0.9, 0.1]
        weekly[2, 1] = [0, 0, 1]
        transitions = {
            "damage_grid": grid, "actions": actions, "period_days": 7,
            "sample_states": np.array([0, 1]),
            "sample_actions": np.array([1, 1]),
            "sample_weights": np.ones(2),
            "sample_paths": np.array([np.linspace(0, 0.01, 8),
                                      np.linspace(0.1, 0.11, 8)]),
        }
        bank = DemandBank(np.array([[1] * 7, [3] * 7]))
        base = build_weekly_rewards(grid, actions, bank, par.E_NOM, par.P_SERV,
                                    par.C_PEN, par.C_B, np.zeros(3), transitions)
        kernel = make_mdp_kernel(weekly)
        original_base, original_kernel = base.copy(), kernel.copy()
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "RESULTS", Path(tmp)):
            for curve in CURVES:
                values = resale_value(grid, par.C_B, par.D_MAX, curve)
                expected_reward = build_weekly_rewards(
                    grid, actions, bank, par.E_NOM, par.P_SERV, par.C_PEN,
                    par.C_B, values, transitions)
                result = runner.solve_resale_case(curve, grid, actions, kernel, base,
                                                  bank, transitions, Path("synthetic.npz"),
                                                  make_plots=False)
                folder = Path(tmp) / f"weekly_{curve}_n3"
                settings = json.loads((folder / "settings.json").read_text())
                self.assertEqual(settings["resale"], curve)
                self.assertEqual(result["resale"], curve)
                with np.load(folder / "solution.npz") as solution:
                    self.assertEqual(str(solution["resale_curve"]), curve)
                    np.testing.assert_allclose(solution["resale_values"], values)
                    np.testing.assert_allclose(solution["R"], expected_reward)
                    np.testing.assert_allclose(solution["R"][:, :-1], base[:, :-1])
                    self.assertAlmostEqual(float(solution["V"][0]),
                                           settings["value_at_new_battery"])
        np.testing.assert_array_equal(base, original_base)
        np.testing.assert_array_equal(kernel, original_kernel)


if __name__ == "__main__":
    unittest.main()
