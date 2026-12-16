"""Checks for histogram projection, missing data and period scaling."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/data_processing"))
from transitions import build_transitions, node_weights


def sample(damage, loss, days=7, group=1, dod=0.25, cell="G1C1"):
    return {"cell": cell, "group": group, "dod_action": dod,
            "soh_from": 1 - damage, "soh_to": 1 - damage - loss,
            "delta_soh": loss, "elapsed_days": days}


class TransitionTests(unittest.TestCase):
    def test_projection_preserves_mean_and_exact_nodes(self):
        grid = np.linspace(0, 0.2, 5)
        for value in [0, 0.025, 0.05, 0.0701, 0.2]:
            weights = node_weights(value, grid)
            self.assertAlmostEqual(sum(w for _, w in weights), 1)
            self.assertAlmostEqual(sum(grid[i] * w for i, w in weights), value)
        self.assertEqual(node_weights(1 - 0.95, grid), [(1, 1.0)])

    def test_histogram_uses_individual_samples(self):
        data = pd.DataFrame([sample(0.05, 0), sample(0.05, 0.05, cell="G1C2")])
        result = build_transitions(data, n_states=5)
        np.testing.assert_allclose(result["P"][1, 1], [0, 0.5, 0.5, 0, 0])
        self.assertAlmostEqual(result["counts"][1, 1].sum(), 2)

    def test_source_weights_and_small_loss(self):
        result = build_transitions(pd.DataFrame([sample(0.025, 0.01)]), n_states=5)
        self.assertAlmostEqual(result["counts"][0, 1].sum(), 0.5)
        self.assertAlmostEqual(result["counts"][1, 1].sum(), 0.5)
        for state in [0, 1]:
            expected = result["P"][state, 1] @ result["grid"]
            self.assertAlmostEqual(expected - result["grid"][state], 0.01)
            self.assertEqual(result["P"][state, 1, :state].sum(), 0)

    def test_period_scaling_and_eol_clipping(self):
        result = build_transitions(pd.DataFrame([sample(0.15, 0.2, days=14)]), n_states=5)
        np.testing.assert_allclose(result["P"][3, 1], [0, 0, 0, 0, 1])
        result = build_transitions(pd.DataFrame([sample(0, 0.02, days=14)]), n_states=5)
        self.assertAlmostEqual(result["P"][0, 1] @ result["grid"], 0.01)

    def test_missing_rows_remain_missing_and_assumptions_are_separate(self):
        result = build_transitions(pd.DataFrame([sample(0, 0.01)]), n_states=5)
        self.assertTrue(np.isnan(result["P"][2, 1]).all())
        self.assertFalse(result["valid"][2, 1])
        self.assertEqual(result["counts"][2, 1].sum(), 0)
        np.testing.assert_allclose(result["P"][:, 0], np.eye(5))
        np.testing.assert_allclose(result["P"][-1, :, -1], 1)
        self.assertEqual(result["counts"][:, 0].sum(), 0)

    def test_outside_starts_and_unselected_groups_are_excluded(self):
        data = pd.DataFrame([sample(0, 0.01), sample(-0.01, 0.01),
                             sample(0.2, 0.01), sample(0.3, 0.01),
                             sample(0, 0.01, group=40, dod=np.nan)])
        result = build_transitions(data, n_states=5)
        self.assertEqual(result["selected_observations"], 1)
        self.assertAlmostEqual(result["counts"].sum(), 1)

    def test_custom_actions_and_damage_range(self):
        data = pd.DataFrame([sample(0.025, 0.01, group="E3_10C", dod=0.15)])
        result = build_transitions(
            data,
            n_states=5,
            actions=np.array([0.0, 0.15, 1.0]),
            group_to_action={"E3_10C": 0.15},
            d_max=0.1,
        )
        self.assertEqual(result["P"].shape, (5, 3, 5))
        np.testing.assert_allclose(result["actions"], [0.0, 0.15, 1.0])
        self.assertAlmostEqual(result["grid"][-1], 0.1)
        self.assertAlmostEqual(result["counts"][:, 1].sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
