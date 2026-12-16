from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_processing.imperial import ACTIONS, isotonic_action_transitions
from data_processing.imperial_bootstrap import resample_curves_by_group
from data_processing.transitions import build_transitions


class ImperialActionTests(unittest.TestCase):
    def test_cell_bootstrap_preserves_stratum_sizes_and_unique_draw_ids(self):
        curve = lambda cell, group: (
            cell, group, 0.15, np.array([0.0, 1.0]), np.array([0.0, 0.1]))
        curves = [curve("E3_A", "E3_10C"), curve("E3_B", "E3_10C"),
                  curve("E5_A", "E5_40C")]
        first = resample_curves_by_group(curves, np.random.default_rng(42))
        repeat = resample_curves_by_group(curves, np.random.default_rng(42))

        self.assertEqual([(c[0], c[1]) for c in first],
                         [(c[0], c[1]) for c in repeat])
        self.assertEqual(pd.Series([c[1] for c in first]).value_counts().to_dict(),
                         {"E3_10C": 2, "E5_40C": 1})
        self.assertEqual(len({c[0] for c in first}), len(first))

    def test_action_above_measured_support_uses_legacy_anchor_mixture(self):
        observations = pd.DataFrame([
            {"cell": "low", "group": "E3_10C", "dod_action": 0.15,
             "soh_from": 1.0, "soh_to": 0.97, "delta_soh": 0.03,
             "elapsed_days": 7},
            {"cell": "high", "group": "E5_10C", "dod_action": 1.0,
             "soh_from": 1.0, "soh_to": 0.88, "delta_soh": 0.12,
             "elapsed_days": 7},
        ])
        observed = build_transitions(
            observations,
            n_states=5,
            actions=np.array([0.0, 0.15, 1.0]),
            group_to_action={"E3_10C": 0.15, "E5_10C": 1.0},
        )
        result = isotonic_action_transitions(observed)

        expected_actions = np.array([0.0, 0.15, *np.arange(0.2, 1.01, 0.1)])
        np.testing.assert_allclose(ACTIONS, expected_actions)
        action_index = int(np.flatnonzero(np.isclose(result["actions"], 0.2))[0])
        row = result["P"][0, action_index]
        self.assertAlmostEqual(float(row @ result["grid"]), 0.03 + 0.05 / 0.85 * 0.09)
        self.assertAlmostEqual(float(row.sum()), 1.0)
        self.assertEqual(
            result["coverage"].query("state == 0 and dod == 0.2").iloc[0]["status"],
            "isotonic_interpolated",
        )
        mask = ((result["sample_states"] == 0) &
                (result["sample_actions"] == action_index))
        self.assertAlmostEqual(result["sample_weights"][mask].sum(), 1.0)

    def test_isotonic_actions_correct_inverted_endpoint_damage(self):
        observations = pd.DataFrame([
            {"cell": "low", "group": "E3_10C", "dod_action": 0.15,
             "soh_from": 1.0, "soh_to": 0.98, "delta_soh": 0.02,
             "elapsed_days": 7},
            {"cell": "high", "group": "E5_10C", "dod_action": 1.0,
             "soh_from": 1.0, "soh_to": 0.995, "delta_soh": 0.005,
             "elapsed_days": 7},
        ])
        observed = build_transitions(
            observations,
            n_states=5,
            actions=np.array([0.0, 0.15, 1.0]),
            group_to_action={"E3_10C": 0.15, "E5_10C": 1.0},
        )
        actions = np.array([0.0, 0.15, 0.5, 1.0])
        result = isotonic_action_transitions(observed, actions=actions)

        self.assertGreater(result["isotonic_max_adjustment"], 0)
        np.testing.assert_allclose(result["P"][result["valid"]].sum(axis=1), 1.0)
        expected_damage = result["P"][0, 1:] @ result["grid"]
        np.testing.assert_allclose(expected_damage, expected_damage[0])
        self.assertTrue(np.all(np.diff(expected_damage) >= -1e-12))

        interpolated = result["coverage"].query(
            "state == 0 and dod == 0.5").iloc[0]
        self.assertEqual(interpolated["status"], "isotonic_interpolated")
        self.assertEqual(interpolated["observations"], 0)

        mask = ((result["sample_states"] == 0) &
                (result["sample_actions"] == 2))
        self.assertAlmostEqual(result["sample_weights"][mask].sum(), 1.0)
        np.testing.assert_allclose(result["sample_paths"][mask, 0], 0.0)
        self.assertTrue(np.all(np.diff(result["sample_paths"][mask], axis=1) >= -1e-12))

    def test_synthetic_curve_noise_is_small_reproducible_and_anchor_safe(self):
        observations = pd.DataFrame([
            {"cell": "low_a", "group": "E3_10C", "dod_action": 0.15,
             "soh_from": 1.0, "soh_to": 0.98, "delta_soh": 0.02,
             "elapsed_days": 7},
            {"cell": "low_b", "group": "E3_25C", "dod_action": 0.15,
             "soh_from": 1.0, "soh_to": 0.96, "delta_soh": 0.04,
             "elapsed_days": 7},
            {"cell": "high_a", "group": "E5_10C", "dod_action": 1.0,
             "soh_from": 1.0, "soh_to": 0.90, "delta_soh": 0.10,
             "elapsed_days": 7},
            {"cell": "high_b", "group": "E5_25C", "dod_action": 1.0,
             "soh_from": 1.0, "soh_to": 0.86, "delta_soh": 0.14,
             "elapsed_days": 7},
        ])
        observed = build_transitions(
            observations,
            n_states=11,
            actions=np.array([0.0, 0.15, 1.0]),
            group_to_action={
                "E3_10C": 0.15,
                "E3_25C": 0.15,
                "E5_10C": 1.0,
                "E5_25C": 1.0,
            },
        )
        actions = np.array([0.0, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                            0.6, 0.7, 0.8, 0.9, 1.0])
        noisy = isotonic_action_transitions(
            observed, actions=actions, noise_fraction=0.15)
        repeated = isotonic_action_transitions(
            observed, actions=actions, noise_fraction=0.15)
        quiet = isotonic_action_transitions(
            observed, actions=actions, noise_fraction=0.0)

        np.testing.assert_array_equal(noisy["P"], repeated["P"])
        np.testing.assert_allclose(noisy["P"][:, 2], quiet["P"][:, 2])
        np.testing.assert_allclose(noisy["P"][:, -1], quiet["P"][:, -1])
        self.assertGreater(noisy["curve_noise_rms"], 0)
        self.assertTrue(np.any(noisy["P"][:, 1] != quiet["P"][:, 1]))
        np.testing.assert_allclose(noisy["P"][noisy["valid"]].sum(axis=1), 1.0)

        means = np.einsum(
            "iaj,j->ia", np.nan_to_num(noisy["P"]), noisy["grid"]
        )
        fully_supported = noisy["valid"].all(axis=1)
        self.assertTrue(fully_supported.any())
        self.assertTrue(np.all(np.diff(means[fully_supported], axis=1) >= -1e-12))

    def test_linear_least_squares_sets_inferred_transition_mean(self):
        observations = pd.DataFrame([
            {"cell": "low", "group": "E3_10C", "dod_action": 0.15,
             "soh_from": 1.0, "soh_to": 0.97, "delta_soh": 0.03,
             "elapsed_days": 7},
            {"cell": "high", "group": "E5_10C", "dod_action": 1.0,
             "soh_from": 1.0, "soh_to": 0.80, "delta_soh": 0.20,
             "elapsed_days": 7},
        ])
        observed = build_transitions(
            observations,
            n_states=21,
            actions=np.array([0.0, 0.15, 1.0]),
            group_to_action={"E3_10C": 0.15, "E5_10C": 1.0},
        )
        actions = np.array([0.0, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5,
                            0.6, 0.7, 0.8, 0.9, 1.0])
        result = isotonic_action_transitions(
            observed, actions=actions, noise_fraction=0.0,
            fit_method="linear_least_squares")

        action_index = int(np.flatnonzero(np.isclose(actions, 0.5))[0])
        expected_loss = (0.03 + (0.5 - 0.15) / (1.0 - 0.15) * 0.17)
        row = result["P"][0, action_index]
        self.assertAlmostEqual(float(row.sum()), 1.0)
        self.assertAlmostEqual(float(row @ result["grid"]), expected_loss, places=10)
        self.assertEqual(result["curve_fit_method"], "linear_least_squares")
        self.assertEqual(
            result["coverage"].query("state == 0 and dod == 0.5").iloc[0]["status"],
            "least_squares_inferred",
        )
        mask = ((result["sample_states"] == 0) &
                (result["sample_actions"] == action_index))
        self.assertAlmostEqual(
            float(np.average(result["sample_paths"][mask, -1],
                             weights=result["sample_weights"][mask])),
            expected_loss,
            places=10,
        )
        pair = (result["sample_states"] * len(actions) +
                result["sample_actions"])
        mass = np.bincount(
            pair, weights=result["sample_weights"],
            minlength=len(result["grid"]) * len(actions),
        ).reshape(len(result["grid"]), len(actions))
        path_total = np.bincount(
            pair,
            weights=result["sample_weights"] * result["sample_paths"][:, -1],
            minlength=len(result["grid"]) * len(actions),
        ).reshape(len(result["grid"]), len(actions))
        expected_end = result["P"] @ result["grid"]
        supported = (mass > 0) & result["valid"]
        np.testing.assert_allclose(
            path_total[supported] / mass[supported],
            expected_end[supported],
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
