from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_driven_mdp_bess.mdp import (
    _evaluate_monotone_policy_fast,
    best_monotone_policy,
    evaluate_policy,
)
from data_processing.imperial_policy import best_upward_monotone_policy


class MonotonePolicyTests(unittest.TestCase):
    def test_search_accepts_more_than_three_free_action_levels(self):
        n_states = 5
        n_actions = 4
        replacement = n_actions
        p = np.zeros((n_states, n_actions + 1, n_states))
        for state in range(n_states - 1):
            next_state = min(state + 1, n_states - 1)
            p[state, :n_actions, state] = 0.5
            p[state, :n_actions, next_state] += 0.5
        p[-1, :, -1] = 1.0
        p[:, replacement, 0] = 1.0
        p[-1, replacement, -1] = 0.0

        reward = np.zeros((n_states, n_actions + 1))
        reward[:4, :n_actions] = np.array([
            [0.0, 0.2, 0.4, 1.2],
            [0.0, 0.5, 1.3, 0.5],
            [1.2, 0.5, 0.1, 0.0],
            [1.4, 0.4, 0.1, 0.0],
        ])
        reward[-1, :n_actions] = -np.inf
        reward[:, replacement] = -10.0
        reward[-1, replacement] = 0.1
        free_policy = np.array([3, 2, 1, 0, replacement])

        policy = best_monotone_policy(p, reward, 0.9, free_policy)

        self.assertEqual(policy.shape, (n_states,))
        self.assertTrue(np.all((policy >= 0) & (policy <= replacement)))
        self.assertEqual(policy[-1], replacement)
        sold = np.flatnonzero(policy == replacement)
        operating = policy[:sold[0]] if len(sold) else policy
        self.assertTrue(np.all(np.diff(operating) <= 0))
        self.assertGreaterEqual(len(np.unique(operating)), 3)
        np.testing.assert_allclose(
            _evaluate_monotone_policy_fast(p, reward, policy, 0.9),
            evaluate_policy(p, reward, policy, 0.9),
        )

    def test_imperial_policy_steps_up_with_damage_and_replaces_at_tail(self):
        n_states = 6
        n_actions = 4
        replacement = n_actions
        p = np.zeros((n_states, n_actions + 1, n_states))
        for state in range(n_states - 1):
            for action in range(n_actions):
                p[state, action, state] = 0.5
                p[state, action, state + 1] = 0.5
        p[-1, :, -1] = 1.0
        p[:, replacement, 0] = 1.0
        p[-1, replacement, -1] = 0.0

        reward = np.zeros((n_states, n_actions + 1))
        reward[:, :n_actions] = np.array([
            [0.0, 3.0, 1.0, 0.0],
            [0.0, 2.0, 3.0, 1.0],
            [0.0, 1.0, 2.0, 4.0],
            [0.0, 1.0, 2.0, 4.0],
            [0.0, 1.0, 2.0, 4.0],
            [-np.inf, -np.inf, -np.inf, -np.inf],
        ])
        reward[:, replacement] = -2.0
        reward[-1, replacement] = 0.0
        global_policy = np.array([1, 0, 2, 1, 3, replacement])

        policy = best_upward_monotone_policy(p, reward, 0.9, global_policy)

        replaced = np.flatnonzero(policy == replacement)
        self.assertTrue(len(replaced))
        self.assertTrue(np.all(policy[replaced[0]:] == replacement))
        self.assertTrue(np.all(np.diff(policy[:replaced[0]]) >= 0))
        self.assertLessEqual(policy[0], policy[replaced[0] - 1])


if __name__ == "__main__":
    unittest.main()
