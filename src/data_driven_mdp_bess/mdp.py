"""Weekly BESS MDP: replacement, Bellman solution, and policy trajectories."""

from __future__ import annotations

from itertools import combinations

import numpy as np


def make_mdp_kernel(weekly: np.ndarray) -> np.ndarray:
    """Append replacement to P_7[state, DoD, next_state].

    Unsupported operating rows stay NaN. Replacement occupies a full week
    and the following week starts with a new battery at state zero.
    """
    weekly = np.asarray(weekly, dtype=float)
    if weekly.ndim != 3 or weekly.shape[0] != weekly.shape[2]:
        raise ValueError("Expected P_7[state, action, next_state]")

    finite = np.isfinite(weekly).all(axis=2)
    missing = np.isnan(weekly).all(axis=2)
    if (not np.all(finite | missing) or
            np.any(weekly[finite] < -1e-12) or
            not np.allclose(weekly[finite].sum(axis=1), 1.0, atol=1e-10)):
        raise ValueError("Invalid or partly missing transition rows")

    n_states, n_actions, _ = weekly.shape
    p = np.empty((n_states, n_actions + 1, n_states), dtype=float)
    p[:, :-1, :] = weekly
    p[:, -1, :] = 0.0
    p[:, -1, 0] = 1.0
    return p


def _feasible(p: np.ndarray, reward: np.ndarray) -> np.ndarray:
    """Validate dimensions and identify actions usable by Bellman."""
    if (p.ndim != 3 or p.shape[0] != p.shape[2] or
            reward.shape != p.shape[:2] or np.isnan(reward).any()):
        raise ValueError("Invalid MDP dimensions or rewards")

    feasible = np.isfinite(reward) & np.isfinite(p).all(axis=2)
    if not np.all(feasible.any(axis=1)):
        raise ValueError("At least one state has no feasible action")

    rows = p[feasible]
    if (np.any(rows < -1e-12) or
            not np.allclose(rows.sum(axis=1), 1.0, atol=1e-10)):
        raise ValueError("A feasible transition row is not stochastic")
    return feasible


def evaluate_policy(p: np.ndarray, reward: np.ndarray,
                    policy: np.ndarray, gamma: float) -> np.ndarray:
    """Exact value of a fixed weekly policy."""
    p = np.asarray(p, dtype=float)
    reward = np.asarray(reward, dtype=float)
    policy = np.asarray(policy)
    feasible = _feasible(p, reward)
    n_states = p.shape[0]

    if (not 0 < gamma < 1 or policy.shape != (n_states,) or
            not np.issubdtype(policy.dtype, np.integer) or
            np.any(policy < 0) or np.any(policy >= p.shape[1]) or
            not np.all(feasible[np.arange(n_states), policy])):
        raise ValueError("Invalid discount or policy selects an infeasible action")

    selected_p = p[np.arange(n_states), policy]
    selected_r = reward[np.arange(n_states), policy]
    return np.linalg.solve(
        np.eye(n_states) - gamma * selected_p,
        selected_r,
    )


def solve_policy_iteration(p: np.ndarray, reward: np.ndarray,
                           gamma: float, max_iter: int = 100,
                           verbose: bool = False
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (value, optimal action indices, action values)."""
    p = np.asarray(p, dtype=float)
    reward = np.asarray(reward, dtype=float)
    feasible = _feasible(p, reward)
    if not 0 < gamma < 1 or max_iter < 1:
        raise ValueError("Invalid discount or iteration limit")

    policy = np.argmax(np.where(feasible, reward, -np.inf), axis=1)
    safe_p = np.where(feasible[:, :, None], p, 0.0)

    for iteration in range(1, max_iter + 1):
        value = evaluate_policy(p, reward, policy, gamma)
        continuation = gamma * np.einsum("iaj,j->ia", safe_p, value)
        q_value = np.where(feasible, reward + continuation, -np.inf)
        improved = np.argmax(q_value, axis=1)

        residual = float(
            np.max(np.abs(np.max(q_value, axis=1) - value))
        )
        changes = int(np.count_nonzero(improved != policy))

        if verbose:
            print(
                f"Policy iteration {iteration}: "
                f"V(SoH=1)={value[0]:,.2f}, "
                f"action changes={changes}, "
                f"Bellman residual={residual:.3g}",
                flush=True,
            )

        if changes == 0:
            return value, policy, q_value
        policy = improved

    raise RuntimeError("Policy iteration did not converge")


def _best_three_level_policy(p, reward, gamma, policy):
    """Best monotone policy using up to three DoDs from the free optimum.

    Tries every combination of up to three used DoDs and every pair of damage
    thresholds. Operating never lowers damage, so values are filled backward
    without linear solves; b(i) is the discounted chance of restarting at d=0.
    """
    n, replace = len(policy), p.shape[1] - 1
    sold = np.flatnonzero(policy == replace)
    levels = sorted(set(policy[:sold[0] if len(sold) else n]), reverse=True)
    if not levels:                                    # the free optimum replaces a new battery
        return policy.copy()
    level_sets = set()
    for size in range(1, min(3, len(levels)) + 1):
        for selected in combinations(levels, size):
            ordered = tuple(sorted(selected, reverse=True))
            level_sets.add(ordered + (ordered[-1],) * (3 - size))

    def backward(a, b, action, top):
        """a, b on [0, top) with `action`, given a, b from top on."""
        for i in range(top - 1, -1, -1):
            row, stay = p[i, action], 1 - gamma * p[i, action, i]
            a[i] = (reward[i, action] + gamma * (row[i + 1:] * a[i + 1:]).sum()) / stay
            b[i] = gamma * (row[i + 1:] * b[i + 1:]).sum() / stay

    best_policy, best_value = None, -np.inf
    for high, mid, low in sorted(level_sets, reverse=True):
        w = np.zeros(n - 1)
        for j in range(n - 1):
            w[j] = (float(j == 0) + gamma * (w[:j] * p[:j, high, j]).sum()) / (1 - gamma * p[j, high, j])
        before = np.concatenate(([0.0], np.cumsum(w * reward[:n - 1, high])))
        enter = np.triu(np.vstack((np.eye(n)[0], gamma * np.cumsum(w[:, None] * p[:n - 1, high], axis=0))))

        for cut_r in range(1, n):
            low_a, low_b = np.zeros(n), np.zeros(n)
            low_a[cut_r:], low_b[cut_r:] = reward[cut_r:, replace], gamma
            backward(low_a, low_b, low, cut_r)
            for cut_2 in range(cut_r + 1):
                a, b = low_a.copy(), low_b.copy()
                backward(a, b, mid, cut_2)
                rows = enter[:cut_2 + 1]
                values = (before[:cut_2 + 1] + (rows * a).sum(axis=1)) / (1 - (rows * b).sum(axis=1))
                cut_1 = int(np.argmax(values))
                if values[cut_1] > best_value:
                    best_value = values[cut_1]
                    best_policy = np.full(n, replace)
                    best_policy[:cut_1] = high
                    best_policy[cut_1:cut_2] = mid
                    best_policy[cut_2:cut_r] = low
    return best_policy


def _evaluate_monotone_policy_fast(p, reward, policy, gamma):
    n_states = len(policy)
    intercept = np.zeros(n_states)
    restart = np.zeros(n_states)
    for state in range(n_states - 1, -1, -1):
        row = p[state, policy[state]]
        denominator = 1 - gamma * row[state]
        intercept[state] = (
            reward[state, policy[state]]
            + gamma * (row[state + 1:] @ intercept[state + 1:])
        ) / denominator
        restart[state] = gamma * (
            (row[0] if state > 0 else 0.0)
            + row[state + 1:] @ restart[state + 1:]
        ) / denominator
    value_at_new = intercept[0] / (1 - restart[0])
    return intercept + restart * value_at_new


def best_monotone_policy(p, reward, gamma, policy):
    """Improve a monotone policy using every available DoD and a replacement cutoff.

    Dynamic programming chooses a nonincreasing DoD sequence for each candidate
    replacement threshold. Exact policy values select among those candidates and
    the existing three-level threshold search.
    """
    p = np.asarray(p, dtype=float)
    reward = np.asarray(reward, dtype=float)
    policy = np.asarray(policy, dtype=int)
    feasible = _feasible(p, reward)
    n_states, n_actions = p.shape[0], p.shape[1] - 1
    replacement = n_actions

    best = _best_three_level_policy(p, reward, gamma, policy)
    best_value = _evaluate_monotone_policy_fast(p, reward, best, gamma)
    reference_value = evaluate_policy(p, reward, policy, gamma)

    for _ in range(12):
        continuation = gamma * np.einsum("iaj,j->ia", p, reference_value)
        q_value = np.where(feasible, reward + continuation, -np.inf)
        improved = best.copy()
        improved_value = best_value

        for replace_from in range(n_states):
            candidate = np.full(n_states, replacement, dtype=int)
            if replace_from == 0:
                candidate_value = _evaluate_monotone_policy_fast(
                    p, reward, candidate, gamma)
                if candidate_value[0] > improved_value[0] + 1e-9:
                    improved, improved_value = candidate, candidate_value
                continue

            scores = np.full((replace_from, n_actions), -np.inf)
            next_action = np.full((replace_from, n_actions), -1, dtype=int)
            last = replace_from - 1
            scores[last] = np.where(feasible[last, :n_actions],
                                    q_value[last, :n_actions], -np.inf)

            for state in range(replace_from - 2, -1, -1):
                prefix = np.maximum.accumulate(scores[state + 1])
                for action in range(n_actions):
                    if not feasible[state, action] or not np.isfinite(prefix[action]):
                        continue
                    next_action[state, action] = int(
                        np.argmax(scores[state + 1, :action + 1]))
                    scores[state, action] = q_value[state, action] + prefix[action]

            if not np.isfinite(scores[0]).any():
                continue
            action = int(np.argmax(scores[0]))
            for state in range(replace_from):
                candidate[state] = action
                if state < replace_from - 1:
                    action = next_action[state, action]

            candidate_value = _evaluate_monotone_policy_fast(
                p, reward, candidate, gamma)
            if candidate_value[0] > improved_value[0] + 1e-9:
                improved, improved_value = candidate, candidate_value

        if np.array_equal(improved, best):
            break
        best, best_value = improved, improved_value
        reference_value = best_value

    return best


def policy_report(p: np.ndarray, reward: np.ndarray, optimal: np.ndarray,
                  gamma: float, actions: np.ndarray) -> dict[str, float]:
    """Value at d=0 of optimal and fixed-DoD policies.

    A fixed-DoD policy replaces when its action lacks data or it reaches EOL.
    """
    actions = np.asarray(actions, dtype=float)
    feasible = _feasible(np.asarray(p), np.asarray(reward))

    if p.shape[1] != len(actions) + 1:
        raise ValueError("Expected DoD actions followed by replacement")

    replacement = len(actions)
    if not np.all(feasible[:, replacement]):
        raise ValueError("Replacement must be available in every state")

    result = {
        "optimal": float(
            evaluate_policy(p, reward, optimal, gamma)[0]
        )
    }

    for action_index, dod in enumerate(actions):
        fixed = np.full(p.shape[0], action_index, dtype=int)
        fixed[~feasible[:, action_index]] = replacement
        fixed[-1] = replacement
        result[f"fixed_{dod:g}"] = float(
            evaluate_policy(p, reward, fixed, gamma)[0]
        )

    return result


def propagate_policy(p: np.ndarray, reward: np.ndarray, policy: np.ndarray,
                     grid: np.ndarray, actions: np.ndarray,
                     weeks: int = 300) -> dict[str, np.ndarray]:
    """Propagate the state distribution exactly; no degradation sampling."""
    p = np.asarray(p, dtype=float)
    reward = np.asarray(reward, dtype=float)
    policy = np.asarray(policy)
    grid = np.asarray(grid, dtype=float)
    actions = np.asarray(actions, dtype=float)
    feasible = _feasible(p, reward)
    n_states = len(grid)

    if (grid.shape != (p.shape[0],) or
            p.shape[1] != len(actions) + 1 or
            weeks < 1 or policy.shape != (n_states,) or
            not np.issubdtype(policy.dtype, np.integer) or
            np.any(policy < 0) or np.any(policy >= p.shape[1]) or
            not np.all(feasible[np.arange(n_states), policy])):
        raise ValueError("Invalid policy propagation inputs")

    distribution = np.zeros(n_states)
    distribution[0] = 1.0
    chosen_p = p[np.arange(n_states), policy]
    chosen_r = reward[np.arange(n_states), policy]
    action_value = np.r_[actions, 0.0][policy]

    result = {
        key: np.empty(weeks)
        for key in (
            "soh",
            "replacement_probability",
            "mean_dod",
            "expected_reward",
        )
    }

    for week in range(weeks):
        result["soh"][week] = distribution @ (1.0 - grid)
        result["replacement_probability"][week] = (
            distribution @ (policy == len(actions))
        )
        result["mean_dod"][week] = distribution @ action_value
        result["expected_reward"][week] = distribution @ chosen_r
        distribution = distribution @ chosen_p

    return result


def simulate_policy_trajectory(grid: np.ndarray, actions: np.ndarray,
                               transitions, policy: np.ndarray,
                               demands: np.ndarray, energy_nominal: float,
                               seed: int) -> dict[str, np.ndarray]:
    """Simulate one path, drawing each week from its kernel's weighted paths.

    The drawn seven-day damage path determines both daily delivery capacity
    and the destination state. Demands has shape (weeks, 7).
    """
    from data_processing.transitions import node_weights

    grid = np.asarray(grid, dtype=float)
    actions = np.asarray(actions, dtype=float)
    policy = np.asarray(policy)
    demands = np.asarray(demands, dtype=float)
    n_weeks = len(demands)

    if (demands.shape != (n_weeks, 7) or n_weeks == 0 or
            not np.all(np.isfinite(demands)) or
            np.any(demands < 0) or
            energy_nominal <= 0 or
            policy.shape != (len(grid),) or
            not np.issubdtype(policy.dtype, np.integer) or
            np.any(policy < 0) or np.any(policy > len(actions))):
        raise ValueError("Invalid weekly trajectory inputs")

    states = np.asarray(transitions["sample_states"], dtype=int)
    action_indices = np.asarray(
        transitions["sample_actions"], dtype=int
    )
    weights = np.asarray(
        transitions["sample_weights"], dtype=float
    )
    paths = np.asarray(
        transitions["sample_paths"], dtype=float
    )

    if (paths.shape != (len(states), 8) or
            weights.shape != states.shape or
            action_indices.shape != states.shape):
        raise ValueError("Invalid saved transition paths")

    rng = np.random.default_rng(seed)
    result = {
        key: np.zeros(n_weeks, dtype=float)
        for key in (
            "soh_start",
            "soh_end",
            "dod",
            "demand",
            "discharged",
            "served",
            "deficit",
            "surplus",
            "weekly_net_deficit",
            "weekly_excess",
        )
    }
    result["replacement"] = np.zeros(n_weeks, dtype=bool)
    result["state_index"] = np.zeros(n_weeks, dtype=int)
    result["next_state_index"] = np.zeros(n_weeks, dtype=int)

    cache = {}
    state = 0

    for week in range(n_weeks):
        action_index = int(policy[state])
        result["state_index"][week] = state
        result["soh_start"][week] = 1 - grid[state]
        result["demand"][week] = demands[week].sum()

        if action_index == len(actions):
            result["replacement"][week] = True
            state = 0

        elif actions[action_index] != 0:
            key = (state, action_index)

            if key not in cache:
                indices = np.flatnonzero(
                    (states == state) &
                    (action_indices == action_index)
                )
                if not len(indices):
                    raise ValueError(
                        f"No transition paths for state/action {key}"
                    )
                path_weights = weights[indices]
                cache[key] = (
                    indices,
                    path_weights / path_weights.sum(),
                )

            indices, probabilities = cache[key]
            path = paths[
                rng.choice(indices, p=probabilities)
            ]

            if not np.isclose(path[0], grid[state]):
                raise ValueError(
                    "Transition path starts at the wrong state"
                )

            capacity = (
                energy_nominal
                * (1 - path[:-1])
                * actions[action_index]
            )
            capacity[path[:-1] >= grid[-1] - 1e-10] = 0.0

            result["dod"][week] = actions[action_index]
            result["discharged"][week] = capacity.sum()
            result["served"][week] = np.minimum(
                demands[week], capacity
            ).sum()

            destination = node_weights(
                float(path[-1]), grid
            )
            state = int(rng.choice(
                [node for node, _ in destination],
                p=[weight for _, weight in destination],
            ))

        result["next_state_index"][week] = state
        result["soh_end"][week] = 1 - grid[state]
        result["deficit"][week] = (
            result["demand"][week]
            - result["served"][week]
        )
        result["surplus"][week] = (
            result["discharged"][week]
            - result["served"][week]
        )
        result["weekly_net_deficit"][week] = max(
            result["demand"][week]
            - result["discharged"][week],
            0.0,
        )
        result["weekly_excess"][week] = max(
            result["discharged"][week]
            - result["demand"][week],
            0.0,
        )

    if (not np.allclose(
            result["demand"],
            result["served"] + result["deficit"],
        ) or not np.allclose(
            result["discharged"],
            result["served"] + result["surplus"],
        ) or np.any(
            (result["weekly_net_deficit"] > 1e-8) &
            (result["weekly_excess"] > 1e-8)
        )):
        raise AssertionError(
            "The weekly energy balances do not close"
        )

    return result
