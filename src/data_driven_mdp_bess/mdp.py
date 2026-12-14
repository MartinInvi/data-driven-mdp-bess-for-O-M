"""Monthly rewards, replacement, Bellman solution, and policy propagation."""

from __future__ import annotations

import numpy as np

from .degradation import CellCurve
from .montecarlo import block_capacities

def resale_value(d: np.ndarray | float, battery_cost: float, d_max: float) -> np.ndarray:
    if battery_cost <= 0 or not 0 < d_max < 1:
        raise ValueError("Invalid battery cost or end-of-life damage")
    return battery_cost * (1.0 - np.clip(np.asarray(d), 0, d_max) / d_max)



def make_mdp_kernel(monthly: np.ndarray) -> np.ndarray:
    actions, n, n2 = monthly.shape
    if n != n2:
        raise ValueError("Monthly kernel must be square")
    p = np.empty((n, actions + 1, n), dtype=float)
    p[:, :actions, :] = monthly.transpose(1, 0, 2)
    p[:, actions, :] = 0.0
    p[:, actions, 0] = 1.0
    return p

def evaluate_policy(p: np.ndarray, reward: np.ndarray,
                    policy: np.ndarray, gamma: float) -> np.ndarray:
    n = len(policy)
    if not 0 < gamma < 1:
        raise ValueError("Gamma must lie in (0, 1)")
    selected_p = p[np.arange(n), policy]
    selected_r = reward[np.arange(n), policy]
    if not np.all(np.isfinite(selected_r)):
        raise ValueError("Policy selects an infeasible action")
    return np.linalg.solve(np.eye(n) - gamma * selected_p, selected_r)


def solve_policy_iteration(p: np.ndarray, reward: np.ndarray,
                           gamma: float, max_iter: int = 100,
                           verbose: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = p.shape[0]
    policy = np.argmax(reward, axis=1)
    for iteration in range(1, max_iter + 1):
        value = evaluate_policy(p, reward, policy, gamma)
        q_value = reward + gamma * np.einsum("iaj,j->ia", p, value)
        improved = np.argmax(q_value, axis=1)
        if verbose:
            residual = float(np.max(np.abs(np.max(q_value, axis=1) - value)))
            changes = int(np.sum(improved != policy))
            print(f"Policy iteration {iteration}: V(SoH=1)={value[0]:,.2f}, "
                  f"action changes={changes}, Bellman residual={residual:.3g}", flush=True)
        if np.array_equal(improved, policy):
            return value, policy, q_value
        policy = improved
    raise RuntimeError("Policy iteration did not converge")



def solve_demand_informed(p: np.ndarray, scenario_rewards: np.ndarray,
                          gamma: float, max_iter: int = 100,
                          verbose: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """Optimal monthly action after observing the month's demand scenario."""
    scenarios, n, actions = scenario_rewards.shape
    if scenarios < 1 or p.shape != (n, actions, n) or not 0 < gamma < 1:
        raise ValueError("Invalid demand-informed MDP dimensions or discount")
    choices = np.argmax(scenario_rewards, axis=2)
    for iteration in range(1, max_iter + 1):
        frequencies = np.stack([(choices == a).mean(axis=0)
                                for a in range(actions)], axis=1)
        mean_transition = np.einsum("ia,iaj->ij", frequencies, p)
        selected = np.take_along_axis(scenario_rewards, choices[:, :, None],
                                      axis=2)[:, :, 0]
        mean_reward = selected.mean(axis=0)
        value = np.linalg.solve(np.eye(n) - gamma * mean_transition, mean_reward)
        continuation = gamma * np.einsum("iaj,j->ia", p, value)
        improved = np.argmax(scenario_rewards + continuation[None, :, :], axis=2)
        residual = float(np.max(np.abs(
            np.max(scenario_rewards + continuation[None, :, :], axis=2).mean(axis=0)
            - value)))
        if verbose:
            changes = int(np.count_nonzero(improved != choices))
            print(f"Demand-informed iteration {iteration}: V(SoH=1)={value[0]:,.2f}, "
                  f"action changes={changes}, Bellman residual={residual:.3g}",
                  flush=True)
        if np.array_equal(improved, choices):
            return value, choices, residual
        choices = improved
    raise RuntimeError("Demand-informed policy iteration did not converge")




def policy_report(p: np.ndarray, reward: np.ndarray, optimal: np.ndarray,
                  gamma: float, actions: tuple[float, ...]) -> dict[str, float]:
    n = p.shape[0]
    result = {"optimal": float(evaluate_policy(p, reward, optimal, gamma)[0])}
    for a, dod in enumerate(actions):
        fixed = np.full(n, a, dtype=int)
        fixed[-1] = len(actions)  # replace at EOL
        result[f"fixed_{dod:g}"] = float(evaluate_policy(p, reward, fixed, gamma)[0])
    return result



def propagate_policy(p: np.ndarray, reward: np.ndarray, policy: np.ndarray,
                     grid: np.ndarray, actions: tuple[float, ...],
                     months: int = 300) -> dict[str, np.ndarray]:
    """Exact state-distribution propagation; no degradation Monte Carlo."""
    distribution = np.zeros(len(grid))
    distribution[0] = 1.0
    soh, replace, mean_dod, payoff = [], [], [], []
    chosen_p = p[np.arange(len(grid)), policy]
    chosen_r = reward[np.arange(len(grid)), policy]
    action_value = np.array([*actions, 0.0])[policy]
    for _ in range(months):
        soh.append(float(distribution @ (1.0 - grid)))
        replace.append(float(distribution @ (policy == len(actions))))
        mean_dod.append(float(distribution @ action_value))
        payoff.append(float(distribution @ chosen_r))
        distribution = distribution @ chosen_p
    return {k: np.asarray(v) for k, v in
            {"soh": soh, "replacement_probability": replace,
             "mean_dod": mean_dod, "expected_reward": payoff}.items()}

def simulate_policy_trajectory(
    grid: np.ndarray, actions: tuple[float, ...],
    kernels: dict, policy: np.ndarray,
    demands: np.ndarray, energy_nominal: float, seed: int,
    curves: list[CellCurve], groups: dict,
) -> dict[str, np.ndarray]:
    """Draw block states; report cell-averaged daily energy conditional on each state."""
    grid = np.asarray(grid, dtype=float)
    demands = np.asarray(demands, dtype=float)
    n_months = len(demands)
    n_states = len(grid)
    if (demands.shape != (n_months, 30) or n_months == 0 or
            np.any(~np.isfinite(demands)) or np.any(demands < 0) or
            energy_nominal <= 0 or policy.shape != (n_states,) or
            any(kernels[key].shape != (len(actions), n_states, n_states)
                for key in ("seven", "two", "month"))):
        raise ValueError("Invalid trajectory inputs")
    if np.any((policy < 0) | (policy > len(actions))):
        raise ValueError("Invalid policy action")
    if any(np.any(kernels[key] < -1e-12) or
           not np.allclose(kernels[key].sum(axis=2), 1.0)
           for key in ("seven", "two", "month")):
        raise ValueError("Invalid monthly transition probabilities")
    from .transitions import compose_month
    if not np.allclose(compose_month(kernels["seven"], kernels["two"]),
                       kernels["month"], atol=1e-10):
        raise ValueError("Monthly kernel is not the composition of block kernels")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9187]))
    result = {key: np.zeros(n_months, dtype=float) for key in
              ("soh_start", "soh_end", "dod", "demand", "discharged",
               "served", "deficit", "surplus", "monthly_net_deficit",
               "monthly_excess")}
    result["replacement"] = np.zeros(n_months, dtype=bool)
    result["state_index"] = np.zeros(n_months, dtype=int)
    result["next_state_index"] = np.zeros(n_months, dtype=int)
    state = 0
    capacity_cache = {}
    for month in range(n_months):
        start_state = state
        action_index = int(policy[state])
        result["state_index"][month] = state
        result["soh_start"][month] = 1 - grid[state]
        result["demand"][month] = float(demands[month].sum())
        if action_index == len(actions):
            result["replacement"][month] = True
            state = 0
        elif actions[action_index] == 0:
            state = start_state
        else:
            action = float(actions[action_index])
            result["dod"][month] = action
            if action_index not in capacity_cache:
                capacity_cache[action_index] = block_capacities(
                    curves, grid, action, groups, 7, energy_nominal)
            capacities, weights = capacity_cache[action_index]
            for block in range(5):
                days = 7 if block < 4 else 2
                offset = 7 * block
                daily_capacity = capacities[:days, state, :]
                daily_demand = demands[month, offset:offset + days]
                result["discharged"][month] += float(
                    (daily_capacity @ weights).sum())
                result["served"][month] += float((np.minimum(
                    daily_demand[:, None], daily_capacity) @ weights).sum())
                kernel = kernels["seven"] if block < 4 else kernels["two"]
                state = int(rng.choice(n_states, p=kernel[action_index, state]))
        result["next_state_index"][month] = state
        result["soh_end"][month] = 1 - grid[state]
        result["deficit"][month] = result["demand"][month] - result["served"][month]
        result["surplus"][month] = (result["discharged"][month] -
                                    result["served"][month])
        result["monthly_net_deficit"][month] = max(
            result["demand"][month] - result["discharged"][month], 0.0)
        result["monthly_excess"][month] = max(
            result["discharged"][month] - result["demand"][month], 0.0)
    if (np.min(result["deficit"]) < -1e-8 or np.min(result["surplus"]) < -1e-8 or
            not np.allclose(result["demand"], result["served"] + result["deficit"]) or
            not np.allclose(result["discharged"], result["served"] + result["surplus"]) or
            np.any((result["monthly_net_deficit"] > 1e-8) &
                   (result["monthly_excess"] > 1e-8))):
        raise AssertionError("The simulated monthly energy balances do not close")
    return result