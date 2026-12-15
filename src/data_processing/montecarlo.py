"""Expected seven-day rewards using demand Monte Carlo and transition paths."""

import numpy as np


def build_weekly_rewards(grid, actions, bank, energy_nominal,
                         price, penalty, battery_cost, resale_values,
                         transitions):
    """Return R[state, DoD or replacement] for one seven-day MDP period.

    transitions is the result of build_transitions() or the NpzFile
    obtained with np.load("transitions.npz"). Each projected weekly damage
    path has the same weight it received when constructing the kernel P.
    Demand is independent of the degradation path under this model.
    """
    grid = np.asarray(grid, dtype=float)
    actions = np.asarray(actions, dtype=float)
    resale_values = np.asarray(resale_values, dtype=float)

    if (grid.ndim != 1 or actions.ndim != 1 or
            len(grid) < 2 or len(actions) < 1 or
            not np.isclose(actions[0], 0) or
            np.any(actions[1:] <= 0) or
            np.any(np.diff(grid) <= 0)):
        raise ValueError(
            "Expected an increasing damage grid and actions starting with DoD 0"
        )
    if (not np.all(np.isfinite(grid)) or
            not np.all(np.isfinite(actions)) or
            not np.all(np.isfinite(resale_values)) or
            not np.all(np.isfinite(
                [energy_nominal, price, penalty, battery_cost]
            )) or
            energy_nominal <= 0 or price < 0 or penalty < 0):
        raise ValueError("Invalid physical or economic inputs")
    if bank.samples.ndim != 2 or bank.samples.shape[1] != 7:
        raise ValueError("Expected seven demand days")
    if resale_values.shape != grid.shape:
        raise ValueError("Expected one resale value per state")

    if ("damage_grid" in transitions and
            not np.array_equal(
                np.asarray(transitions["damage_grid"]), grid
            )):
        raise ValueError("Reward grid does not match the transition grid")
    if ("grid" in transitions and
            not np.array_equal(
                np.asarray(transitions["grid"]), grid
            )):
        raise ValueError("Reward grid does not match the transition grid")
    if ("actions" in transitions and
            not np.array_equal(
                np.asarray(transitions["actions"]), actions
            )):
        raise ValueError("Reward actions do not match the transition actions")
    if ("period_days" in transitions and
            int(transitions["period_days"]) != 7):
        raise ValueError("Transition paths must cover seven days")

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

    n_samples = len(states)
    if (n_samples == 0 or
            action_indices.shape != (n_samples,) or
            weights.shape != (n_samples,) or
            paths.shape != (n_samples, 8) or
            np.any(states < 0) or
            np.any(states >= len(grid)) or
            np.any(action_indices <= 0) or
            np.any(action_indices >= len(actions)) or
            not np.all(np.isfinite(weights)) or
            np.any(weights <= 0) or
            not np.all(np.isfinite(paths)) or
            not np.allclose(paths[:, 0], grid[states]) or
            np.any(np.diff(paths, axis=1) < -1e-10) or
            np.any(paths > grid[-1] + 1e-10)):
        raise ValueError("Invalid projected weekly transition paths")

    # Cada trayectoria entrega una recompensa semanal. El banco de demanda
    # ya permite calcular E[min(D_k, C_k)] sin volver a sortear escenarios.
    path_rewards = np.zeros(n_samples, dtype=float)

    for day in range(7):
        capacity = (
            energy_nominal
            * (1 - paths[:, day])
            * actions[action_indices]
        )

        # Si llegó a EOL antes de este día, no puede entregar energía.
        capacity = np.where(
            paths[:, day] >= grid[-1] - 1e-10,
            0.0,
            capacity,
        )

        served = bank.expected_served(capacity, day)
        path_rewards += (
            price * served
            - penalty * (bank.mean[day] - served)
        )

    # Promedio de trayectorias condicionado a estado y acción, usando
    # exactamente los pesos de proyección usados para construir P.
    n_pairs = len(grid) * len(actions)
    pair = states * len(actions) + action_indices

    mass = np.bincount(
        pair, weights=weights, minlength=n_pairs
    )
    weighted_reward = np.bincount(
        pair,
        weights=weights * path_rewards,
        minlength=n_pairs,
    )

    operating = np.full(n_pairs, -np.inf, dtype=float)
    np.divide(
        weighted_reward,
        mass,
        out=operating,
        where=mass > 0,
    )
    operating = operating.reshape(len(grid), len(actions))

    # DoD 0: no servicio y no degradación.
    operating[:, 0] = -penalty * bank.mean.sum()

    # En EOL no se permiten acciones positivas de operación.
    operating[-1, 1:] = -np.inf

    reward = np.empty(
        (len(grid), len(actions) + 1),
        dtype=float,
    )
    reward[:, :-1] = operating

    # Reemplazo: una semana sin servicio.
    reward[:, -1] = (
        resale_values
        - battery_cost
        - penalty * bank.mean.sum()
    )
    return reward