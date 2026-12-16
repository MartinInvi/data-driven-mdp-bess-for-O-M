"""Cell-stratified bootstrap stability analysis for the IMPERIAL global policy."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .demand import load_daily_demand, make_demand_bank
from .imperial import (
    ACTIONS,
    CELL_CURVE_METHOD,
    CURVE_FIT_METHOD,
    CURVE_NOISE_SEED,
    D_MAX,
    IMPERIAL_FOLDER,
    N_STATES,
    OBSERVED_ACTIONS,
    PERIOD_DAYS,
    fit_action_transitions,
    load_imperial_curves,
)
from .montecarlo import build_weekly_rewards
from .transitions import build_transitions, weekly_observations
from data_driven_mdp_bess import parameters as par
from data_driven_mdp_bess.mdp import make_mdp_kernel, solve_policy_iteration
from data_driven_mdp_bess.resale import resale_value


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FOLDER = ROOT / "Output/Results/imperial_bootstrap"


def resample_curves_by_group(curves, rng):
    """Draw complete cell curves with replacement inside experiment-temperature groups."""
    groups = {}
    for curve in curves:
        groups.setdefault(curve[1], []).append(curve)

    sampled = []
    for group, members in sorted(groups.items()):
        indices = rng.integers(0, len(members), size=len(members))
        for draw, index in enumerate(indices):
            cell, curve_group, dod, efc, damage = members[int(index)]
            sampled.append((f"{cell}__boot{draw}", curve_group, dod, efc, damage))
    return sampled


def _sample_weekly_observations(curves, weekly_by_cell, rng):
    sampled_curves = resample_curves_by_group(curves, rng)
    frames = []
    for cell, group, _, _, _ in sampled_curves:
        source_cell = cell.split("__boot", maxsplit=1)[0]
        frame = weekly_by_cell[source_cell].copy()
        frame["cell"] = cell
        frame["group"] = group
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _action_columns(actions):
    return [f"p_dod_{action:g}" for action in actions]


def _policy_frequency_table(policy_draws, grid, actions):
    n_states = len(grid)
    replacement = len(actions)
    columns = _action_columns(actions) + ["p_replace"]
    frequencies = np.zeros((n_states, len(columns)), dtype=float)
    for policy in policy_draws:
        for action_index in range(len(actions)):
            frequencies[:, action_index] += policy == action_index
        frequencies[:, -1] += policy == replacement
    frequencies /= len(policy_draws)
    table = pd.DataFrame(frequencies, columns=columns)
    table.insert(0, "soh", 1 - grid)
    table.insert(0, "damage", grid)
    values = np.c_[frequencies[:, :-1], frequencies[:, -1]]
    labels = [*actions.astype(float), "replace"]
    table["modal_action"] = [str(labels[index]) for index in values.argmax(axis=1)]
    table["modal_probability"] = values.max(axis=1)
    table["operating_probability"] = 1 - table["p_replace"]
    return table


def _plot_policy_stability(table, actions, folder, resale, grid):
    probabilities = table[_action_columns(actions) + ["p_replace"]].to_numpy().T
    labels = [f"DoD {action:g}" for action in actions] + ["Replace"]
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    image = ax.imshow(
        probabilities,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[1 - grid[0], 1 - grid[-1], -0.5, len(labels) - 0.5],
        vmin=0,
        vmax=1,
        cmap="viridis",
    )
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set(xlabel="State of health (SoH)", ylabel="Global Bellman action",
           title=f"Bootstrap policy stability | Resale: {resale}")
    ax.invert_xaxis()
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Fraction of bootstrap replicates")
    fig.savefig(folder / "global_policy_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_imperial_bootstrap(replicates=200, seed=20261215,
                           output_folder=OUTPUT_FOLDER,
                           demand_scenarios=None):
    """Resample cells within strata and solve unconstrained global Bellman policies."""
    if replicates < 2:
        raise ValueError("Use at least two bootstrap replicates")
    if demand_scenarios is None:
        demand_scenarios = par.ESCENARIOS_DEMANDA

    curves, _, _, cell_summary, group_to_action = load_imperial_curves()
    observations = weekly_observations(curves, period_days=PERIOD_DAYS,
                                       d_max=D_MAX)
    weekly_by_cell = {
        cell: rows.reset_index(drop=True)
        for cell, rows in observations.groupby("cell", sort=False)
    }
    group_sizes = cell_summary.groupby("group")["cell"].nunique().to_dict()
    daily = load_daily_demand(ROOT / "Data/Raw/Demand") * par.ESCALA_DEMANDA
    bank = make_demand_bank(
        daily,
        scenarios=demand_scenarios,
        days=PERIOD_DAYS,
        seed=par.SEMILLA_DEMANDA,
    )
    grid = np.linspace(0.0, D_MAX, N_STATES)
    rng = np.random.default_rng(seed)
    policies = {curve: [] for curve in par.REVENTAS}
    replicate_rows = []

    for replicate in range(replicates):
        sampled = _sample_weekly_observations(curves, weekly_by_cell, rng)
        base = build_transitions(
            sampled,
            n_states=N_STATES,
            period_days=PERIOD_DAYS,
            actions=OBSERVED_ACTIONS,
            group_to_action=group_to_action,
            d_max=D_MAX,
        )
        transitions = fit_action_transitions(
            base,
            actions=ACTIONS,
            observed_actions=OBSERVED_ACTIONS,
            noise_fraction=0.0,
            noise_seed=seed + replicate,
            fit_method=CURVE_FIT_METHOD,
        )
        kernel = make_mdp_kernel(transitions["P"])
        base_reward = build_weekly_rewards(
            grid,
            ACTIONS,
            bank,
            par.E_NOM,
            par.P_SERV,
            par.C_PEN,
            par.C_B,
            np.zeros_like(grid),
            transitions,
        )

        for curve in par.REVENTAS:
            reward = base_reward.copy()
            reward[:, -1] += resale_value(grid, par.C_B, D_MAX, curve=curve)
            value, policy, _ = solve_policy_iteration(
                kernel, reward, par.GAMMA_SEMANA)
            policies[curve].append(policy)
            replacement_states = np.flatnonzero(policy == len(ACTIONS))
            operating = policy < len(ACTIONS)
            replicate_rows.append({
                "replicate": replicate,
                "seed": seed,
                "resale": curve,
                "value_at_new_battery_usd": float(value[0]),
                "replacement_threshold_soh": (
                    float(1 - grid[replacement_states[0]])
                    if len(replacement_states) else np.nan
                ),
                "replacement_states": int(len(replacement_states)),
                "unique_operating_dods": int(
                    len(np.unique(ACTIONS[policy[operating]]))),
                "policy_switches": int(np.count_nonzero(np.diff(policy[operating]))),
                "selected_weekly_observations": int(base["selected_observations"]),
            })

        if (replicate + 1) % 10 == 0 or replicate + 1 == replicates:
            print(f"Bootstrap {replicate + 1}/{replicates}", flush=True)

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    replicate_table = pd.DataFrame(replicate_rows)
    replicate_table.to_csv(output_folder / "replicates.csv", index=False)

    for curve, draws in policies.items():
        curve_folder = output_folder / curve
        curve_folder.mkdir(parents=True, exist_ok=True)
        policy_array = np.asarray(draws, dtype=int)
        stability = _policy_frequency_table(policy_array, grid, ACTIONS)
        stability.to_csv(
            curve_folder / "global_policy_stability.csv", index=False)
        _plot_policy_stability(stability, ACTIONS, curve_folder, curve, grid)
        curve_rows = replicate_table.loc[replicate_table["resale"] == curve]
        summary = {
            "dataset": "IMPERIAL",
            "resale": curve,
            "replicates": replicates,
            "seed": seed,
            "policy": "unconstrained Bellman optimum",
            "cell_resampling": "whole cell curves, with replacement within experiment-temperature strata",
            "cell_curve_method": CELL_CURVE_METHOD,
            "action_fit_method": CURVE_FIT_METHOD,
            "inferred_curve_noise_fraction": 0.0,
            "inferred_curve_noise_note": "disabled in bootstrap to isolate cell-resampling variability",
            "demand_scenarios": len(bank.samples),
            "stratum_cell_counts": group_sizes,
            "value_at_new_battery_quantiles_usd": {
                "q05": float(curve_rows["value_at_new_battery_usd"].quantile(0.05)),
                "median": float(curve_rows["value_at_new_battery_usd"].median()),
                "q95": float(curve_rows["value_at_new_battery_usd"].quantile(0.95)),
            },
            "replacement_threshold_soh_quantiles": {
                "q05": float(curve_rows["replacement_threshold_soh"].quantile(0.05)),
                "median": float(curve_rows["replacement_threshold_soh"].median()),
                "q95": float(curve_rows["replacement_threshold_soh"].quantile(0.95)),
            },
        }
        (curve_folder / "settings.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(
            curve_folder / "policy_draws.npz",
            policies=policy_array,
            actions=ACTIONS,
            damage_grid=grid,
        )

    return replicate_table


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--output-folder", type=Path, default=OUTPUT_FOLDER)
    args = parser.parse_args()
    run_imperial_bootstrap(args.replicates, args.seed, args.output_folder)
