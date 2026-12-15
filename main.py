"""Run the weekly BESS MDP for the resale curves selected in parameters.py."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_processing.demand import load_daily_demand, make_demand_bank
from data_processing.montecarlo import build_weekly_rewards
from data_processing.plots import plot_demand, plot_transition_views, plot_coverage
from data_processing.transitions import (
    ACTIONS,
    D_MAX,
    N_STATES,
    PERIOD_DAYS,
    build_transitions,
    load_curves,
    save_transitions,
    weekly_observations,
)
from data_driven_mdp_bess import parameters as par
from data_driven_mdp_bess.resale import resale_value
from data_driven_mdp_bess.plots import (
    plot_optimal_policy, plot_optimal_value, plot_resale,
    plot_evaluation_table, plot_policy_energy_balance, plot_expected_damage,
)
from data_driven_mdp_bess.mdp import (
    best_monotone_policy,
    evaluate_policy,
    make_mdp_kernel,
    policy_report,
    propagate_policy,
    simulate_policy_trajectory,
    solve_policy_iteration,
)


PRECOMPUTE = (
    ROOT / "Output/Precomputed" / f"isu_base_weekly_paths_n{N_STATES}"
)
RESULTS = ROOT / "Output/Results"
TRANSITION_FIGURES = ROOT / "Output/Figures/ISU/base/Transitions"
DEMAND_FIGURES = ROOT / "Output/Figures/Demand"
MDP_FIGURES = ROOT / "Output/Figures/ISU/base/MDP"


def transition_file():
    """Reuse compatible transitions; otherwise build a separate cache."""
    original = ROOT / "Output/Precomputed/isu_base/transitions.npz"
    new = PRECOMPUTE / "transitions.npz"

    required = {
        "P",
        "damage_grid",
        "actions",
        "period_days",
        "sample_states",
        "sample_actions",
        "sample_weights",
        "sample_paths",
    }

    for candidate in (original, new):
        if not candidate.is_file():
            continue

        with np.load(candidate) as stored:
            if not required.issubset(stored.files):
                continue

            compatible = (
                stored["P"].shape
                == (N_STATES, len(ACTIONS), N_STATES)
                and np.array_equal(stored["actions"], ACTIONS)
                and int(stored["period_days"]) == PERIOD_DAYS
            )

        if compatible:
            return candidate

        if candidate == new:
            raise ValueError(
                f"Incompatible transition cache: {candidate}"
            )

    print(
        "Building seven-day transitions and daily damage paths...",
        flush=True,
    )
    curves = load_curves()
    result = build_transitions(
        weekly_observations(curves),
        n_states=N_STATES,
    )
    save_transitions(result, PRECOMPUTE)
    return new


def solve_resale_case(curve, grid, actions, p, base_reward, bank,
                      transitions, transition_path, make_plots=True):
    """Solve one resale case using the same operating rewards and transitions."""
    resale = resale_value(grid, par.C_B, D_MAX, curve=curve)
    reward = base_reward.copy()
    reward[:, -1] += resale

    print(f"\nResale curve: {curve}", flush=True)
    free_value, free_policy, q_value = solve_policy_iteration(
        p, reward, par.GAMMA_SEMANA, verbose=True)
    # DoD that never rises as SoH falls: the free optimum zigzags between near-equal DoD
    policy = best_monotone_policy(p, reward, par.GAMMA_SEMANA, free_policy)
    value = evaluate_policy(p, reward, policy, par.GAMMA_SEMANA)
    loss = 100 * (free_value[0] - value[0]) / abs(free_value[0])
    print(f"Monotone policy: V(SoH=1) = {value[0]:,.2f} USD, {loss:.2f} % below the free optimum")
    report = policy_report(p, reward, policy, par.GAMMA_SEMANA, actions)
    weeks = min(260, len(bank.samples))
    expected = propagate_policy(
        p, reward, policy, grid, actions, weeks=weeks)
    trajectory = simulate_policy_trajectory(
        grid, actions, transitions, policy, bank.samples[:weeks],
        par.E_NOM, seed=par.SEMILLA_DEMANDA + 1)

    results = RESULTS / f"weekly_{curve}_n{len(grid)}"
    results.mkdir(parents=True, exist_ok=True)
    policy_dod = np.full(len(grid), np.nan)
    operating = policy < len(actions)
    policy_dod[operating] = actions[policy[operating]]

    pd.DataFrame({
        "damage": grid,
        "soh": 1 - grid,
        "resale_value_usd": resale,
        "action_index": policy,
        "optimal_dod": policy_dod,
        "replacement": ~operating,
        "value": value,
    }).to_csv(results / "policy_value.csv", index=False)
    pd.DataFrame(expected).to_csv(results / "expected_trajectory.csv", index=False)
    pd.DataFrame(trajectory).to_csv(results / "sample_trajectory.csv", index=False)
    np.savez_compressed(
        results / "solution.npz", P=p, R=reward, V=value,
        policy=policy, Q=q_value, grid=grid, actions=actions,
        free_policy=free_policy, free_value=free_value,
        resale_values=resale, resale_curve=curve)

    resale_parameters = {
        "battery_cost_usd": par.C_B,
        "d_max": D_MAX,
    }
    if curve != "linear":
        resale_parameters["plateaus_soh"] = list(
            par.MESETA[:1] if curve == "codo" else par.MESETA)
        resale_parameters["segment_loss_fractions"] = list(par.CAIDAS[curve])
    settings = {
        "period_days": PERIOD_DAYS,
        "n_states": len(grid),
        "actions": actions.tolist(),
        "transition_file": str(transition_path),
        "transition_weighting": "natural count, source projection",
        "resale": curve,
        "resale_parameters": resale_parameters,
        "energy_nominal_kwh": par.E_NOM,
        "battery_cost_usd": par.C_B,
        "price_usd_per_kwh": par.P_SERV,
        "penalty_usd_per_kwh": par.C_PEN,
        "demand_scale": par.ESCALA_DEMANDA,
        "demand_scenarios": len(bank.samples),
        "demand_seed": par.SEMILLA_DEMANDA,
        "trajectory_seed": par.SEMILLA_DEMANDA + 1,
        "gamma_week": par.GAMMA_SEMANA,
        "policy": "best monotone (DoD never rises as SoH falls)",
        "value_at_new_battery": float(value[0]),
        "free_optimum_value_at_new_battery": float(free_value[0]),
        "monotone_loss_pct": loss,
        "policy_values_at_new_battery": report,
    }
    (results / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8")
    if make_plots:
        folder = MDP_FIGURES / results.name
        label = f"Resale: {curve}, monotone DoD"
        plot_optimal_policy(grid, actions, policy, folder, label)
        plot_optimal_value(grid, value, folder, label)
        plot_resale(grid, resale, policy, actions, folder, label)
        plot_evaluation_table(report, folder, label)
        plot_policy_energy_balance(trajectory, folder, par.SEMILLA_DEMANDA + 1, label)
        plot_expected_damage(p[:, :-1, :], grid, actions, policy, folder, label)
        print(f"Saved six MDP figures to {folder}")
    first_action = f"DoD {policy_dod[0]:g}" if operating[0] else "replacement"
    print(f"V(SoH=1) = {value[0]:,.2f} USD; initial action = {first_action}")
    print(f"Saved solution and tables to {results}")
    return {"resale": curve, "value_at_new_battery_usd": float(value[0]),
            "initial_action": first_action}


def main():
    if PERIOD_DAYS != 7 or not np.isclose(D_MAX, par.D_MAX):
        raise ValueError("The transition period or EOL differs from parameters.py")
    if not np.array_equal(ACTIONS, np.asarray(par.ACCIONES_POOLS)):
        raise ValueError("Transition actions differ from ACCIONES_POOLS")
    if par.DIAS_REEMPLAZO != PERIOD_DAYS:
        raise ValueError("This MDP implements a seven-day replacement period")
    if not par.REVENTAS or len(set(par.REVENTAS)) != len(par.REVENTAS):
        raise ValueError("REVENTAS must contain at least one curve, without duplicates")
    # Validate selected curves and their configuration before loading the data.
    for curve in par.REVENTAS:
        resale_value(np.array([0.0, D_MAX]), par.C_B, D_MAX, curve=curve)

    print(f"Weekly case: {N_STATES} states, {len(ACTIONS)} DoD actions + replacement")
    if par.N_ESTADOS != N_STATES:
        print(f"Note: using {N_STATES} transition states, not N_ESTADOS={par.N_ESTADOS}.")
    if len(par.ACCIONES) != len(ACTIONS):
        print("Note: this run uses ACCIONES_POOLS, not the exploratory actions.")
    if par.PONDERACION != "conteo_natural":
        print(f"Note: PONDERACION={par.PONDERACION!r}; this kernel uses natural counts.")

    path = transition_file()
    print(f"Transitions: {path}", flush=True)
    daily = load_daily_demand(ROOT / "Data/Raw/Demand") * par.ESCALA_DEMANDA
    bank = make_demand_bank(
        daily, scenarios=par.ESCENARIOS_DEMANDA,
        days=PERIOD_DAYS, seed=par.SEMILLA_DEMANDA)
    print(f"Demand bank: {len(bank.samples)} seven-day scenarios; "
          f"mean weekly demand = {bank.mean.sum():.2f} kWh", flush=True)

    with np.load(path) as transitions:
        grid = transitions["damage_grid"].copy()
        actions = transitions["actions"].copy()
        weekly_p = transitions["P"].copy()
        p = make_mdp_kernel(weekly_p)
        # Compute the operating rewards once. With zero resale, the last
        # column contains only replacement cost and the no-service penalty.
        base_reward = build_weekly_rewards(
            grid, actions, bank, par.E_NOM, par.P_SERV, par.C_PEN,
            par.C_B, np.zeros_like(grid), transitions)
        plot_coverage(grid, actions, transitions["counts"], TRANSITION_FIGURES)
        comparison = []
        for curve in par.REVENTAS:
            comparison.append(solve_resale_case(
                curve, grid, actions, p, base_reward, bank, transitions, path))

    pd.DataFrame(comparison).to_csv(
        RESULTS / f"resale_comparison_n{N_STATES}.csv", index=False)
    plot_demand(bank.samples, DEMAND_FIGURES, par.SEMILLA_DEMANDA)
    plot_transition_views(
        weekly_p, grid, actions, TRANSITION_FIGURES, period_days=PERIOD_DAYS)


if __name__ == "__main__":
    main()
