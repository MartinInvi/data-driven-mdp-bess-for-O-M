"""Weighted transition histograms for the ISU base observations."""

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "Data/Processed/ISU/base/increments.csv"
OUTPUT_FOLDER = ROOT / "Output/Precomputed/isu_base"
FIGURES_FOLDER = ROOT / "Output/Figures/ISU/base/Transitions"
N_STATES = 100
D_MAX = 0.20
PERIOD_DAYS = 7
ACTIONS = np.array([0.0, 0.25, 0.45, 0.65, 1.0])
GROUPS = {0.25: (1, 6, 18), 0.45: (2, 7, 10),
          0.65: (3, 8, 19), 1.0: (16, 9, 11)}


def node_weights(value, grid):
    """Return the two neighboring nodes and their linear interpolation weights."""
    if value <= grid[0]:
        return [(0, 1.0)]
    if value >= grid[-1]:
        return [(len(grid) - 1, 1.0)]
    right = int(np.searchsorted(grid, value, side="left"))
    if np.isclose(value, grid[right], atol=1e-12, rtol=0):
        return [(right, 1.0)]
    left = right - 1
    if np.isclose(value, grid[left], atol=1e-12, rtol=0):
        return [(left, 1.0)]
    weight_right = (value - grid[left]) / (grid[right] - grid[left])
    return [(left, 1 - weight_right), (right, weight_right)]


def build_transitions(increments, n_states=N_STATES, period_days=PERIOD_DAYS):
    """Project observed starting damage onto nodes and accumulate loss samples.

    An observation contributes to both neighboring starting nodes. At each
    node, apply its individual loss and split the destination between neighbors.
    This preserves the loss mean (until EOL clipping) without backward moves.

    Every observation has equal weight before interpolation: no averaging of
    cells, no isotonic fit, and no filling of unsupported state-action rows.
    Seven-day losses assume linear scaling from the observed test interval.
    """
    if n_states < 2 or period_days <= 0:
        raise ValueError("At least two states and a positive period are required")
    grid = np.linspace(0, D_MAX, n_states)
    counts = np.zeros((n_states, len(ACTIONS), n_states))
    observations = np.zeros((n_states, len(ACTIONS)), dtype=int)
    cells = [[set() for _ in ACTIONS] for _ in grid]
    mapping = {group: dod for dod, groups in GROUPS.items() for group in groups}

    selected = increments.loc[increments["group"].isin(mapping)].copy()
    selected["action"] = selected["group"].map(mapping)
    if not np.allclose(selected["dod_action"], selected["action"]):
        raise ValueError("Observed actions do not match the ISU base groups")
    columns = ["soh_from", "soh_to", "delta_soh", "elapsed_days"]
    if (not np.isfinite(selected[columns].to_numpy()).all() or
            (selected["delta_soh"] < 0).any() or
            (selected["elapsed_days"] <= 0).any()):
        raise ValueError("Invalid loss or time interval in the base observations")
    if not np.allclose(selected["delta_soh"], selected["soh_from"] - selected["soh_to"]):
        raise ValueError("Observed SoH and loss are inconsistent")
    selected["damage"] = 1 - selected["soh_from"]
    selected = selected.loc[(selected["damage"] >= 0) &
                            (selected["damage"] < D_MAX - 1e-12)].copy()
    if selected.empty:
        raise ValueError("No ISU base observations inside the operating damage range")
    selected["loss"] = selected["delta_soh"] * period_days / selected["elapsed_days"]

    for row in selected.itertuples(index=False):
        action = int(np.flatnonzero(np.isclose(ACTIONS, row.action))[0])
        for state, source_weight in node_weights(row.damage, grid):
            if source_weight <= 0:
                continue
            observations[state, action] += 1
            cells[state][action].add(row.cell)
            destination = min(grid[state] + row.loss, D_MAX)
            for next_state, destination_weight in node_weights(destination, grid):
                counts[state, action, next_state] += source_weight * destination_weight

    mass = counts.sum(axis=2)
    supported = mass > 0
    # NaN means no observations, not zero probability or a self-transition.
    probabilities = np.full_like(counts, np.nan)
    probabilities[supported] = counts[supported] / mass[supported, None]
    # Model assumptions, kept separate from the empirical counts.
    probabilities[:, 0, :] = np.eye(n_states)  # DoD = 0: no damage
    probabilities[-1, :, :] = 0
    probabilities[-1, :, -1] = 1  # EOL is absorbing until replacement is added
    valid = supported.copy()
    valid[:, 0] = True
    valid[-1, :] = True

    coverage = []
    for state, damage in enumerate(grid):
        for action, dod in enumerate(ACTIONS):
            if state == n_states - 1:
                status = "absorbing_eol"
            elif dod == 0:
                status = "assumed_idle"
            else:
                status = "empirical" if supported[state, action] else "missing"
            coverage.append({"state": state, "damage": damage, "soh": 1 - damage,
                             "action_index": action, "dod": dod,
                             "observations": observations[state, action],
                             "cells": len(cells[state][action]),
                             "histogram_weight": mass[state, action], "status": status})
    return {"P": probabilities, "counts": counts, "grid": grid,
            "actions": ACTIONS.copy(), "valid": valid,
            "empirical_support": supported, "coverage": pd.DataFrame(coverage),
            "selected_observations": len(selected)}


def save_transitions(result, folder, period_days=PERIOD_DAYS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "transitions.npz", P=result["P"],
                        counts=result["counts"], damage_grid=result["grid"],
                        actions=result["actions"], valid=result["valid"],
                        empirical_support=result["empirical_support"],
                        period_days=period_days)
    result["coverage"].to_csv(folder / "coverage.csv", index=False)
    states, actions, destinations = np.where(np.nan_to_num(result["P"], nan=0) > 0)
    table = pd.DataFrame({
        "state": states, "damage": result["grid"][states],
        "dod": result["actions"][actions], "next_state": destinations,
        "next_damage": result["grid"][destinations],
        "histogram_weight": result["counts"][states, actions, destinations],
        "probability": result["P"][states, actions, destinations],
    })
    table.to_csv(folder / "transitions.csv", index=False)
    settings = {"case": "isu_base", "input": str(INPUT_FILE.relative_to(ROOT)),
                "n_states": len(result["grid"]), "d_max": D_MAX,
                "actions": result["actions"].tolist(), "period_days": period_days,
                "groups_by_nominal_dod": GROUPS,
                "selected_observations": result["selected_observations"],
                "tensor_axes": ["state", "action", "next_state"],
                "projection": "linear source weights; apply each loss at the source node; linear destination weights",
                "sample_weighting": "equal observations, split by interpolation weights",
                "time_scaling": "linear loss scaling by cumulative test days, including RPT",
                "outside_starting_damage_range": "excluded, not clipped",
                "destination_above_d_max": "clipped to absorbing EOL node",
                "missing_rows": "NaN; see valid mask and coverage.csv",
                "assumed_rows": "identity for DoD=0; absorbing EOL; no replacement action"}
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


def main():
    if __package__:
        from .plots import plot_transition_views
    else:
        from plots import plot_transition_views

    increments = pd.read_csv(INPUT_FILE)
    result = build_transitions(increments)
    save_transitions(result, OUTPUT_FOLDER)
    missing = int((result["coverage"]["status"] == "missing").sum())
    print(f"ISU base: {result['selected_observations']} observations used")
    print(f"Tensor shape (state, action, next state): {result['P'].shape}")
    print(f"Missing state-action rows: {missing}; stored as NaN, not filled")
    print(f"Saved {OUTPUT_FOLDER}")
    paths = plot_transition_views(result["P"], result["grid"], result["actions"],
                                  FIGURES_FOLDER, period_days=PERIOD_DAYS)
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
