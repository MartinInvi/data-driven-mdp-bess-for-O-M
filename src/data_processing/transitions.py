"""Weekly transition histograms from simulated cell trajectories.

Each cell is run as the BESS would use it: from new to D_MAX, one cycle per day of depth DoD
on the capacity left, so a day adds DoD x (1 - d) equivalent full cycles (EFC) and the damage
is read on the cell's measured curve against EFC. Every period of that series is one
observation for build_transitions, all with the same weight before source-node projection.
The same projected daily paths are saved for the weekly reward calculation.
"""

from pathlib import Path
from zipfile import ZipFile
import json
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ISU_FOLDER = ROOT / "Data/Raw/Degradation/ISU"  # RPT_json.zip and Cycling_json.zip
OUTPUT_FOLDER = ROOT / "Output/Precomputed/isu_base"
FIGURES_FOLDER = ROOT / "Output/Figures/ISU/base/Transitions"
N_STATES = 100
D_MAX = 0.20
PERIOD_DAYS = 7
ACTIONS = np.array([0.0, 0.25, 0.45, 0.65, 1.0])
GROUPS = {0.25: (1, 6, 18), 0.45: (2, 7, 10),
          0.65: (3, 8, 19), 1.0: (16, 9, 11)}
RPT_REFERENCE = 1  # damage and EFC are measured from the second RPT


def timestamp(text):
    """Seconds since 1970; NaN for an empty entry."""
    if not isinstance(text, str) or text == "[]":
        return np.nan
    try:
        return float(np.datetime64(text.replace(" ", "T"), "s").astype("int64"))
    except ValueError:
        return np.nan


def members(archive):
    """One JSON file per cell; version 2.0 replaces 1.0 (later in sorted order)."""
    return {Path(m).stem: m for m in sorted(archive.namelist())
            if m.endswith(".json") and re.fullmatch(r"G\d+C\d+", Path(m).stem)}


def fields(archive, member, names):
    """Only the requested fields of a doubly encoded JSON (the voltage curves are large)."""
    text = json.loads(archive.read(member))
    decoder = json.JSONDecoder()
    return {n: decoder.raw_decode(text, re.search(f'"{re.escape(n)}"\\s*:\\s*', text).end())[0]
            for n in names}


def monotone(y):
    """Nondecreasing least-squares fit (pool adjacent violators), anchored at 0 in the first point.

    Apparent recoveries are averaged with their neighbours instead of being discarded.
    """
    blocks = []  # [weighted sum, weight, points]
    for i, value in enumerate(y):
        weight = 1e12 if i == 0 else 1.0
        blocks.append([value * weight, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, weight, points = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += weight
            blocks[-1][2] += points
    fit = np.concatenate([np.full(points, total / weight) for total, weight, points in blocks])
    fit[0] = 0.0
    return np.maximum(fit, 0.0)


def efc_curve(rpt, cycling):
    """(EFC, damage) from the reference RPT to the first RPT with damage >= D_MAX, or None.

    EFC = capacity discharged in cycling since the reference RPT over its C/5 capacity.
    """
    q, times, k = rpt["capacity_discharge_C_5"], rpt["start_stop_time"], RPT_REFERENCE
    if k >= len(q) or isinstance(q[k], list) or not np.isfinite(timestamp(times["stop"][k])):
        return None
    q_ref = float(q[k])
    pairs = np.array(sorted((timestamp(t), float(x)) for t, x in
                            zip(cycling["time_series_discharge"]["stop"], cycling["capacity_discharge"])
                            if not isinstance(x, list) and np.isfinite(timestamp(t)) and float(x) >= 0))
    after = pairs[:, 0] > timestamp(times["stop"][k])  # cycles that end after the reference RPT
    end, total = pairs[after, 0], np.concatenate(([0.0], np.cumsum(pairs[after, 1])))
    efc, damage = [], []
    for i in range(k, len(q)):
        t = timestamp(times["start"][i])
        if isinstance(q[i], list) or not np.isfinite(t):
            continue
        e = total[np.searchsorted(end, t)] / q_ref
        if efc and e <= efc[-1] + 1e-10:
            continue  # no cycling since the previous RPT
        efc.append(e)
        damage.append(1 - float(q[i]) / q_ref)
        if len(damage) >= 2 and damage[-1] >= D_MAX - 1e-10:
            break
    if len(efc) < 2 or damage[-1] < D_MAX - 1e-10:
        return None
    damage[0] = 0.0
    return np.array(efc) - efc[0], monotone(damage)


def load_curves(folder=ISU_FOLDER):
    """[(cell, group, dod, efc, damage)] for the cells of GROUPS that reach D_MAX."""
    curves = []
    with ZipFile(folder / "RPT_json.zip") as zip_rpt, ZipFile(folder / "Cycling_json.zip") as zip_cycling:
        rpt_files, cycling_files = members(zip_rpt), members(zip_cycling)
        for dod, groups in GROUPS.items():
            for group in groups:
                for cell in sorted(c for c in rpt_files.keys() & cycling_files.keys()
                                   if int(c[1:c.index("C")]) == group):
                    curve = efc_curve(
                        fields(zip_rpt, rpt_files[cell], ("capacity_discharge_C_5", "start_stop_time")),
                        fields(zip_cycling, cycling_files[cell], ("capacity_discharge", "time_series_discharge")))
                    print(f"{cell}: {'ok' if curve else 'left out'}", flush=True)
                    if curve:
                        curves.append((cell, group, dod, *curve))
    return curves


def weekly_observations(curves, period_days=PERIOD_DAYS, d_max=D_MAX):
    """One synthetic week and its daily damage path per period of each cell."""
    if period_days <= 0:
        raise ValueError("The period must contain at least one day")
    rows = []
    for cell, group, dod, efc, damage in curves:
        if dod <= 0:
            raise ValueError("Cell trajectories require a positive DoD")
        u, d = 0.0, 0.0
        while d < d_max:
            start = d
            daily_damage = [d]
            complete_period = True
            for _ in range(period_days):
                if d < d_max:
                    next_u = u + dod * (1 - d)
                    if next_u > efc[-1] + 1e-10:
                        complete_period = False
                        break
                    u = next_u
                    d = min(d_max, float(np.interp(u, efc, damage)))
                daily_damage.append(d)
            if not complete_period:
                break
            rows.append({"cell": cell, "group": group, "dod_action": dod,
                         "soh_from": 1 - start, "soh_to": 1 - d, "delta_soh": d - start,
                         "elapsed_days": period_days,
                         "daily_damage": tuple(daily_damage)})
    return pd.DataFrame(rows)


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


def build_transitions(increments, n_states=N_STATES, period_days=PERIOD_DAYS,
                      actions=ACTIONS, group_to_action=None, d_max=D_MAX):
    """Project synthetic weekly paths onto source and destination grid nodes.

    An observation contributes to both neighboring starting nodes. At each
    node, apply its individual loss and split the destination between neighbors.
    This preserves the loss mean (until EOL clipping) without backward moves.

    Every synthetic week has equal weight before source-node interpolation.
    Projected paths use the same source weights as the transition histogram.
    Unsupported state-action rows remain NaN.
    """
    if n_states < 2 or period_days <= 0:
        raise ValueError("At least two states and a positive period are required")
    actions = np.asarray(actions, dtype=float)
    if len(actions) < 1 or not np.isclose(actions[0], 0.0):
        raise ValueError("The first action must be DoD = 0")
    grid = np.linspace(0, d_max, n_states)
    counts = np.zeros((n_states, len(actions), n_states))
    observations = np.zeros((n_states, len(actions)), dtype=int)
    cells = [[set() for _ in actions] for _ in grid]
    mapping = group_to_action or {group: dod for dod, groups in GROUPS.items()
                                  for group in groups}

    selected = increments.loc[increments["group"].isin(mapping)].copy()
    selected["action"] = selected["group"].map(mapping)
    if not np.allclose(selected["dod_action"], selected["action"]):
        raise ValueError("Observed actions do not match their configured groups")
    columns = ["soh_from", "soh_to", "delta_soh", "elapsed_days"]
    if (not np.isfinite(selected[columns].to_numpy()).all() or
            (selected["delta_soh"] < 0).any() or
            (selected["elapsed_days"] <= 0).any()):
        raise ValueError("Invalid loss or time interval in the base observations")
    has_daily_paths = "daily_damage" in selected
    if has_daily_paths and (selected["elapsed_days"] != period_days).any():
        raise ValueError("Daily paths must have exactly period_days steps")
    if not np.allclose(selected["delta_soh"], selected["soh_from"] - selected["soh_to"]):
        raise ValueError("Observed SoH and loss are inconsistent")
    selected["damage"] = 1 - selected["soh_from"]
    selected = selected.loc[(selected["damage"] >= 0) &
                            (selected["damage"] < d_max - 1e-12)].copy()
    if selected.empty:
        raise ValueError("No observations inside the operating damage range")
    # Keep the original arithmetic for bit-for-bit compatibility with P.
    selected["loss"] = selected["delta_soh"] * period_days / selected["elapsed_days"]

    sample_states = []
    sample_actions = []
    sample_weights = []
    sample_paths = []

    for row in selected.itertuples(index=False):
        end_damage = (1 - row.soh_to if has_daily_paths
                      else row.damage + row.loss)
        daily_damage = np.asarray(
            row.daily_damage if has_daily_paths else
            np.linspace(row.damage, end_damage, period_days + 1), dtype=float)
        if (daily_damage.shape != (period_days + 1,) or
                not np.all(np.isfinite(daily_damage)) or
                np.any(np.diff(daily_damage) < -1e-10) or
                not np.isclose(daily_damage[0], row.damage, atol=1e-10) or
                not np.isclose(daily_damage[-1], end_damage, atol=1e-10)):
            raise ValueError("Inconsistent daily damage path")
        action = int(np.flatnonzero(np.isclose(actions, row.action))[0])
        for state, source_weight in node_weights(row.damage, grid):
            if source_weight <= 0:
                continue
            observations[state, action] += 1
            cells[state][action].add(row.cell)
            destination = min(grid[state] + row.loss, d_max)
            for next_state, destination_weight in node_weights(destination, grid):
                counts[state, action, next_state] += source_weight * destination_weight

            # Shift this same path to the projected source node. Its last
            # damage then agrees with the endpoint used in P, including EOL.
            path = np.minimum(d_max, grid[state] + daily_damage - daily_damage[0])
            sample_states.append(state)
            sample_actions.append(action)
            sample_weights.append(source_weight)
            sample_paths.append(path)

    mass = counts.sum(axis=2)
    sample_states = np.asarray(sample_states, dtype=int)
    sample_actions = np.asarray(sample_actions, dtype=int)
    sample_weights = np.asarray(sample_weights, dtype=float)
    sample_paths = np.asarray(sample_paths, dtype=float)
    recovered_mass = np.zeros_like(mass)
    np.add.at(recovered_mass, (sample_states, sample_actions), sample_weights)
    if not np.allclose(recovered_mass, mass, atol=1e-10):
        raise AssertionError("Reward paths and transition counts use different weights")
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
        for action, dod in enumerate(actions):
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
            "actions": actions.copy(), "valid": valid,
            "empirical_support": supported, "coverage": pd.DataFrame(coverage),
            "selected_observations": len(selected),
            "sample_states": sample_states, "sample_actions": sample_actions,
            "sample_weights": sample_weights, "sample_paths": sample_paths}


def save_transitions(result, folder, period_days=PERIOD_DAYS, settings=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "transitions.npz", P=result["P"],
                        counts=result["counts"], damage_grid=result["grid"],
                        actions=result["actions"], valid=result["valid"],
                        empirical_support=result["empirical_support"],
                        sample_states=result["sample_states"],
                        sample_actions=result["sample_actions"],
                        sample_weights=result["sample_weights"],
                        sample_paths=result["sample_paths"],
                        period_days=period_days,
                        curve_noise_fraction=result.get("curve_noise_fraction", 0.0),
                        curve_noise_seed=result.get("curve_noise_seed", -1),
                        curve_noise_rms=result.get("curve_noise_rms", 0.0),
                        curve_fit_method=result.get("curve_fit_method", "none"),
                        cell_curve_method=result.get("cell_curve_method", "none"),
                        reward_paths_match_P=result.get("reward_paths_match_P", False))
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
    metadata = {"case": "isu_base",
                "input": str(ISU_FOLDER.relative_to(ROOT) / "{RPT_json.zip, Cycling_json.zip}"),
                "rpt_reference": RPT_REFERENCE,
                "n_states": len(result["grid"]), "d_max": D_MAX,
                "actions": result["actions"].tolist(), "period_days": period_days,
                "groups_by_nominal_dod": GROUPS,
                "selected_observations": result["selected_observations"],
                "tensor_axes": ["state", "action", "next_state"],
                "projection": "linear source weights; apply each loss at the source node; linear destination weights",
                "sample_weighting": "one observation per period of each cell's series (natural count), "
                                    "split by interpolation weights",
                "reward_paths": "sample_paths have period_days + 1 damage values, shifted to the "
                                "sample_states source node; sample_weights equal source projection weights",
                "time_scaling": "BESS operation: one cycle per day of depth DoD on the capacity left "
                                "(DoD x (1 - d) EFC per day); damage read on each cell's curve against EFC",
                "cell_curves": "monotone least-squares fit of the RPT damage; cells that never reach d_max "
                               "are left out",
                "outside_starting_damage_range": "excluded, not clipped",
                "destination_above_d_max": "clipped to absorbing EOL node",
                "missing_rows": "NaN; see valid mask and coverage.csv",
                "assumed_rows": "identity for DoD=0; absorbing EOL; no replacement action"}
    metadata.update(settings or {})
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    if __package__:
        from .plots import plot_transition_views, plot_coverage
    else:
        from plots import plot_transition_views, plot_coverage

    curves = load_curves()
    result = build_transitions(weekly_observations(curves))
    save_transitions(result, OUTPUT_FOLDER)
    missing = int((result["coverage"]["status"] == "missing").sum())
    print(f"ISU base: {len(curves)} cells, {result['selected_observations']} weekly observations used")
    print(f"Tensor shape (state, action, next state): {result['P'].shape}")
    print(f"Missing state-action rows: {missing}; stored as NaN, not filled")
    print(f"Saved {OUTPUT_FOLDER}")
    paths = plot_transition_views(result["P"], result["grid"], result["actions"],
                                  FIGURES_FOLDER, period_days=PERIOD_DAYS)
    paths.append(plot_coverage(result["grid"], result["actions"], result["counts"], FIGURES_FOLDER))
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
