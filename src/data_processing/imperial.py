"""IMPERIAL summary-data pipeline for weekly degradation transitions."""

from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .transitions import (
    D_MAX,
    N_STATES,
    PERIOD_DAYS,
    ROOT,
    build_transitions,
    save_transitions,
    weekly_observations,
)


# Use the same state grid, EOL threshold, and weekly period as the ISU model.
IMPERIAL_FOLDER = ROOT / "Data/Raw/Degradation/IMPERIAL"
PROCESSED_FOLDER = ROOT / "Data/Processed/IMPERIAL"
OUTPUT_FOLDER = ROOT / "Output/Precomputed/imperial_base"
OBSERVED_ACTIONS = np.array([0.0, 0.15, 1.0])
EXPERIMENTAL_ACTIONS = (0.15, *np.round(np.arange(0.2, 1.0001, 0.1), 1))
ACTIONS = np.array([0.0, *EXPERIMENTAL_ACTIONS])
CURVE_NOISE_FRACTION = 0.0
CURVE_NOISE_SEED = 42
CURVE_FIT_METHOD = "isotonic"
CELL_CURVE_METHOD = "power_law_least_squares"
DEFAULT_EXPERIMENTS = (3, 5)
DEFAULT_TEMPERATURE = 40
EXPERIMENTS = {
    3: "Expt 3 - Cathode Degradation and Li-Plating.zip",
    5: "Expt 5 - Standard Cycle Aging (Control).zip",
}


def _number(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _member(archive, fragment):
    matches = [name for name in archive.namelist()
               if fragment.lower() in name.lower() and name.lower().endswith(".csv")]
    if len(matches) != 1:
        raise ValueError(f"Expected one CSV matching {fragment!r}, found {len(matches)}")
    return matches[0]


def _load_cell(experiment, cell, temperature, dod, archive):
    performance_path = _member(
        archive, f"Summary Data/Performance Summary/Expt {experiment} - cell {cell} ")
    performance = pd.read_csv(archive.open(performance_path))

    required_performance = {
        "Ageing Sets", "Days of degradation", "Charge Throughput [A h]",
        "C/10 Capacity [mA h]", "SoH",
    }
    if not required_performance.issubset(performance.columns):
        raise ValueError(f"Missing performance columns for Expt {experiment}, cell {cell}")

    rpt_ids = _number(performance["Ageing Sets"])
    days = _number(performance["Days of degradation"])
    throughput = _number(performance["Charge Throughput [A h]"])
    q_c10 = _number(performance["C/10 Capacity [mA h]"])
    soh = _number(performance["SoH"])
    valid = (np.isfinite(rpt_ids) & np.isfinite(soh) & (soh > 0))
    if valid.sum() < 2:
        raise ValueError(f"Not enough valid RPT measurements for Expt {experiment}, cell {cell}")

    first_valid = int(np.flatnonzero(valid)[0])
    q0 = q_c10[first_valid] / 1000
    if not np.isfinite(q0) or q0 <= 0:
        raise ValueError(f"Invalid C/10 reference capacity for Expt {experiment}, cell {cell}")
    throughput = np.where(np.isfinite(throughput), throughput, 0.0)
    efc = throughput / (2 * q0)

    records = []
    for rpt_index in np.flatnonzero(valid):
        records.append({
            "cell": f"E{experiment}_{cell}",
            "experiment": experiment,
            "group": f"E{experiment}_{temperature:g}C",
            "temperature_c": temperature,
            "dod_nominal": dod,
            "rpt": int(rpt_ids[rpt_index]),
            "elapsed_days": days[rpt_index],
            "soh": soh[rpt_index],
            "efc": efc[rpt_index],
            "reference_capacity_ah": q0,
        })

    table = pd.DataFrame(records).sort_values(["efc", "rpt"]).reset_index(drop=True)
    reference_soh = float(table.iloc[0]["soh"])
    table["damage_observed"] = 1 - table["soh"] / reference_soh
    increments = table.iloc[1:].copy()
    previous = table.iloc[:-1].reset_index(drop=True)
    increments = increments.reset_index(drop=True)
    increments["rpt_from"] = previous["rpt"]
    increments["rpt_to"] = increments["rpt"]
    increments["efc_from"] = previous["efc"]
    increments["efc_to"] = increments["efc"]
    increments["soh_from"] = previous["soh"]
    increments["soh_to"] = increments["soh"]
    increments["days_from"] = previous["elapsed_days"]
    increments["days_to"] = increments["elapsed_days"]
    increments["delta_efc"] = increments["efc_to"] - increments["efc_from"]
    increments["delta_soh"] = increments["soh_from"] - increments["soh_to"]
    increments["negative_rejuvenation"] = increments["delta_soh"] < 0

    efc_fit, damage_fit, kept_rpts = [0.0], [0.0], [int(table.iloc[0]["rpt"])]
    removed_checkups = 0
    for row in table.iloc[1:].itertuples(index=False):
        age = float(row.efc - table.iloc[0]["efc"])
        damage = float(1 - row.soh / reference_soh)
        if damage <= damage_fit[-1] + 1e-12:
            removed_checkups += 1
            continue
        if damage >= D_MAX:
            age = efc_fit[-1] + (D_MAX - damage_fit[-1]) * (
                age - efc_fit[-1]) / (damage - damage_fit[-1])
            efc_fit.append(age)
            damage_fit.append(D_MAX)
            kept_rpts.append(int(row.rpt))
            break
        efc_fit.append(age)
        damage_fit.append(damage)
        kept_rpts.append(int(row.rpt))

    if len(efc_fit) < 3 or np.any(np.diff(efc_fit) <= 0):
        raise ValueError(f"Not enough increasing checkups for Expt {experiment}, cell {cell}")

    fit_x = np.asarray(efc_fit[1:], dtype=float)
    fit_y = np.asarray(damage_fit[1:], dtype=float)
    exponent0 = float(np.polyfit(np.log(fit_x), np.log(fit_y), 1)[0])
    coefficient0 = float(fit_y[-1] / fit_x[-1] ** exponent0)
    (coefficient, exponent), _ = curve_fit(
        lambda age, a, z: a * age ** z,
        fit_x,
        fit_y,
        p0=(coefficient0, exponent0),
        maxfev=20000,
    )
    if not coefficient > 0 or not exponent > 0:
        raise ValueError(f"Power-law fit failed for Expt {experiment}, cell {cell}")

    residual = fit_y - coefficient * fit_x ** exponent
    total = np.sum((fit_y - fit_y.mean()) ** 2)
    fit_r2 = 1 - np.sum(residual ** 2) / total if total > 0 else 1.0
    fit_rmse = float(np.sqrt(np.mean(residual ** 2)))
    efc_end = float((D_MAX / coefficient) ** (1 / exponent))
    efc_curve = np.linspace(0.0, efc_end, 400)
    damage_curve = np.minimum(coefficient * efc_curve ** exponent, D_MAX)
    damage_curve[0], damage_curve[-1] = 0.0, D_MAX

    table["damage_fit"] = np.minimum(
        coefficient * np.maximum(table["efc"] - table.iloc[0]["efc"], 0) ** exponent,
        D_MAX,
    )
    table["soh_fit"] = 1 - table["damage_fit"]
    curve = (f"E{experiment}_{cell}", f"E{experiment}_{temperature:g}C", dod,
             efc_curve, damage_curve)

    measured_end = float(damage_fit[-1])
    measured_efc_end = float(efc_fit[-1])
    extrapolated_efc = max(0.0, efc_end - measured_efc_end)
    summary = {
        "cell": f"E{experiment}_{cell}",
        "experiment": experiment,
        "temperature_c": temperature,
        "group": f"E{experiment}_{temperature:g}C",
        "dod_nominal": dod,
        "rpt_count": len(table),
        "negative_soh_jumps": int(increments["negative_rejuvenation"].sum()),
        "jump_count": len(increments),
        "initial_soh": float(table.iloc[0]["soh"]),
        "final_soh": float(table.iloc[-1]["soh"]),
        "min_soh": float(table["soh"].min()),
        "max_damage_supported": float(table["damage_observed"].max()),
        "max_efc_supported": efc_end,
        "measured_damage_end": measured_end,
        "measured_efc_end": measured_efc_end,
        "removed_checkups": removed_checkups,
        "fit_a": float(coefficient),
        "fit_z": float(exponent),
        "fit_r2": float(fit_r2),
        "fit_rmse": fit_rmse,
        "extrapolated_efc": extrapolated_efc,
        "reference_capacity_ah": q0,
        "days_observed": float(table["elapsed_days"].max() - table["elapsed_days"].min()),
    }
    return curve, table, increments, summary


def load_imperial_curves(folder=IMPERIAL_FOLDER,
                         experiments=DEFAULT_EXPERIMENTS,
                         temperature=DEFAULT_TEMPERATURE):
    """Load power-law cell curves for selected tests at one temperature."""
    folder = Path(folder)
    metadata_path = folder / "experiment_metadata.xlsx"
    curves, curve_points, increments, summaries = [], [], [], []
    group_to_action = {}

    for experiment in experiments:
        archive_name = EXPERIMENTS[experiment]
        metadata = pd.read_excel(metadata_path, sheet_name=f"expt {experiment}")
        metadata = metadata.loc[pd.to_numeric(metadata["Temp"], errors="coerce") == temperature]
        archive_path = folder / archive_name
        with ZipFile(archive_path) as archive:
            for _, row in metadata.iterrows():
                cell = str(row["Cell"]).strip()
                soc = str(row["SoC range"]).strip()
                match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", soc)
                if not match:
                    raise ValueError(f"Unsupported SoC range {soc!r} in Expt {experiment}")
                dod = (float(match.group(2)) - float(match.group(1))) / 100
                temperature = float(row["Temp"])
                group = f"E{experiment}_{temperature:g}C"
                if group in group_to_action and not np.isclose(group_to_action[group], dod):
                    raise ValueError(f"Conflicting DoD metadata for {group}")
                group_to_action[group] = dod
                result = _load_cell(experiment, cell, temperature, dod, archive)
                curve, points, jumps, summary = result
                curves.append(curve)
                curve_points.append(points)
                increments.append(jumps)
                summaries.append(summary)

    return (curves, pd.concat(curve_points, ignore_index=True),
            pd.concat(increments, ignore_index=True), pd.DataFrame(summaries),
            group_to_action)


def _isotonic_increasing(values):
    blocks = []
    for value in values:
        blocks.append([float(value), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            right_value, right_weight = blocks.pop()
            left_value, left_weight = blocks.pop()
            weight = left_weight + right_weight
            blocks.append([
                (left_value * left_weight + right_value * right_weight) / weight,
                weight,
            ])
    return np.concatenate([
        np.full(weight, value) for value, weight in blocks
    ])


def _adjust_distribution_mean(row, grid, state, target_damage):
    row = np.asarray(row, dtype=float).copy()
    step = grid[1] - grid[0]
    difference = target_damage - float(row @ grid)
    if difference > 1e-14:
        for index in range(state, len(grid) - 1):
            moved = min(row[index], difference / step)
            row[index] -= moved
            row[index + 1] += moved
            difference -= moved * step
    elif difference < -1e-14:
        for index in range(len(grid) - 1, state, -1):
            moved = min(row[index], -difference / step)
            row[index] -= moved
            row[index - 1] += moved
            difference += moved * step
    return row


def _adjust_paths(paths, state_damage, target_loss, d_max):
    paths = np.asarray(paths, dtype=float)
    if not len(paths):
        return paths.copy()
    observed_loss = paths[:, -1] - state_damage
    adjusted = np.empty_like(paths)
    for index, loss in enumerate(observed_loss):
        if loss > 1e-14:
            adjusted[index] = state_damage + (
                paths[index] - state_damage) * target_loss / loss
        else:
            adjusted[index] = state_damage + np.linspace(
                0.0, target_loss, paths.shape[1])
    adjusted = np.maximum.accumulate(np.minimum(adjusted, d_max), axis=1)
    adjusted[:, 0] = state_damage
    return adjusted


def _shift_paths(paths, damage_shift, d_max):
    paths = np.asarray(paths, dtype=float)
    if not len(paths):
        return paths.copy()
    ramp = np.linspace(0.0, damage_shift, paths.shape[1])
    shifted = np.maximum.accumulate(
        np.minimum(paths + ramp, d_max), axis=1)
    shifted[:, 0] = paths[:, 0]
    return shifted


def _recenter_paths(paths, weights, target_damage, d_max):
    paths = np.asarray(paths, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not len(paths) or weights.sum() <= 0:
        return paths.copy()
    weights = weights / weights.sum()

    def shifted(offset):
        ramp = np.linspace(0.0, offset, paths.shape[1])
        result = np.maximum.accumulate(
            np.minimum(paths + ramp, d_max), axis=1)
        result[:, 0] = paths[:, 0]
        return result

    current_mean = float(weights @ paths[:, -1])
    direct = shifted(target_damage - current_mean)
    if np.isclose(weights @ direct[:, -1], target_damage, atol=1e-12, rtol=0):
        return direct

    lower, upper = -d_max, d_max
    for _ in range(60):
        middle = (lower + upper) / 2
        candidate = shifted(middle)
        mean = float(weights @ candidate[:, -1])
        if mean < target_damage:
            lower = middle
        else:
            upper = middle
    return shifted((lower + upper) / 2)


def _smooth_noise(n_states, n_actions, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n_states, n_actions))
    state_kernel = np.array([1, 2, 3, 2, 1], dtype=float)
    state_kernel /= state_kernel.sum()
    action_kernel = np.array([1, 2, 1], dtype=float) / 4
    noise = np.apply_along_axis(
        lambda values: np.convolve(
            np.pad(values, (2, 2), mode="edge"), state_kernel, mode="valid"),
        0, noise)
    noise = np.apply_along_axis(
        lambda values: np.convolve(
            np.pad(values, (1, 1), mode="edge"), action_kernel, mode="valid"),
        1, noise)
    scale = noise.std(axis=0, keepdims=True)
    return np.divide(noise, scale, out=np.zeros_like(noise), where=scale > 0)


def fit_action_transitions(result, actions=ACTIONS,
                           observed_actions=OBSERVED_ACTIONS,
                           noise_fraction=CURVE_NOISE_FRACTION,
                           noise_seed=CURVE_NOISE_SEED,
                           fit_method="isotonic"):
    """Infer action transitions with isotonic or ordinary linear least squares."""
    if fit_method not in {"isotonic", "linear_least_squares"}:
        raise ValueError("fit_method must be isotonic or linear_least_squares")
    actions = np.asarray(actions, dtype=float)
    observed_actions = np.asarray(observed_actions, dtype=float)
    positive_actions = actions[actions > 0]
    if (actions.ndim != 1 or observed_actions.ndim != 1 or
            np.any(np.diff(actions) <= 0) or actions[0] != 0 or
            np.any(positive_actions < observed_actions[0] - 1e-12) or
            np.any(positive_actions > observed_actions[-1] + 1e-12) or
            not np.isclose(actions[-1], observed_actions[-1])):
        raise ValueError("Actions must stay inside the anchor range without extrapolation")

    old_actions = np.asarray(result["actions"], dtype=float)
    if not np.array_equal(old_actions, observed_actions):
        raise ValueError("Transition tensor actions do not match measured DoD anchors")
    old_p = result["P"]
    old_counts = result["counts"]
    old_coverage = result["coverage"].set_index(["state", "action_index"])
    old_states = np.asarray(result["sample_states"], dtype=int)
    old_sample_actions = np.asarray(result["sample_actions"], dtype=int)
    old_weights = np.asarray(result["sample_weights"], dtype=float)
    old_paths = np.asarray(result["sample_paths"], dtype=float)
    n_states = len(result["grid"])
    if noise_fraction < 0:
        raise ValueError("Noise fraction must be nonnegative")
    noise = _smooth_noise(n_states, len(actions), noise_seed)
    empirical_sd = np.zeros((n_states, len(old_actions)))
    for state in range(n_states - 1):
        for action_index in range(1, len(old_actions)):
            selected = ((old_states == state) &
                        (old_sample_actions == action_index))
            if selected.sum() < 2:
                continue
            losses = old_paths[selected, -1] - old_paths[selected, 0]
            weights = old_weights[selected]
            mean = np.average(losses, weights=weights)
            empirical_sd[state, action_index] = np.sqrt(
                np.average((losses - mean) ** 2, weights=weights))

    p = np.full((n_states, len(actions), n_states), np.nan)
    counts = np.zeros_like(p)
    valid = np.zeros((n_states, len(actions)), dtype=bool)
    empirical = np.zeros_like(valid)
    observations = np.zeros((n_states, len(actions)), dtype=int)
    coverage = []
    sample_states, sample_actions, sample_weights, sample_paths = [], [], [], []
    isotonic_adjustments = []
    applied_noise = []
    fit_adjustments = []

    for state, damage in enumerate(result["grid"]):
        anchor_rows, anchor_losses = {}, {}
        for source_index, source_action in enumerate(old_actions):
            source_row = old_p[state, source_index]
            if np.isfinite(source_row).all():
                anchor_rows[source_index] = source_row.copy()
                anchor_losses[source_index] = max(
                    0.0, float(source_row @ result["grid"] - damage))

        anchor_indices = sorted(anchor_rows)
        if fit_method == "isotonic":
            fitted = _isotonic_increasing(
                [anchor_losses[index] for index in anchor_indices])
            isotonic_adjustments.extend(
                abs(fitted[position] - anchor_losses[index])
                for position, index in enumerate(anchor_indices))
            for position, source_index in enumerate(anchor_indices):
                anchor_losses[source_index] = float(fitted[position])
                anchor_rows[source_index] = _adjust_distribution_mean(
                    anchor_rows[source_index], result["grid"], state,
                    damage + anchor_losses[source_index])

        anchor_actions = np.asarray([old_actions[index] for index in anchor_indices])
        anchor_values = np.asarray([anchor_losses[index] for index in anchor_indices])
        coefficients = (np.polyfit(anchor_actions, anchor_values, 1)
                        if fit_method == "linear_least_squares" and
                        len(anchor_indices) >= 2 else None)

        inferred = {}
        brackets = {}
        inferred_noise = {}
        inferred_fit_adjustment = {}
        for action_index, dod in enumerate(actions):
            if dod <= 0 or np.any(np.isclose(old_actions, dod)):
                continue
            right = int(np.searchsorted(old_actions, dod, side="right"))
            left = right - 1
            if left not in anchor_rows or right not in anchor_rows:
                continue
            left_action, right_action = old_actions[left], old_actions[right]
            if coefficients is None:
                base_loss = float(np.interp(
                    dod, [left_action, right_action],
                    [anchor_losses[left], anchor_losses[right]]))
            else:
                base_loss = float(np.polyval(coefficients, dod))
            base_fraction = ((dod - left_action) /
                             (right_action - left_action))
            sd = float(np.interp(
                dod, [left_action, right_action],
                [empirical_sd[state, left], empirical_sd[state, right]]))
            proposed = base_loss + noise_fraction * sd * noise[state, action_index]
            max_loss = max(0.0, result["grid"][-1] - damage)
            inferred[action_index] = float(np.clip(proposed, 0.0, max_loss))
            inferred_noise[action_index] = inferred[action_index] - base_loss
            piecewise_loss = float(np.interp(
                dod, [left_action, right_action],
                [anchor_losses[left], anchor_losses[right]]))
            inferred_fit_adjustment[action_index] = base_loss - piecewise_loss
            brackets[action_index] = (left, right, base_fraction, sd)

        if fit_method == "isotonic":
            for left, right in set((pair[0], pair[1]) for pair in brackets.values()):
                interval = [index for index, pair in brackets.items()
                            if pair[:2] == (left, right)]
                interval.sort(key=lambda index: actions[index])
                if anchor_losses[left] <= anchor_losses[right]:
                    fitted_interval = np.maximum.accumulate(
                        [anchor_losses[left], *[inferred[index] for index in interval]])
                    for index, value in zip(interval, fitted_interval[1:]):
                        inferred[index] = min(float(value), anchor_losses[right])
                else:
                    fitted_interval = np.maximum.accumulate(
                        [anchor_losses[right], *[inferred[index] for index in interval][::-1]])
                    for index, value in zip(interval[::-1], fitted_interval[1:]):
                        inferred[index] = min(float(value), anchor_losses[left])

        fit_adjustments.extend(inferred_fit_adjustment.values())

        for action_index, dod in enumerate(actions):
            if state == n_states - 1:
                row = np.zeros(n_states)
                row[-1] = 1.0
                mass = 0.0
                status = "absorbing_eol"
            elif np.isclose(dod, 0.0):
                row = np.zeros(n_states)
                row[state] = 1.0
                mass = 0.0
                status = "assumed_idle"
            else:
                measured_index = np.flatnonzero(np.isclose(old_actions, dod))
                if len(measured_index):
                    source_index = int(measured_index[0])
                    row = anchor_rows.get(source_index,
                                          np.full(n_states, np.nan)).copy()
                    mass = float(old_counts[state, source_index].sum())
                    if source_index == 0:
                        direct_cells = 0
                        status = "assumed_idle"
                    else:
                        old_row = old_coverage.loc[(state, source_index)]
                        observations[state, action_index] = int(old_row["observations"])
                        direct_cells = int(old_row["cells"])
                        status = "empirical"
                        empirical[state, action_index] = True

                        selected = ((old_states == state) &
                                    (old_sample_actions == source_index))
                        sample_states.extend(old_states[selected])
                        sample_actions.extend([action_index] * int(selected.sum()))
                        sample_weights.extend(old_weights[selected])
                        sample_paths.extend(_adjust_paths(
                            old_paths[selected], damage,
                            anchor_losses.get(source_index, 0.0),
                            result["grid"][-1]))
                else:
                    right = int(np.searchsorted(old_actions, dod, side="right"))
                    left = right - 1
                    if (left < 0 or right >= len(old_actions) or
                            left not in anchor_rows or right not in anchor_rows):
                        row = np.full(n_states, np.nan)
                        mass = 0.0
                        direct_cells = 0
                        status = "missing"
                    else:
                        left_action, right_action = old_actions[left], old_actions[right]
                        left_loss, right_loss = anchor_losses[left], anchor_losses[right]
                        target_loss = inferred[action_index]
                        if fit_method == "linear_least_squares":
                            fraction = brackets[action_index][2]
                        else:
                            loss_span = right_loss - left_loss
                            fraction = ((target_loss - left_loss) / loss_span
                                        if abs(loss_span) > 1e-15 else
                                        brackets[action_index][2])
                            fraction = float(np.clip(fraction, 0.0, 1.0))
                        base_mixture_loss = (
                            (1 - fraction) * left_loss + fraction * right_loss)
                        path_shift = target_loss - base_mixture_loss
                        applied_noise.append(inferred_noise[action_index])
                        row = ((1 - fraction) * anchor_rows[left] +
                               fraction * anchor_rows[right])
                        if fit_method == "linear_least_squares":
                            row = _adjust_distribution_mean(
                                row, result["grid"], state, damage + target_loss)
                        mass = 1.0
                        direct_cells = 0
                        status = ("least_squares_inferred"
                                  if fit_method == "linear_least_squares"
                                  else "isotonic_interpolated")

                        for source_index, mixture_weight in (
                                (left, 1 - fraction), (right, fraction)):
                            if mixture_weight <= 0:
                                continue
                            if source_index == 0:
                                sample_states.append(state)
                                sample_actions.append(action_index)
                                sample_weights.append(mixture_weight)
                                idle_path = np.full(old_paths.shape[1], damage)
                                sample_paths.append(_shift_paths(
                                    idle_path[None, :], path_shift,
                                    result["grid"][-1])[0])
                                continue
                            source_mass = float(
                                old_counts[state, source_index].sum())
                            if source_mass <= 0:
                                continue
                            selected = ((old_states == state) &
                                        (old_sample_actions == source_index))
                            sample_states.extend(old_states[selected])
                            sample_actions.extend(
                                [action_index] * int(selected.sum()))
                            sample_weights.extend(
                                old_weights[selected] * mixture_weight / source_mass)
                            if fit_method == "linear_least_squares":
                                sample_paths.extend(_shift_paths(
                                    old_paths[selected], path_shift,
                                    result["grid"][-1]))
                            else:
                                sample_paths.extend(_adjust_paths(
                                    old_paths[selected], damage,
                                    anchor_losses[source_index],
                                    result["grid"][-1]))

            p[state, action_index] = row
            valid[state, action_index] = np.isfinite(row).all()
            if mass > 0:
                counts[state, action_index] = row * mass
            coverage.append({
                "state": state,
                "damage": damage,
                "soh": 1 - damage,
                "action_index": action_index,
                "dod": dod,
                "observations": observations[state, action_index],
                "cells": direct_cells if status == "empirical" else 0,
                "histogram_weight": mass,
                "status": status,
            })

    sample_states = np.asarray(sample_states, dtype=int)
    sample_actions = np.asarray(sample_actions, dtype=int)
    sample_weights = np.asarray(sample_weights, dtype=float)
    sample_paths = np.asarray(sample_paths, dtype=float)
    for state in range(n_states):
        for action_index in range(len(actions)):
            selected = ((sample_states == state) &
                        (sample_actions == action_index))
            if not selected.any() or not valid[state, action_index]:
                continue
            sample_paths[selected] = _recenter_paths(
                sample_paths[selected],
                sample_weights[selected],
                float(p[state, action_index] @ result["grid"]),
                result["grid"][-1],
            )

    expanded = dict(result)
    expanded.update({
        "P": p,
        "counts": counts,
        "actions": actions.copy(),
        "valid": valid,
        "empirical_support": empirical,
        "coverage": pd.DataFrame(coverage),
        "sample_states": sample_states,
        "sample_actions": sample_actions,
        "sample_weights": sample_weights,
        "sample_paths": sample_paths,
        "isotonic_max_adjustment": max(isotonic_adjustments, default=0.0),
        "curve_noise_max_abs": max((abs(value) for value in applied_noise), default=0.0),
        "curve_noise_rms": float(np.sqrt(np.mean(np.square(applied_noise))))
        if applied_noise else 0.0,
        "curve_noise_fraction": noise_fraction,
        "curve_noise_seed": noise_seed,
        "curve_fit_method": fit_method,
        "curve_fit_max_abs_adjustment": max(
            (abs(value) for value in fit_adjustments), default=0.0),
        "curve_fit_rms_adjustment": float(
            np.sqrt(np.mean(np.square(fit_adjustments))))
        if fit_adjustments else 0.0,
        "reward_paths_match_P": True,
    })
    return expanded


isotonic_action_transitions = fit_action_transitions


def build_imperial_pipeline(folder=IMPERIAL_FOLDER, output_folder=OUTPUT_FOLDER,
                            processed_folder=PROCESSED_FOLDER, n_states=N_STATES,
                            period_days=PERIOD_DAYS, d_max=D_MAX,
                            experiments=DEFAULT_EXPERIMENTS,
                            temperature=DEFAULT_TEMPERATURE):
    curves, points, jumps, summary, group_to_action = load_imperial_curves(
        folder, experiments=experiments, temperature=temperature)
    observations = weekly_observations(curves, period_days=period_days, d_max=d_max)
    result = build_transitions(
        observations,
        n_states=n_states,
        period_days=period_days,
        actions=OBSERVED_ACTIONS,
        group_to_action=group_to_action,
        d_max=d_max,
    )
    result = fit_action_transitions(
        result, fit_method=CURVE_FIT_METHOD,
        noise_fraction=CURVE_NOISE_FRACTION,
        noise_seed=CURVE_NOISE_SEED,
    )
    result["cell_curve_method"] = CELL_CURVE_METHOD

    processed_folder = Path(processed_folder)
    processed_folder.mkdir(parents=True, exist_ok=True)
    points.to_csv(processed_folder / "soh_efc_curves.csv", index=False)
    jumps.to_csv(processed_folder / "rpt_soh_jumps.csv", index=False)
    summary.to_csv(processed_folder / "cell_summary.csv", index=False)
    profile = summary.groupby(
        ["experiment", "temperature_c", "dod_nominal"], as_index=False
    ).agg(
        cells=("cell", "nunique"),
        mean_final_soh=("final_soh", "mean"),
        min_final_soh=("final_soh", "min"),
        max_final_soh=("final_soh", "max"),
        max_damage_supported=("max_damage_supported", "max"),
        median_max_efc=("max_efc_supported", "median"),
        negative_soh_jumps=("negative_soh_jumps", "sum"),
        measured_jumps=("jump_count", "sum"),
        median_observed_days=("days_observed", "median"),
    )
    profile.to_csv(processed_folder / "data_profile.csv", index=False)
    observations.drop(columns="daily_damage").to_csv(
        processed_folder / "weekly_observations.csv", index=False)

    settings = {
        "case": "imperial_base",
        "input": str(Path(folder).relative_to(ROOT) / "{Expt 3 zip, Expt 5 zip, experiment_metadata.xlsx}"),
        "experiments": list(experiments),
        "temperature_c": temperature,
        "rpt_reference": "SoH check-up nearest to EFC 0 (BoL), matching legacy rebase_efc=0",
        "n_states": n_states,
        "d_max": d_max,
        "actions": ACTIONS.tolist(),
        "action_step": "legacy measured 0.15 plus 0.2-1.0 by 0.1",
        "measured_action_anchors": OBSERVED_ACTIONS[1:].tolist(),
        "empirical_actions_in_policy": [
            float(action) for action in ACTIONS[1:]
            if np.any(np.isclose(action, OBSERVED_ACTIONS[1:]))
        ],
        "assumed_actions": [0.0],
        "inferred_actions": int(sum(
            not np.any(np.isclose(action, OBSERVED_ACTIONS[1:]))
            for action in ACTIONS[1:])),
        "period_days": period_days,
        "group_to_nominal_dod": group_to_action,
        "groups_by_nominal_dod": {
            str(action): [group for group, value in group_to_action.items()
                          if np.isclose(value, action)]
            for action in sorted(set(group_to_action.values()))
        },
        "cell_count": len(curves),
        "selected_observations": result["selected_observations"],
        "efc_method": "cumulative Charge Throughput [Ah] / (2 * first C/10 Capacity [Ah]), matching legacy main_imperial.py",
        "soh_method": "Performance Summary SoH normalized to the first valid check-up; non-increasing damage checkups are dropped before the curve fit",
        "cell_curves": "per-cell nonlinear least-squares power-law fit d = a * EFC^z, extrapolated to d_max",
        "grouping": "experiments 3 and 5 at 40 C only; each measured DoD is its experiment curve group",
        "temperature_pooling": "none; fixed at 40 C as in legacy main_imperial.py",
        "negative_soh_jumps": int(jumps["negative_rejuvenation"].sum()),
        "negative_jump_handling": "retained in rpt_soh_jumps.csv; non-increasing checkups excluded from the per-cell power-law fit",
        "action_estimation": "neighboring empirical DoD transition rows mixed linearly by DoD as in legacy main_imperial.py",
        "isotonic_max_adjustment": result["isotonic_max_adjustment"],
        "curve_fit_method": result["curve_fit_method"],
        "curve_fit_max_abs_adjustment": result["curve_fit_max_abs_adjustment"],
        "curve_fit_rms_adjustment": result["curve_fit_rms_adjustment"],
        "reward_paths_match_P": True,
        "inferred_curve_noise": {"fraction_of_empirical_sd": 0.0, "enabled": False},
        "cell_curve_method": CELL_CURVE_METHOD,
        "action_status": "0 assumed idle; DoD 0.15 and 1.0 empirical; DoD 0.2 through 0.9 inferred by linear mixture",
        "action_interpolation_noise": 0.0,
        "cell_curve_fit": "d = a * EFC^z fitted by scipy curve_fit after dropping non-increasing damage readings",
        "cell_curve_extrapolation": "power-law fit extended to d_max=0.20",
        "outside_curve_support": "power-law extrapolation follows legacy main_imperial.py; MDP still uses the weekly time step",
        "sample_weighting": "one observation per weekly period of each selected 40 C cell curve; legacy DoD group mixtures",
        "limits": "six cells at 40 C; measured DoD anchors are only 0.15 and 1.0; intermediate actions are linear mixtures, not new measurements",
    }
    save_transitions(result, output_folder, period_days=period_days, settings=settings)
    return result, observations, points, jumps, summary


def main():
    result, observations, _, jumps, summary = build_imperial_pipeline()
    print(f"IMPERIAL: {len(summary)} cells; {len(jumps)} RPT jumps; "
          f"{int(jumps['negative_rejuvenation'].sum())} apparent recoveries")
    print(f"Weekly observations used: {result['selected_observations']}; "
          f"shape={result['P'].shape}; actions={ACTIONS.tolist()}")
    print(f"Saved data audit to {PROCESSED_FOLDER} and transitions to {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
