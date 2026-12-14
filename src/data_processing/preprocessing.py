"""Prepare ISU observations and isotonic degradation estimates across DoD."""

from pathlib import Path
from zipfile import ZipFile
import re
import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


ROOT = Path(__file__).resolve().parents[2]
ISU_FOLDER = ROOT / "Data" / "Raw" / "Degradation" / "ISU"
OUTPUT_FOLDER = ROOT / "Data" / "Processed" / "ISU"
I = 10
PERIOD_DAYS = 7
N_SOH = 100
# Matched groups: charge rates 0.5C, 2C and 2.5C; discharge rate 0.5C.
GROUPS = {0.25: (1, 6, 18), 0.45: (2, 7, 10),
          0.65: (3, 8, 19), 1.0: (16, 9, 11)}


def load_conditions():
    """Read the experimental conditions from Appendix A1 of the local ISU PDF."""
    from pypdf import PdfReader

    text = "\n".join(page.extract_text() for page in
                     PdfReader(ISU_FOLDER / "README_V2.0.pdf").pages[9:])
    rows = re.findall(r"^\s*(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)%",
                      text, re.MULTILINE)
    conditions = pd.DataFrame(rows, columns=["group", "charge_c_rate",
                                            "discharge_c_rate", "dod_observed"])
    conditions = conditions.apply(pd.to_numeric)
    conditions["group"] = conditions["group"].astype(int)
    conditions["dod_observed"] /= 100
    if len(conditions) != 63 or conditions["group"].duplicated().any():
        raise ValueError("Could not read all 63 experimental conditions from the PDF")
    return conditions


def load_isu(folder):
    """Read the published capacity curves for cells listed in Valid_cells.csv.

    Time is cumulative test time in weeks, including characterization tests.
    It is not a cycle count or an equivalent full-cycle count.
    """
    valid_cells = pd.read_csv(folder / "Valid_cells.csv")["Cell"].str.strip()
    valid_cells = set(valid_cells)
    curves = []
    seen = set()
    removed_rows = 0

    with ZipFile(folder / "capacity_fade.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".csv") or "__MACOSX" in name:
                continue
            cell = Path(name).stem
            if cell not in valid_cells:
                continue
            if cell in seen:
                raise ValueError(f"Duplicate capacity curve for {cell}")
            seen.add(cell)

            with archive.open(name) as stream:
                table = pd.read_csv(stream, usecols=["Time", "Capacity"])
            table = table.apply(pd.to_numeric, errors="coerce")
            usable = (np.isfinite(table["Time"]) &
                      np.isfinite(table["Capacity"]) &
                      (table["Time"] >= 0) & (table["Capacity"] > 0))
            removed_rows += int((~usable).sum())
            table = table.loc[usable].sort_values("Time").copy()
            if len(table) < 2:
                raise ValueError(f"Not enough valid capacity measurements for {cell}")
            if table["Time"].duplicated().any():
                raise ValueError(f"Duplicate measurement times for {cell}")

            group = int(re.fullmatch(r"G(\d+)C\d+", cell).group(1))
            reference_capacity = table["Capacity"].iloc[0]
            reference_time = table["Time"].iloc[0]
            curves.append(pd.DataFrame({
                "cell": cell,
                "epoch": np.arange(len(table)),  # Measurement index, starting at zero per cell
                "group": group,
                "time_weeks": table["Time"].to_numpy(),
                "elapsed_days": (table["Time"].to_numpy() - reference_time) * 7,
                "capacity_ah": table["Capacity"].to_numpy(),
                "reference_capacity_ah": reference_capacity,
                "soh_base": table["Capacity"].to_numpy() / reference_capacity,
            }))

    missing = valid_cells - seen
    if missing:
        raise ValueError(f"Capacity curves missing for: {', '.join(sorted(missing))}")
    if not curves:
        raise ValueError("No valid ISU capacity curves found")
    print(f"ISU: {len(curves)} cells; {removed_rows} invalid rows removed")
    return pd.concat(curves, ignore_index=True)


def make_increments(table, soh_column):
    """Differences between consecutive observations, calculated within each cell."""
    table = table.sort_values(["cell", "epoch"])
    by_cell = table.groupby("cell", sort=False)
    increments = pd.DataFrame({
        "cell": table["cell"],
        "group": table["group"],
        "dod_observed": table["dod_observed"],
        "dod_action": table["dod_action"],
        "charge_c_rate": table["charge_c_rate"],
        "discharge_c_rate": table["discharge_c_rate"],
        "epoch_from": table["epoch"],
        "epoch_to": by_cell["epoch"].shift(-1),
        "elapsed_days": by_cell["elapsed_days"].shift(-1) - table["elapsed_days"],
        "soh_from": table[soh_column],
        "soh_to": by_cell[soh_column].shift(-1),
    })
    # The last observation of each cell has no following measurement.
    increments = increments.dropna(subset=["epoch_to"]).copy()
    increments["epoch_to"] = increments["epoch_to"].astype(int)
    # Discard apparent recovery, treated here as experimental variability.
    increments["delta_soh"] = increments["soh_from"] - increments["soh_to"]
    negative = increments["delta_soh"] < 0
    print(f"{soh_column}: {negative.sum()} negative increments discarded")
    increments = increments.loc[~negative].copy()
    return increments


def fit_dod(increments):
    """Interpolate cell losses onto a common SoH grid, then fit across DoD.

    Interpolate only inside each cell's measured initial-SoH range. Average
    supported cells within a group, then equally across the three groups.
    Losses are scaled linearly to seven test days. DoD = 0 is an exact anchor.
    Outputs are conditional mean losses, not transition distributions.
    """
    observations, knots, estimates, coverage = [], [], [], []
    actions = np.array([0.0, *GROUPS])
    targets = np.arange(I + 1) / I
    selected = increments.loc[increments["dod_action"].notna()].copy()
    selected["loss_per_period"] = selected["delta_soh"] * PERIOD_DAYS / selected["elapsed_days"]
    cell_curves = []
    for cell, rows in selected.groupby("cell"):
        # Equal starting SoH values can occur at different epochs.
        curve = rows.groupby("soh_from")["loss_per_period"].mean().sort_index()
        cell_curves.append((cell, int(rows["group"].iloc[0]), curve))

    for state, soh in enumerate(np.linspace(1.0, 0.8, N_SOH)):
        cell_values = []
        for cell, group, curve in cell_curves:
            x = curve.index.to_numpy()
            if soh < x[0] or soh > x[-1]:
                continue  # Do not extrapolate in SoH or use endpoint holding.
            loss = float(np.interp(soh, x, curve.to_numpy()))
            right = int(np.searchsorted(x, soh))
            gap = 0.0 if x[right] == soh else float(x[right] - x[right - 1])
            cell_values.append({"cell": cell, "group": group, "loss": loss,
                                "soh_bracket_width": gap})
        support = pd.DataFrame(cell_values)
        means = [0.0]
        for dod, groups in GROUPS.items():
            subset = support.loc[support["group"].isin(groups)]
            group_means = subset.groupby("group")["loss"].mean()
            if len(group_means) != len(groups):
                raise ValueError(f"Insufficient group coverage at SoH={soh:.6f}, DoD={dod}")
            means.append(float(group_means.mean()))
            mean_dod = selected.loc[selected["group"].isin(groups)].groupby("group")["dod_observed"].first().mean()
            observations.append({"state": state, "soh_from": soh, "dod": dod,
                                 "mean_dod_observed": float(mean_dod),
                                 "delta_soh": means[-1], "cells": len(subset),
                                 "groups": len(group_means), "period_days": PERIOD_DAYS,
                                 "max_soh_bracket_width": subset["soh_bracket_width"].max(),
                                 "source": "cell_interpolation_in_soh"})
            for group, rows in subset.groupby("group"):
                coverage.append({"state": state, "soh_from": soh, "dod": dod,
                                 "group": group, "cells": len(rows),
                                 "delta_soh": rows["loss"].mean(),
                                 "max_soh_bracket_width": rows["soh_bracket_width"].max()})
        model = IsotonicRegression(increasing=True, y_min=0)
        fitted = model.fit_transform(actions[1:], means[1:])
        # Fit positive DoDs only, then attach (0, 0): the anchor cannot move.
        fitted = np.r_[0.0, fitted]
        for dod, loss in zip(actions, fitted):
            knots.append({"state": state, "soh_from": soh, "dod": dod, "delta_soh": loss,
                          "period_days": PERIOD_DAYS,
                          "source": "assumed_zero" if dod == 0 else "isotonic_fit"})
        for dod, loss in zip(targets, np.interp(targets, actions, fitted)):
            estimates.append({"state": state, "soh_from": soh, "dod": dod, "delta_soh": loss,
                              "soh_to": soh - loss, "period_days": PERIOD_DAYS,
                              "source": "assumed_zero" if dod == 0 else "isotonic_interpolation"})
    return (pd.DataFrame(observations), pd.DataFrame(knots),
            pd.DataFrame(estimates), pd.DataFrame(coverage))


def preprocess_isu():
    conditions = load_conditions()
    table = load_isu(ISU_FOLDER).merge(conditions, on="group", how="left", validate="many_to_one")
    if table["dod_observed"].isna().any():
        raise ValueError("Experimental conditions missing for an ISU group")
    mapping = {group: dod for dod, groups in GROUPS.items() for group in groups}
    table["dod_action"] = table["group"].map(mapping)
    table["damage_base"] = 1 - table["soh_base"]
    base = OUTPUT_FOLDER / "base"
    isotonic = OUTPUT_FOLDER / "isotonic"
    base.mkdir(parents=True, exist_ok=True)
    isotonic.mkdir(parents=True, exist_ok=True)

    table.to_csv(base / "curves.csv", index=False)
    conditions.to_csv(OUTPUT_FOLDER / "group_conditions.csv", index=False)
    increments = make_increments(table, "soh_base")
    increments.to_csv(base / "increments.csv", index=False)
    observations, knots, estimates, coverage = fit_dod(increments)
    observations.to_csv(base / "dod_summary.csv", index=False)
    coverage.to_csv(OUTPUT_FOLDER / "soh_coverage.csv", index=False)
    knots.to_csv(isotonic / "curves.csv", index=False)
    estimates.to_csv(isotonic / "increments.csv", index=False)

    summary = table.groupby("cell", sort=False).agg(
        group=("group", "first"),
        measurements=("elapsed_days", "size"),
        reference_time_weeks=("time_weeks", "first"),
        reference_capacity_ah=("reference_capacity_ah", "first"),
        duration_days=("elapsed_days", "max"),
    )
    summary.to_csv(OUTPUT_FOLDER / "summary.csv")
    settings = {"actions_positive": I, "zero_action_damage": 0,
                "period_days": PERIOD_DAYS, "n_soh_states": N_SOH,
                "soh_method": "linear interpolation per cell within observed support; no SoH extrapolation",
                "groups_by_nominal_dod": GROUPS,
                "normalization": "linear loss scaling by cumulative test days, including RPT",
                "weighting": "equal supported cells within groups; equal three group means per nominal DoD",
                "negative_observed_increments": "discarded",
                "reference": "first valid capacity measurement per cell",
                "supported_soh": sorted(estimates["soh_from"].unique().tolist()),
                "interpretation": "conditional mean losses; no temporal isotonic smoothing; no transition PMF",
                "dod_labels": "nominal actions; experimental mean DoDs retained separately"}
    (isotonic / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Saved {len(estimates)} estimates at {estimates['soh_from'].nunique()} SoH levels")
    return table


if __name__ == "__main__":
    preprocess_isu()
