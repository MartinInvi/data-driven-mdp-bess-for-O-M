"""Figures for the experimental data and preprocessing results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def save_figure(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_demand(samples, folder, seed):
    """Save a total-demand histogram and the first simulated scenario.

    Totals include only the 14:00-15:00 window on each simulated day.
    Scenario zero is selected without additional sampling or selection by value.
    """
    samples = np.asarray(samples, dtype=float)
    if (samples.ndim != 2 or min(samples.shape) < 1 or
            not np.all(np.isfinite(samples)) or np.any(samples < 0)):
        raise ValueError("Plot samples must be a nonempty scenarios x days array")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    paths = []

    n_days = samples.shape[1]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(samples.sum(axis=1), bins=30, color="#05455E",
            edgecolor="0.25", linewidth=0.6, alpha=0.88)
    ax.set(xlabel=f"{n_days}-day demand, 14:00-15:00 only [kWh]",
           ylabel="Empirical frequency",
           title=f"Monte Carlo {n_days}-day demand distribution")
    ax.grid(True, axis="y", color="0.90", linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.text(0.99, 0.95, f"Scenarios = {len(samples)}\nSeed = {seed}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)
    fig.tight_layout()
    paths.append(save_figure(fig, folder, "weekly_demand"))

    demand = samples[0]
    days = np.arange(1, n_days + 1)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for start in range(5, n_days, 7):
        ax.axvspan(start + 0.5, min(start + 2.5, n_days + 0.5),
                   color="#072BF5", alpha=0.10,
                   label="Weekend" if start == 5 else None)
    ax.plot(days, demand, "o-", color="#1D0FE4", markersize=4,
            label="Simulated daily demand")
    ax.axhline(demand.mean(), color="0.35", linestyle="--",
               label=f"Scenario daily mean = {demand.mean():.2f} kWh")
    ax.set(xlabel="Simulated day (day 1 is Monday)",
           ylabel="Energy demand, 14:00-15:00 [kWh]",
           title="Simulated scenario: aggregated A+B+C demand",
           xlim=(0.5, n_days + 0.5))
    ax.set_xticks(sorted(set([1, *range(5, n_days + 1, 5), n_days])))
    ax.grid(True, axis="y", color="0.90", linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.99, 0.03,
            f"Scenario 1 | Seed = {seed} | {n_days}-day total = {demand.sum():.2f} kWh",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    fig.tight_layout()
    paths.append(save_figure(fig, folder, "simulated_daily_demand"))
    return paths


def plot_coverage(grid, actions, counts, folder, label="ISU base"):
    """Show projected observation weight, not raw cell counts or probabilities."""
    mass = np.asarray(counts).sum(axis=2)[:, 1:].T
    masked = np.ma.masked_where(mass <= 0, mass)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("0.90")
    step = grid[1] - grid[0]
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    image = ax.imshow(masked, origin="lower", aspect="auto", interpolation="nearest",
                      extent=[grid[0] - step / 2, grid[-1] + step / 2,
                              -0.5, len(actions) - 1.5], cmap=cmap,
                      vmin=0, vmax=max(float(mass.max()), 1))
    ax.set_yticks(np.arange(len(actions) - 1), [f"{dod:g}" for dod in actions[1:]])
    ax.set(xlabel="Initial damage d", ylabel="Applied DoD", xlim=(grid[0], grid[-1]),
            title=f"{label}: coverage of projected weekly observations")
    top = ax.secondary_xaxis("top", functions=(lambda x: 1 - x, lambda x: 1 - x))
    top.set_xlabel("State of health (SoH)")
    fig.colorbar(image, ax=ax, label="Total observation weight")
    note = "Gray: zero weight | DoD 0 and absorbing EOL are assumptions."
    if "imperial" in label.lower():
        note += " Intermediate DoDs are isotonic interpolations, not measured actions."
    fig.supxlabel(note, fontsize=9)
    return save_figure(fig, folder, "data_coverage")


def transition_rows(p, grid, states=(0.0, 0.10, 0.17)):
    """Select exact tensor rows at the closest grid nodes; do not interpolate."""
    return [(float(grid[i]), p[i]) for i in
            [int(np.argmin(abs(grid - damage))) for damage in states]]


def transition_limits(current, rows, grid):
    support = np.flatnonzero(np.any(rows > 0, axis=0))
    step = grid[1] - grid[0]
    left = max(0, current - step)
    right = min(grid[-1] + step / 2, grid[support[-1]] + step) if len(support) else grid[-1]
    return left, max(right, left + step)


def plot_transition_views(p, grid, actions, folder, period_days=7,
                          states=(0.0, 0.10, 0.17), label="ISU base"):
    """PMFs, heatmaps and bubbles for P[state, action, next_state].

    All views show the same exact tensor rows and a common probability scale.
    NaN rows remain missing; they are never replaced by zero probabilities.
    """
    p = np.asarray(p)
    grid = np.asarray(grid)
    actions = np.asarray(actions)
    if p.shape != (len(grid), len(actions), len(grid)):
        raise ValueError("Expected P[state, action, next_state]")
    selected = transition_rows(p, grid, states)
    paths = []
    note = f"Gray rows: no observations | DoD 0: assumed no degradation | {label}"
    scale = min(0.18, 0.4 * np.min(np.diff(actions)))

    fig, axes = plt.subplots(1, len(selected), figsize=(16.8, 6.2),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (current, rows) in zip(axes[0], selected):
        left, right = transition_limits(current, rows, grid)
        for a, dod in enumerate(actions):
            ax.axhline(dod, color="0.84", linewidth=0.7, zorder=0)
            if not np.isfinite(rows[a]).all():
                ax.axhspan(dod - 0.025, dod + scale, color="0.90", zorder=0)
                ax.text((left + right) / 2, dod + scale / 3, "No data",
                        ha="center", fontsize=8, color="0.4")
                continue
            nodes = np.flatnonzero(rows[a] > 0)
            heights = dod + rows[a, nodes] * scale
            ax.vlines(grid[nodes], dod, heights, color="#083B8C", linewidth=2)
            ax.scatter(grid[nodes], heights, color="#083B8C", s=20,
                       edgecolors="white", linewidths=0.3, zorder=3, clip_on=False)
            if len(nodes) <= 3:
                for node, height, probability in zip(nodes, heights, rows[a, nodes]):
                    if probability >= 0.0005:
                        ax.annotate(f"{probability:.1%}", (grid[node], height),
                                    xytext=(0, 5), textcoords="offset points",
                                    ha="center", fontsize=7)
        ax.set(xlim=(left, right), ylim=(-0.04, actions[-1] + scale + 0.06),
               xlabel="Next damage state d'",
               title=f"d = {current:.4f} | SoH = {1-current:.4f}")
        ax.set_yticks(actions)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.grid(axis="x", alpha=0.15)
    axes[0, 0].set_ylabel("Applied DoD (stems above each baseline)")
    fig.suptitle(f"{label}: {period_days:g}-day transition PMFs\n"
                 f"Common stem height = {scale:g} x probability", fontsize=13)
    fig.supxlabel(note, fontsize=9)
    paths.append(save_figure(fig, folder, "transition_pmf"))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.90")
    step = grid[1] - grid[0]
    fig, axes = plt.subplots(1, len(selected), figsize=(17, 5.6),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (current, rows) in zip(axes[0], selected):
        left, right = transition_limits(current, rows, grid)
        im = ax.imshow(np.ma.masked_invalid(rows), aspect="auto", origin="lower",
                       interpolation="nearest", cmap=cmap, vmin=0, vmax=1,
                       extent=[grid[0] - step / 2, grid[-1] + step / 2,
                               -0.5, len(actions) - 0.5])
        for a in np.flatnonzero(~np.isfinite(rows).all(axis=1)):
            ax.text((left + right) / 2, a, "No data", ha="center", fontsize=8, color="0.4")
        ax.set(xlim=(left, right), xlabel="Next damage state d'",
               title=f"d = {current:.4f} | SoH = {1-current:.4f}")
        ax.set_yticks(np.arange(len(actions)), [f"{dod:g}" for dod in actions])
    axes[0, 0].set_ylabel("Applied DoD")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Transition probability", shrink=0.9)
    fig.suptitle(f"{label}: {period_days:g}-day transition heatmaps", fontsize=13)
    fig.supxlabel(note, fontsize=9)
    paths.append(save_figure(fig, folder, "transition_heatmap"))

    fig, axes = plt.subplots(1, len(selected), figsize=(17, 5.6),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (current, rows) in zip(axes[0], selected):
        left, right = transition_limits(current, rows, grid)
        for a in np.flatnonzero(~np.isfinite(rows).all(axis=1)):
            ax.axhspan(actions[a] - 0.045, actions[a] + 0.045, color="0.90", zorder=0)
            ax.text((left + right) / 2, actions[a], "No data", ha="center",
                    va="center", fontsize=8, color="0.4")
        yy, xx = np.nonzero(rows > 0)
        probabilities = rows[yy, xx]
        dots = ax.scatter(grid[xx], actions[yy], s=600 * probabilities,
                          c=probabilities, cmap=cmap, vmin=0, vmax=1,
                          alpha=0.85, clip_on=False)
        ax.set(xlim=(left, right), ylim=(-0.08, actions[-1] + 0.08),
               xlabel="Next damage state d'",
               title=f"d = {current:.4f} | SoH = {1-current:.4f}")
        ax.set_yticks(actions)
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Applied DoD")
    fig.colorbar(dots, ax=axes.ravel().tolist(), label="Transition probability", shrink=0.9)
    fig.suptitle(f"{label}: {period_days:g}-day transition bubbles\n"
                 "Bubble area and color show probability", fontsize=13)
    fig.supxlabel(note, fontsize=9)
    paths.append(save_figure(fig, folder, "transition_bubbles"))
    return paths


# Exploratory mean-based isotonic figures; not used by the weekly ISU base run.
def plot_isu_dod(soh=0.86):
    folder = ROOT / "Data/Processed/ISU"
    base = pd.read_csv(folder / "base/dod_summary.csv")
    fitted = pd.read_csv(folder / "isotonic/curves.csv")
    estimates = pd.read_csv(folder / "isotonic/increments.csv")
    requested_soh = soh
    soh = float(base.loc[(base["soh_from"] - soh).abs().idxmin(), "soh_from"])
    base = base.loc[abs(base["soh_from"] - soh) < 1e-8].sort_values("dod")
    fitted = fitted.loc[abs(fitted["soh_from"] - soh) < 1e-8].sort_values("dod")
    estimates = estimates.loc[abs(estimates["soh_from"] - soh) < 1e-8].sort_values("dod")
    if base.empty or estimates.empty:
        raise ValueError(f"No complete experimental support near SoH = {soh}")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(base["dod"], base["delta_soh"], "o--", color="#4C78A8",
            markersize=6, linewidth=1.2, label="Base: interpolated matched-group means")
    ax.plot(fitted["dod"], fitted["delta_soh"], "-", color="#E17C05",
            linewidth=2, label="Isotonic fit + linear interpolation")
    positive = estimates.loc[estimates["dod"] > 0]
    ax.scatter(positive["dod"], positive["delta_soh"], color="#E17C05",
               marker="s", s=30, label="10 target DoDs", zorder=4)
    ax.scatter([0], [0], color="black", marker="*", s=110,
               label="Assumed anchor: DoD = 0, loss = 0", zorder=5)
    ax.set(xlabel="Nominal depth of discharge (DoD)",
           ylabel="SoH loss per 7 test days",
           title=f"ISU: degradation versus DoD at SoH = {soh:.4f}",
           xlim=(-0.02, 1.02), ylim=(0, None))
    ax.set_xticks([i / 10 for i in range(11)])
    ax.grid(True, color="0.90", linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend()
    fig.text(0.5, 0.01,
             "Within-cell interpolation in SoH | Equal means of 3 matched groups per DoD | Linear time scaling",
             ha="center", fontsize=8)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.15)
    folder = ROOT / "Output/Figures/ISU"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"dod_base_vs_isotonic_soh_{requested_soh:.2f}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_isu_soh_grid():
    table = pd.read_csv(ROOT / "Data/Processed/ISU/isotonic/increments.csv")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for dod, curve in table.groupby("dod"):
        if dod == 0:
            continue
        curve = curve.sort_values("soh_from")
        ax.plot(curve["soh_from"], curve["delta_soh"], label=f"DoD = {dod:.1f}")
    ax.set(xlabel="Initial state of health (SoH)", ylabel="SoH loss per 7 test days",
           title="ISU: isotonic DoD estimates across 100 SoH states", xlim=(1.0, 0.8))
    ax.grid(True, color="0.90", linestyle="--", linewidth=0.5)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    folder = ROOT / "Output/Figures/ISU"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "isotonic_all_soh.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")
