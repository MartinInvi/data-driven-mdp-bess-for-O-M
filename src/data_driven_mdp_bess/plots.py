"""PNG figures for the weekly BESS policy, economics and simulated operation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_figure(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def soh_axis(ax, grid):
    ax.set_xlim(1 - grid[0], 1 - grid[-1])
    ax.set_xlabel("State of health (SoH)")
    ax.grid(alpha=0.2)
    top = ax.secondary_xaxis("top", functions=(lambda x: 1 - x, lambda x: 1 - x))
    top.set_xlabel("Damage d")


def shade_replacement(ax, grid, policy, actions):
    """Shade all replacement intervals, including disconnected regions."""
    edges = np.r_[grid[0], (grid[:-1] + grid[1:]) / 2, grid[-1]]
    indices = np.flatnonzero(policy == len(actions))
    first = True
    for segment in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if not len(segment):
            continue
        ax.axvspan(1 - edges[segment[0]], 1 - edges[segment[-1] + 1],
                   color="#C93333", alpha=0.15,
                   label="Replace" if first else None)
        first = False


def plot_optimal_policy(grid, actions, policy, folder, label="",
                       filename="optimal_policy_soh"):
    grid, actions, policy = np.asarray(grid), np.asarray(actions), np.asarray(policy)
    chosen = np.full(len(grid), np.nan)
    operating = policy < len(actions)
    chosen[operating] = actions[policy[operating]]
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    shade_replacement(ax, grid, policy, actions)
    ax.step(1 - grid, chosen, where="mid", color="#085F9E", linewidth=1.5)
    ax.scatter(1 - grid[operating], chosen[operating], s=16,
               color="#085F9E", label="Optimal DoD")
    ax.set(ylabel="Applied DoD", ylim=(-0.05, 1.05),
           title=f"Optimal weekly policy | {label}")
    ax.set_yticks(actions)
    soh_axis(ax, grid)
    ax.legend()
    return save_figure(fig, folder, filename)


def plot_optimal_value(grid, value, folder, label=""):
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.plot(1 - grid, value, color="#085F9E", linewidth=1.8)
    ax.set(ylabel="Expected discounted value [USD]",
           title=f"Optimal value of the weekly MDP | {label}")
    soh_axis(ax, grid)
    return save_figure(fig, folder, "optimal_value_soh")


def plot_resale(grid, resale_values, policy, actions, folder, label=""):
    """Use exactly the resale vector supplied to the replacement rewards."""
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    shade_replacement(ax, grid, policy, actions)
    ax.plot(1 - grid, resale_values, color="#085F9E", linewidth=2,
            label="Resale value used in rewards")
    ax.axhline(resale_values[0], color="0.45", linestyle="--", linewidth=1,
               label="New battery cost")
    replacement = np.flatnonzero(policy == len(actions))
    if len(replacement):
        ax.scatter(1 - grid[replacement], resale_values[replacement],
                   color="#C93333", s=18, zorder=3)
    ax.set(ylabel="Resale value [USD]", title=f"Resale and replacement regions | {label}")
    soh_axis(ax, grid)
    ax.legend()
    return save_figure(fig, folder, "resale_curve_and_sale_point")


def plot_evaluation_table(report, folder, label=""):
    """Compare policies evaluated by policy_report(), without an informed case."""
    rows = []
    for name, value in report.items():
        policy_label = "Optimal" if name == "optimal" else f"Fixed DoD {name.removeprefix('fixed_')}"
        rows.append([policy_label, f"{value:,.2f}", f"{report['optimal'] - value:,.2f}"])
    fig, ax = plt.subplots(figsize=(10, max(3, 0.45 * len(rows) + 1.5)),
                            layout="constrained")
    ax.axis("off")
    table = ax.table(cellText=rows,
                     colLabels=["Policy", "Value at SoH = 1 [USD]", "Gap to optimal [USD]"],
                     cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)
    for column in range(3):
        table[1, column].set_facecolor("#E5F1FA")
    ax.set_title(f"Weekly policy evaluation | {label}", pad=16)
    fig.supxlabel("Fixed DoD policies replace at EOL or when their action lacks data.", fontsize=9)
    return save_figure(fig, folder, "policy_evaluation_table")


def plot_policy_energy_balance(trajectory, folder, seed, label="", window_weeks=None):
    """Actual daily service summed by week; weekly netting is not used as service."""
    n_weeks = len(trajectory["demand"])
    if window_weeks is not None:
        n_weeks = min(n_weeks, window_weeks)
    if n_weeks < 1:
        raise ValueError("At least one simulated week is required")
    weeks = np.arange(1, n_weeks + 1)
    demand = np.asarray(trajectory["demand"])[:n_weeks]
    served = np.asarray(trajectory["served"])[:n_weeks]
    discharged = np.asarray(trajectory["discharged"])[:n_weeks]
    deficit = np.asarray(trajectory["deficit"])[:n_weeks]
    surplus = np.asarray(trajectory["surplus"])[:n_weeks]
    replacement = np.asarray(trajectory["replacement"], dtype=bool)[:n_weeks]
    if (not np.allclose(demand, served + deficit) or
            not np.allclose(discharged, served + surplus)):
        raise ValueError("Weekly energy accounting does not close")

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1, 1]}, layout="constrained")
    ax = axes[0]
    ax.bar(weeks, served, width=1, color="#5EBD82", alpha=0.65,
           label="Served (sum of daily service)")
    ax.bar(weeks, deficit, bottom=served, width=1, color="#E25A63", alpha=0.5,
           label="Unmet demand (sum of daily deficits)")
    ax.step(weeks, demand, where="mid", color="#24558A", linewidth=0.9, label="Demand")
    ax.step(weeks, discharged, where="mid", color="#B87513", linestyle="--",
            linewidth=1, label="Discharged (served + surplus)")
    ax.set_ylabel("Energy [kWh/week]")
    ax.legend(loc="upper right", fontsize=8, ncol=2)

    dod = np.asarray(trajectory["dod"], dtype=float)[:n_weeks].copy()
    dod[replacement] = np.nan
    axes[1].step(weeks, dod, where="mid", color="#085F9E", linewidth=1.5,
                 label="Applied DoD")
    axes[1].set(ylabel="Applied DoD", ylim=(-0.05, 1.05))
    soh = np.r_[trajectory["soh_start"][0], np.asarray(trajectory["soh_end"])[:n_weeks]]
    axes[2].plot(np.arange(n_weeks + 1) + 0.5, soh, color="#744C9E", linewidth=1.3,
                 label="SoH at week boundaries")
    axes[2].set(ylabel="State of health", xlabel="Week")
    for axis in axes:
        for k, week in enumerate(weeks[replacement]):
            axis.axvspan(week - 0.5, week + 0.5, color="0.4", alpha=0.18,
                         label="Replacement week" if k == 0 else None)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_xlim(0.5, n_weeks + 0.5)
    tick_step = max(1, int(np.ceil(n_weeks / 10)))
    axes[2].set_xticks(np.unique(np.r_[1, np.arange(tick_step, n_weeks + 1, tick_step), n_weeks]))
    fig.suptitle(f"Simulated weekly operation | {label} | seed {seed}", fontsize=13)
    fig.supxlabel(f"Total unmet demand = {deficit.sum():,.1f} kWh | "
                  f"Total surplus discharge = {surplus.sum():,.1f} kWh", fontsize=9)
    name = "optimal_policy_energy_balance" if window_weeks is None else "optimal_policy_energy_balance_zoom"
    return save_figure(fig, folder, name)


def plot_expected_damage(weekly_p, grid, actions, policy, folder, label=""):
    """Plot weekly expected damage, bridging only internal support gaps."""
    weekly_p = np.asarray(weekly_p)
    if weekly_p.shape != (len(grid), len(actions), len(grid)):
        raise ValueError("Expected the operating kernel without replacement")
    valid = np.isfinite(weekly_p).all(axis=2)
    expected = np.einsum("iaj,j->ia", np.nan_to_num(weekly_p, nan=0), grid) - grid[:, None]
    expected[~valid] = np.nan
    expected[-1, 1:] = np.nan  # Positive operation is unavailable at EOL.
    # IMPERIAL has a few isolated unsupported damage states at the start of
    # life. Interpolate those holes for a readable curve, without changing the
    # transition tensor or extrapolating beyond the supported range.
    for action_index in range(len(actions)):
        supported = np.flatnonzero(np.isfinite(expected[:, action_index]))
        if len(supported) < 2:
            continue
        first, last = supported[0], supported[-1]
        inside = np.arange(first, last + 1)
        expected[inside, action_index] = np.interp(
            grid[inside], grid[supported], expected[supported, action_index])
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for a, dod in enumerate(actions):
        ax.plot(1 - grid, expected[:, a], linewidth=1.2, label=f"DoD {dod:g}")
    chosen = np.flatnonzero(policy < len(actions))
    ax.scatter(1 - grid[chosen], expected[chosen, policy[chosen]], s=12,
               color="black", zorder=4, label="Optimal operating action")
    shade_replacement(ax, grid, policy, actions)
    ax.set(ylabel="Expected damage increase per week",
           title=f"Expected weekly degradation by action | {label}")
    soh_axis(ax, grid)
    ax.legend(fontsize=8, ncol=2)
    fig.supxlabel(
        "Internal support gaps are interpolated for display; unsupported edges are omitted. "
        "Replacement is shaded.", fontsize=9)
    return save_figure(fig, folder, "expected_damage")
