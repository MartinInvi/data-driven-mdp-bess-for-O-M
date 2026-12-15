"""Historical UPM demand and a reproducible Monte Carlo bank for rewards."""

from pathlib import Path

import numpy as np
import pandas as pd


BUILDINGS = {"A": "L_1", "B": "General", "C": "L_Tot"}


def load_daily_demand(folder):
    """Energy [kWh] in the 14:00-15:00 window, as in the previous MDP."""
    series = []
    for building, column in BUILDINGS.items():
        path = folder / f"edificio_{building}_pro_power_2019.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        table = pd.read_csv(path, usecols=["date", "time", column])
        hour = table["time"].astype(str).str.startswith("14:")
        table = table.loc[hour].copy()
        table["date"] = pd.to_datetime(table["date"], errors="coerce")
        table[column] = pd.to_numeric(table[column], errors="coerce")
        table.loc[table[column] < 0, column] = np.nan
        grouped = table.groupby("date")[column].agg(["mean", "count"])
        energy = grouped["mean"].where(grouped["count"] >= 48) / 1000.0
        series.append(energy.rename(building))
    dates = pd.date_range(min(s.index.min() for s in series),
                          max(s.index.max() for s in series), freq="D")
    total = np.zeros(len(dates), dtype=float)
    for s in series:
        s = s.reindex(dates)
        medians = s.groupby(s.index.dayofweek).median()
        missing = s.isna()
        s.loc[missing] = [medians.loc[date.dayofweek] for date in s.index[missing]]
        if s.isna().any():
            raise ValueError("Demand has missing days after imputation")
        total += s.to_numpy(dtype=float)
    if np.any(total < 0) or not np.all(np.isfinite(total)):
        raise ValueError("Demand must be nonnegative and finite")
    return total


class DemandBank:
    def __init__(self, samples):
        self.samples = np.asarray(samples, dtype=float)
        if self.samples.ndim != 2 or self.samples.shape[0] < 1:
            raise ValueError("Demand bank must be scenarios x days")
        if not np.all(np.isfinite(self.samples)) or np.any(self.samples < 0):
            raise ValueError("Demand samples must be finite and nonnegative")
        self.sorted = np.sort(self.samples, axis=0)
        self.prefix = np.vstack((np.zeros(self.samples.shape[1]),
                                 np.cumsum(self.sorted, axis=0)))
        self.mean = self.samples.mean(axis=0)

    def expected_served(self, capacity, day):
        """E[min(D, C)] using sorted Monte Carlo demand, without new sampling."""
        c = np.asarray(capacity, dtype=float)
        if np.any(c < 0) or not np.all(np.isfinite(c)):
            raise ValueError("Capacity must be finite and nonnegative")
        count = np.searchsorted(self.sorted[:, day], c, side="right")
        served = (self.prefix[count, day] +
                  (self.samples.shape[0] - count) * c) / self.samples.shape[0]
        return served


def make_demand_bank(daily, scenarios=5000, days=7, seed=42):
    """Monte Carlo with the nine-state daily Markov model of the earlier MDP.

    Each simulated week starts on a Monday. Transition probabilities depend
    on whether the *next* day is a weekday or weekend. Values are drawn from
    observed demand within the selected state and day type.
    """
    daily = np.asarray(daily, dtype=float)
    if (daily.ndim != 1 or len(daily) < 2 or days < 1 or scenarios < 1 or
            not np.all(np.isfinite(daily)) or np.any(daily < 0)):
        raise ValueError("Invalid historical demand or simulation size")
    n_states = 9
    edges = np.linspace(daily.min(), daily.max(), n_states + 1)
    states = np.digitize(daily, edges[1:-1]).astype(int)
    # The source CSVs cover 2019; January 1, 2019 was a Tuesday.
    historical_weekend = (np.arange(len(daily)) + 1) % 7 >= 5
    marginal = np.bincount(states, minlength=n_states) / len(states)

    counts_global = np.zeros((n_states, n_states), dtype=int)
    counts_weekday = np.zeros_like(counts_global)
    counts_weekend = np.zeros_like(counts_global)
    for k in range(len(states) - 1):
        i, j = states[k], states[k + 1]
        counts_global[i, j] += 1
        (counts_weekend if historical_weekend[k + 1] else counts_weekday)[i, j] += 1

    def normalized(counts, fallback=None):
        result = np.empty((n_states, n_states), dtype=float)
        for i in range(n_states):
            if counts[i].sum():
                result[i] = counts[i] / counts[i].sum()
            elif fallback is not None and fallback[i].sum():
                result[i] = fallback[i]
            else:
                result[i] = marginal
        return result

    p_global = normalized(counts_global)
    p_weekday = normalized(counts_weekday, p_global)
    p_weekend = normalized(counts_weekend, p_global)
    pools = [[daily[(states == i) & (historical_weekend == is_weekend)]
              for i in range(n_states)] for is_weekend in (False, True)]
    global_pools = [daily[states == i] for i in range(n_states)]
    initial_weekday = np.bincount(states[~historical_weekend],
                                  minlength=n_states).astype(float)
    initial_weekday /= initial_weekday.sum()

    rng = np.random.default_rng(seed)
    samples = np.empty((scenarios, days), dtype=float)
    for week in range(scenarios):
        state = int(rng.choice(n_states, p=initial_weekday))
        pool = pools[0][state] if len(pools[0][state]) else global_pools[state]
        samples[week, 0] = float(rng.choice(pool)) if len(pool) else float(
            (edges[state] + edges[state + 1]) / 2)
        for day in range(1, days):
            is_weekend = day % 7 >= 5  # simulated first day is Monday
            matrix = p_weekend if is_weekend else p_weekday
            state = int(rng.choice(n_states, p=matrix[state]))
            pool = pools[is_weekend][state]
            if not len(pool):
                pool = global_pools[state]
            samples[week, day] = float(rng.choice(pool)) if len(pool) else float(
                (edges[state] + edges[state + 1]) / 2)
    return DemandBank(samples)


def expected_daily_reward(bank, capacity, day, price, penalty):
    served = float(bank.expected_served(capacity, day))
    return price * served - penalty * (float(bank.mean[day]) - served)


def main():
    """Generate demand figures using paths relative to the repository root."""
    import argparse

    if __package__:
        from .plots import plot_demand
    else:
        from plots import plot_demand

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", type=Path,
                        default=root / "Data" / "Raw" / "Demand")
    parser.add_argument("--output-folder", type=Path,
                        default=root / "Output" / "Figures" / "Demand")
    parser.add_argument("--scenarios", type=int, default=5000)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    daily = load_daily_demand(args.data_folder)
    bank = make_demand_bank(daily, scenarios=args.scenarios,
                            days=args.days, seed=args.seed)
    plot_demand(bank.samples, args.output_folder, args.seed)
    print(f"Saved demand figures to {args.output_folder.resolve()}")


if __name__ == "__main__":
    main()
