"""Linear, elbow (codo), and tanh battery resale curves in USD.

All curves start at battery_cost and end at zero at d_max. Nonlinear curves
match the segment losses and SoH breakpoints defined in parameters.py.

Example, with src on the Python path:
    from data_driven_mdp_bess.resale import resale_value
    values = resale_value(grid, 6300.0, 0.2, curve="codo")
"""

import numpy as np

if __package__:
    from . import parameters as par
else:
    import parameters as par


CURVES = ("linear", "codo", "tanh")


def tanh_terms(d, d_max, plateaus, final_step):
    width = (1 - plateaus[0]) / 3
    terms = [np.tanh(d / width) / np.tanh(d_max / width), d / d_max]
    if final_step:
        width = (plateaus[1] - (1 - d_max)) / 3
        terms.append(1 - np.tanh((d_max - d) / width) / np.tanh(d_max / width))
    return np.stack(terms)


def resale_value(d, battery_cost, d_max, curve="linear"):
    """Evaluate the selected curve; scalar and array inputs keep their shape."""
    d = np.asarray(d, dtype=float)
    if (not np.isfinite(battery_cost) or battery_cost <= 0 or
            not np.isfinite(d_max) or not 0 < d_max < 1 or
            not np.isfinite(d).all()):
        raise ValueError("Expected finite damage, positive cost, and 0 < d_max < 1")
    if curve not in CURVES:
        raise ValueError(f"Unknown resale curve {curve!r}; choose from {CURVES}")
    d = np.clip(d, 0, d_max)
    if curve == "linear":
        return battery_cost * (1 - d / d_max)

    final_step = curve == "tanh"
    n_terms = 3 if final_step else 2
    plateaus = np.asarray(par.MESETA, dtype=float)
    if (plateaus.shape != (2,) or not np.isfinite(plateaus).all() or
            not 1 - d_max < plateaus[0] < 1 or
            (final_step and not 1 - d_max < plateaus[1] < plateaus[0])):
        raise ValueError("Resale SoH breakpoints must lie inside the operating range")
    losses = np.asarray(par.CAIDAS[curve], dtype=float)
    if (losses.shape != (n_terms,) or not np.isfinite(losses).all() or
            np.any(losses < 0) or not np.isclose(losses.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("Resale segment losses must be nonnegative and sum to one")

    borders = np.r_[0, 1 - plateaus[:n_terms - 1], d_max]
    basis = tanh_terms(borders, d_max, plateaus, final_step)
    weights = np.linalg.solve(np.diff(basis, axis=1).T, losses)
    loss = np.einsum("i,i...->...", weights, tanh_terms(d, d_max, plateaus, final_step))
    values = np.clip(battery_cost * (1 - loss), 0, battery_cost)
    # Remove roundoff at the endpoints, including tiny negative EOL values.
    return np.where(d == 0, battery_cost, np.where(d == d_max, 0.0, values))


def reventa(d, d_max, curva, precio):
    """Keep the original argument order available for existing scripts."""
    return resale_value(d, precio, d_max, curve=curva)


if __name__ == "__main__":
    soh = np.array([1.0, 0.99, 0.98, 0.95, 0.90, 0.865, 0.85, 0.80])
    print("SoH     linear [USD]   codo [USD]   tanh [USD]")
    for s in soh:
        values = [float(resale_value(1 - s, par.C_B, par.D_MAX, curve)) for curve in CURVES]
        print(f"{s:.3f}  {values[0]:12.2f} {values[1]:12.2f} {values[2]:12.2f}")
