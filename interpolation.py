"""we want to interpolate the data into less points so we can compress them
this is possible due to the fact that data is suposedly smooth and continuous
even the derivative is continuous, so we can use interpolation to reduce the number of points
"""

# first we need to import the necessary libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load the exported event data in millimetres and millimetres per second.
project_path = r"C:\Users\medbe\OneDrive\Bureau\personal_project\linar_precise_machine_data_compression"
file_path = project_path + r"\explore_out\2kW_events_1000_samples.csv"
data = pd.read_csv(file_path)

required_columns = {
    "time_s",
    "velocity_mm_s",
    "position_relative_mm",
    "position_origin_mm",
}
missing_columns = required_columns.difference(data.columns)
if missing_columns:
    raise ValueError(f"Missing unit-labelled columns: {sorted(missing_columns)}")

time = data["time_s"].to_numpy(dtype=float)
velocity = data["velocity_mm_s"].to_numpy(dtype=float)
position = data["position_relative_mm"].to_numpy(dtype=float)
position_origin_mm = data["position_origin_mm"].to_numpy(dtype=float)
if not np.all(position_origin_mm == position_origin_mm[0]):
    raise ValueError("Expected one constant position origin for the event window.")

# The loaded arrays use these units throughout the interpolation script.
POSITION_UNIT = "mm"
VELOCITY_UNIT = "mm/s"

# Class A: strict, IT6-like position tolerance.
# The exported position steps are about 15-46 nm, so 1 um is realistic.
EPS_X_MM = 0.1 * 10**-3  # 0.1 um in mm
DELTA_V = 0.10
T_SEG_MAX_S = 0.20
EPS_V_ABS_MM_S = EPS_X_MM / T_SEG_MAX_S
velocity_tolerance = np.maximum(
    DELTA_V * np.abs(velocity),
    EPS_V_ABS_MM_S,
)

fig, (ax_velocity, ax_position) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
ax_velocity.plot(time, velocity)
ax_velocity.fill_between(
    time,
    velocity - velocity_tolerance,
    velocity + velocity_tolerance,
    alpha=0.2,
    label=f"Velocity tolerance: max({DELTA_V*100:.0f}% of |v|, {EPS_V_ABS_MM_S:g} mm/s)",
)
ax_velocity.set_title("Velocity vs Time")
ax_velocity.set_ylabel("Velocity (mm/s)")
ax_velocity.grid(True)
ax_velocity.legend()

ax_position.plot(time, position)
ax_position.fill_between(
    time,
    position - EPS_X_MM,
    position + EPS_X_MM,
    alpha=0.2,
    label=f"Position tolerance: ±{EPS_X_MM:g} mm",
)
ax_position.set_title(
    f"Position relative to start (origin: {position_origin_mm[0]:.6f} mm)"
)
ax_position.set_xlabel("Time (s)")
ax_position.set_ylabel("Relative position (mm)")
ax_position.grid(True)
ax_position.legend()

fig.tight_layout()
plt.show()


# interpolation functions
# helper functions for interpolation
# 1-estimate derivative
def estimate_first_derivative(x, y):
    """we are going to use the central difference method to estimate the derivative of the data points
    we are goinf to return the derivative at each point, except for the first and last points,
    where we will use the forward and backward difference methods respectively
    """
    # x:is the time array, y: is the position array
    n = len(x)
    dy_dx = np.zeros(n)
    for i in range(1, n - 1):
        dy_dx[i] = (y[i + 1] - y[i - 1]) / (x[i + 1] - x[i - 1])
    dy_dx[0] = (y[1] - y[0]) / (x[1] - x[0])
    dy_dx[n - 1] = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2])
    """the formulas used are:
    central difference: f'(x) = (f(x+h) - f(x-h)) / (2h)
    forward difference: f'(x) = (f(x+h) - f(x)) / h
    backward difference: f'(x) = (f(x) - f(x-h)) / h"""
    return dy_dx


def estimate_second_derivative(x, y):
    """we are going to use the central difference method to estimate the second derivative of the data points
    we are goinf to return the second derivative at each point, except for the first and last points,
    where we will use the forward and backward difference methods respectively
    """
    n = len(x)
    d2y_dx2 = np.zeros(n)
    for i in range(1, n - 1):
        d2y_dx2[i] = (y[i + 1] - 2 * y[i] + y[i - 1]) / (
            (x[i + 1] - x[i]) * (x[i] - x[i - 1])
        )
    d2y_dx2[0] = (y[2] - 2 * y[1] + y[0]) / ((x[2] - x[1]) * (x[1] - x[0]))
    d2y_dx2[n - 1] = (y[n - 1] - 2 * y[n - 2] + y[n - 3]) / (
        (x[n - 1] - x[n - 2]) * (x[n - 2] - x[n - 3])
    )
    """the formulas used are:
    central difference: f''(x) = (f(x+h) - 2f(x) + f(x-h)) / (h^2)
    forward difference: f''(x) = (f(x+2h) - 2f(x+h) + f(x)) / (h^2)
    backward difference: f''(x) = (f(x) - 2f(x-h) + f(x-2h)) / (h^2)"""
    return d2y_dx2


def _validate_lagrange_data(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        raise ValueError("x and y must be non-empty 1D arrays of equal length.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must contain only finite values.")
    if x.size > 1 and not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing.")
    return x, y


def interpolation_lagrange(x, y, indices):
    """Build normalized power-basis coefficients using selected sample indices."""
    x, y = _validate_lagrange_data(x, y)
    indices = np.asarray(indices)
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or indices.size == 0
    ):
        raise ValueError("indices must be a non-empty 1D array of integers.")
    if np.any(indices < 0) or np.any(indices >= x.size):
        raise ValueError("indices must refer to samples in x and y.")
    if np.unique(indices).size != indices.size:
        raise ValueError("indices must not contain duplicates.")

    indices = np.sort(indices)
    x_center = (x[0] + x[-1]) / 2.0
    x_scale = (x[-1] - x[0]) / 2.0 if x.size > 1 else 1.0
    normalized_x = (x - x_center) / x_scale
    coefficients = np.zeros(indices.size, dtype=float)

    for i, index_i in enumerate(indices):
        basis = np.polynomial.Polynomial([1.0])
        denominator = 1.0
        for j, index_j in enumerate(indices):
            if i == j:
                continue
            basis *= np.polynomial.Polynomial([-normalized_x[index_j], 1.0])
            denominator *= normalized_x[index_i] - normalized_x[index_j]
        coefficients += y[index_i] * basis.coef / denominator

    interpolated_y = evaluate_normalized_polynomial(x, coefficients, x_center, x_scale)
    error = np.abs(interpolated_y - y)
    total_error = np.sum(error)
    return coefficients, x_center, x_scale, indices, error, total_error


def interpolation_of_lagrange_chebyshev(x, y, n):
    """
    Select n Chebyshev-Lobatto sample indices and build their interpolant.
    """
    x, y = _validate_lagrange_data(x, y)
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= x.size:
        raise ValueError("n must be an integer between 1 and the number of samples.")

    target_x = -np.cos(np.linspace(0.0, np.pi, n))
    x_center = (x[0] + x[-1]) / 2.0
    x_scale = (x[-1] - x[0]) / 2.0 if x.size > 1 else 1.0
    normalized_x = (x - x_center) / x_scale
    available = np.ones(x.size, dtype=bool)
    selected_indices = []
    for target in target_x:
        candidates = np.flatnonzero(available)
        index = candidates[np.argmin(np.abs(normalized_x[candidates] - target))]
        selected_indices.append(index)
        available[index] = False
    return interpolation_lagrange(x, y, selected_indices)


def interpolation_of_lagrange_second_derivative(x, y, n):
    """
    Select the n samples with greatest absolute second derivative and interpolate.
    """
    x, y = _validate_lagrange_data(x, y)
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= x.size:
        raise ValueError("n must be an integer between 1 and the number of samples.")
    second_derivative = estimate_second_derivative(x, y)
    indices = np.argsort(np.abs(second_derivative))[-n:]
    # Always include the first and last samples for interpolation.
    indices[0] = 0
    indices[-1] = x[-1]
    return interpolation_lagrange(x, y, indices)


def evaluate_normalized_polynomial(x, coefficients, x_center, x_scale):
    """Evaluate normalized power-basis coefficients without interpolation nodes."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x_center) or not np.isfinite(x_scale) or x_scale <= 0:
        raise ValueError("x_center must be finite and x_scale must be positive.")
    normalized_x = (x - x_center) / x_scale
    return np.polynomial.Polynomial(coefficients)(normalized_x)


# splin problem is different from a total interpolation problem,
# because we actually chose how mant points we want to use to interpolate the data,
# and which points we want to use, so it is a double problem,
# we have to choose the points to use, and how many points to use,
# we are going to start with quadratic spline interpolation,
def interpolation_spline_quadratic(x, y, indices):
    """Build quadratic spline coefficients using selected sample indices."""
    x, y = _validate_lagrange_data(x, y)
    indices = np.asarray(indices)
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or indices.size < 2
    ):
        raise ValueError("indices must be a 1D array of at least two integers.")
    if np.any(indices < 0) or np.any(indices >= x.size):
        raise ValueError("indices must refer to samples in x and y.")
    if np.unique(indices).size != indices.size:
        raise ValueError("indices must not contain duplicates.")

    indices = np.sort(indices)
    n = indices.size - 1
    coefficients = np.zeros((n, 3), dtype=float)

    for i in range(n):
        idx0, idx1 = indices[i], indices[i + 1]
        x0, x1 = x[idx0], x[idx1]
        y0, y1 = y[idx0], y[idx1]
        h = x1 - x0
        if h <= 0:
            raise ValueError("x values must be strictly increasing.")
        coefficients[i, 0] = y0
        coefficients[i, 1] = (y1 - y0) / h
        coefficients[i, 2] = 0.0

    return coefficients, indices


def _select_n_in_segment(xs, ys, n, strategy):
    """Return n sorted indices within [0, xs.size-1] via chosen strategy."""
    m = xs.size
    if m <= n:
        return np.arange(m)

    if strategy == "chebyshev":
        target = -np.cos(np.linspace(0.0, np.pi, n))
        xc = (xs[0] + xs[-1]) / 2.0
        xsc = (xs[-1] - xs[0]) / 2.0
        norm = (xs - xc) / xsc
        available = np.ones(m, dtype=bool)
        chosen = []
        for t in target:
            cand = np.flatnonzero(available)
            i = cand[np.argmin(np.abs(norm[cand] - t))]
            chosen.append(int(i))
            available[i] = False
        return np.sort(np.array(chosen))

    if strategy in ("d1max", "d2max"):
        d = (
            estimate_first_derivative(xs, ys)
            if strategy == "d1max"
            else estimate_second_derivative(xs, ys)
        )
        forced = {0, m - 1}
        chosen = list(forced)
        for j in np.argsort(np.abs(d))[::-1]:
            if len(chosen) >= n:
                break
            if int(j) not in forced:
                chosen.append(int(j))
        return np.sort(np.array(chosen[:n]))

    raise ValueError(f"unknown strategy: {strategy}")


def _fit_lagrange_err(xs, ys, rel):
    """Max residual of the Lagrange fit through xs[rel], ys[rel] on the segment."""
    try:
        coeffs, xc, xsc, _, _, _ = interpolation_lagrange(xs, ys, rel)
        y_hat = evaluate_normalized_polynomial(xs, coeffs, xc, xsc)
        return float(np.max(np.abs(y_hat - ys)))
    except Exception:
        return np.inf


def select_indices_for_spline_normal(
    x,
    y,
    n,
    v=None,
    tol_x=None,
    n_max=None,
    strategies=("chebyshev", "d1max", "d2max"),
):
    """
    Split at velocity reversals (when v given), then within each reversal-to-
    reversal stretch grow consecutive segments of at least n samples while
    max|Lagrange(xs[rel]) - ys| <= tol_x. Each closed segment contributes n
    knot indices (chosen by the strategy) plus its right endpoint.

    Returns dict {strategy: sorted int array of indices into x}.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = x.size
    if n < 2:
        raise ValueError("n must be >= 2.")
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing.")
    if n_max is None:
        n_max = max(n, 4 * n)

    # ---- Phase 1: split at reversals ----
    if v is not None:
        v = np.asarray(v, dtype=float)
        bounds = [0]
        for i in range(1, m):
            if np.sign(v[i]) != np.sign(v[i - 1]):
                bounds.append(i)
        bounds.append(m - 1)
    else:
        bounds = [0, m - 1]

    segments = []
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        if b - a + 1 >= n or not segments:
            segments.append([a, b])
        else:
            segments[-1][1] = b  # merge short stretches backward
    segments = [tuple(s) for s in segments]

    # ---- Phase 2: streaming per strategy ----
    results = {}
    for strat in strategies:
        all_idx = [0]

        for a, b in segments:
            start = a
            while start < b:
                # minimum: n samples
                end = min(start + n - 1, b)

                if tol_x is None:
                    rel = _select_n_in_segment(
                        x[start : end + 1], y[start : end + 1], n, strat
                    )
                    all_idx.extend((start + rel).tolist())
                    start = end
                    continue

                # growth loop
                best_end = end
                cur = end
                while cur < b:
                    cur += 1
                    if cur - start + 1 < n:
                        continue
                    xs = x[start : cur + 1]
                    ys = y[start : cur + 1]
                    rel = _select_n_in_segment(xs, ys, n, strat)
                    err = _fit_lagrange_err(xs, ys, rel)
                    if err <= tol_x:
                        best_end = cur
                    else:
                        break

                rel = _select_n_in_segment(
                    x[start : best_end + 1], y[start : best_end + 1], n, strat
                )
                all_idx.extend((start + rel).tolist())
                all_idx.append(best_end)
                start = best_end

        results[strat] = np.unique(np.array(sorted(all_idx), dtype=int))

    return results
