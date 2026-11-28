"""
interp_utils.py — Data loading, tolerances, validation, derivative estimators.

Everything here is meant to be imported by interpolation.py or
compression.py.  No scipy; numpy only.
"""

import numpy as np
import pandas as pd

# ---- constants ----
POSITION_UNIT = "mm"
VELOCITY_UNIT = "mm/s"
EPS_X_MM = 0.1e-3  # 0.1 um position tolerance
DELTA_V = 0.10  # 10 % velocity tolerance
T_SEG_MAX_S = 0.20  # characteristic segment time
EPS_V_ABS_MM_S = EPS_X_MM / T_SEG_MAX_S

# ---- degree caps (Vandermonde & Runge safety) ----
# inter_util.py

SEGMENT_MIN_KNOTS = {
    "lagrange": 1,
    "quadratic": 2,
    "cubic": 2,
    "cubic_nak": 2,  # <--- Add this
    "hermite": 2,
}


def load_event_data(file_path):
    """
    Load the exported event CSV.
    Returns dict with keys: time, velocity, position, position_origin.
    Raises on missing columns or non-constant origin.
    """
    data = pd.read_csv(file_path)
    required = {"time_s", "velocity_mm_s", "position_relative_mm", "position_origin_mm"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    time = data["time_s"].to_numpy(dtype=float)
    velocity = data["velocity_mm_s"].to_numpy(dtype=float)
    position = data["position_relative_mm"].to_numpy(dtype=float)
    origin = data["position_origin_mm"].to_numpy(dtype=float)
    if not np.all(origin == origin[0]):
        raise ValueError("position_origin_mm is not constant over the window.")
    validate_signal(time, position, velocity)
    return {
        "time": time,
        "velocity": velocity,
        "position": position,
        "position_origin": origin[0],
    }


def validate_signal(x, y, v=None):
    """Strict validation: 1D, finite, strictly increasing x, equal lengths."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be 1D arrays of equal length.")
    if x.size < 2:
        raise ValueError("need at least 2 samples.")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must be finite.")
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing.")
    if v is not None:
        v = np.asarray(v, dtype=float)
        if v.size != x.size:
            raise ValueError("v must have same length as x.")
        if not np.all(np.isfinite(v)):
            raise ValueError("v must be finite.")


def compute_velocity_tolerance(velocity):
    """Tolerance = max(10% of |v|, EPS_X / T_SEG_MAX). Elementwise."""
    return np.maximum(DELTA_V * np.abs(velocity), EPS_V_ABS_MM_S)


# ---- derivative estimators (used only to *seed* knot selection) ----


def estimate_first_derivative(x, y):
    """Central difference inside, one-sided at the two endpoints."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    d = np.zeros(n)
    for i in range(1, n - 1):
        d[i] = (y[i + 1] - y[i - 1]) / (x[i + 1] - x[i - 1])
    d[0] = (y[1] - y[0]) / (x[1] - x[0])
    d[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return d


def estimate_second_derivative(x, y):
    """Second central difference inside, one-sided (3-point) at endpoints."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 3:
        return np.zeros(n)
    d = np.zeros(n)
    for i in range(1, n - 1):
        d[i] = (y[i + 1] - 2 * y[i] + y[i - 1]) / (
            (x[i + 1] - x[i]) * (x[i] - x[i - 1])
        )
    d[0] = (y[2] - 2 * y[1] + y[0]) / ((x[2] - x[1]) * (x[1] - x[0]))
    d[-1] = (y[-1] - 2 * y[-2] + y[-3]) / ((x[-1] - x[-2]) * (x[-2] - x[-3]))
    return d
