"""
compression.py — Velocity-first compressor, decompressor, method comparison.

STORAGE MODEL
─────────────
We fit VELOCITY v(t), not position. The compressed representation is:

    x0          : 1 float   (initial relative position at t0)
    t0          : 1 float   (initial time — needed for integration start)
    origin      : 1 float   (absolute machine origin, for absolute decoding)
    segments    : list of {t_knots, v_knots [, a_knots]}

Each segment stores N knot pairs (t, v) [+ (a) for hermite]. Position
is obtained at decompression time by integrating each segment's fit
and chaining x across segment boundaries. NOTHING ELSE is stored.

Total floats = 3 (x0, t0, origin) + Σ stored_floats(fit_i)

WHY THIS CHANGES EVERYTHING
───────────────────────────
Pointwise velocity error does NOT bound position error. If the fit's
velocity residual is biased (mean ≠ 0 over a segment), the integral
grows linearly across that segment. Over N segments, drift accumulates.
Two fits with identical max|v̂−v| can have completely different position
outcomes — one oscillating (drift cancels), one biased (drift grows).

Consequences for design:
  - _grow_segment closes on max|∫v̂ − pos| ≤ tol_x, not just |v̂−v| ≤ vel_tol.
  - Compression uses a SELF-CONSISTENT x_cursor: each segment's start
    position is the PREVIOUS segment's integrated end, not ground truth.
  - Comparison table reports amplification A = err_x / (err_v · T).
    A ≈ 1 → residual is one-signed → position error is inevitable.
    A ≪ 1 → residual oscillates → integration cancels → position is safe.

KINDS
─────
  lagrange  : global velocity polynomial (n coeffs)
  quadratic : C^1 piecewise quadratic on velocity
  cubic     : C^2 piecewise cubic, NATURAL BC (m₀=m_{n-1}=0)
  cubic_nak : C^2 piecewise cubic, NOT-A-KNOT BC (no boundary assumption)
  hermite   : C^1 cubic on velocity with knot acceleration
"""

import numpy as np
from inter_util import (
    compute_velocity_tolerance,
    estimate_first_derivative,
    SEGMENT_MIN_KNOTS,
)
from interp_kernels import (
    SELECTORS,
    fit,
    evaluate,
    stored_floats,
)
from integration import integrate, integrate_segmented

# ============================================================
# SEGMENT HELPERS
# ============================================================


def _split_at_reversals(v):
    bounds = [0]
    for i in range(1, v.size):
        if np.sign(v[i]) != np.sign(v[i - 1]):
            bounds.append(i)
    bounds.append(v.size - 1)
    return bounds


def _fit_segment(kind, scheme, n, ts, vs, accel=None):
    rel = SELECTORS[scheme](ts, vs, n)
    tk, vk = ts[rel], vs[rel]
    ak = accel[rel] if (kind == "hermite" and accel is not None) else None
    return fit(kind, tk, vk, ak), rel


def _grow_segment(
    t, pos, v, kind, scheme, n, start, b, tol_x, vel_tol, x_cursor, accel_full=None
):
    end_min = min(start + n - 1, b)
    if end_min >= b:
        return b

    best = end_min
    cur = end_min
    while cur < b:
        cur += 1
        ts = t[start : cur + 1]
        vs = v[start : cur + 1]
        ps = pos[start : cur + 1] if pos is not None else None

        accel_slice = accel_full[start : cur + 1] if accel_full is not None else None
        try:
            rel = SELECTORS[scheme](ts, vs, n)
            tk, vk = ts[rel], vs[rel]
            ak = (
                accel_slice[rel]
                if (kind == "hermite" and accel_slice is not None)
                else None
            )
            f = fit(kind, tk, vk, ak)
            vh = evaluate(f, ts, 0)
            err_v_norm = float(np.max(np.abs(vh - vs) / vel_tol[start : cur + 1]))
        except (ValueError, np.linalg.LinAlgError):
            break

        if err_v_norm > 1.0:
            break

        if ps is None:
            best = cur
            continue

        try:
            xh = integrate(f, ts, ts[0], x_cursor)
            drift = float(np.max(np.abs(xh - ps)))
        except (ValueError, np.linalg.LinAlgError):
            break

        if drift > tol_x:
            break

        best = cur

    return best


# ============================================================
# COMPRESS
# ============================================================


def compress(
    t, v, kind, scheme, n, position=None, tol_x=None, vel_tol=None, origin=0.0
):
    """
    Build a compressed velocity representation.
    """
    # --- Input Validation ---
    if not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer.")

    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    if t.ndim != 1 or v.ndim != 1 or t.shape != v.shape:
        raise ValueError("t and v must be 1D arrays of equal length.")
    if not np.all(np.diff(t) > 0):
        raise ValueError("t must be strictly increasing.")
    if kind not in SEGMENT_MIN_KNOTS:
        raise ValueError(f"unknown kind {kind}")
    if n < SEGMENT_MIN_KNOTS[kind]:
        raise ValueError(f"{kind} needs n >= {SEGMENT_MIN_KNOTS[kind]}")

    if position is not None:
        pos = np.asarray(position, dtype=float)
        if pos.shape != t.shape:
            raise ValueError("position must match t length.")
        if tol_x is None:
            raise ValueError("tol_x is required if position is provided.")
    else:
        pos = None

    if vel_tol is not None:
        vel_tol = np.asarray(vel_tol, dtype=float)
        if vel_tol.shape != t.shape:
            raise ValueError("vel_tol must match t length.")
        if np.any(vel_tol <= 0):
            raise ValueError("vel_tol must be strictly positive.")

    # --- Setup ---
    x0 = float(pos[0]) if pos is not None else 0.0
    t0 = float(t[0])

    if kind == "lagrange":
        rel = SELECTORS[scheme](t, v, n)
        f = fit(kind, t[rel], v[rel])
        return {
            "kind": kind,
            "scheme": scheme,
            "n": n,
            "x0": x0,
            "t0": t0,
            "origin": float(origin),
            "n_knots": int(rel.size),
            "n_floats": int(3 + stored_floats(f)),
            "segments": [{"coeffs": f["coeffs"], "tc": f["tc"], "tsc": f["tsc"]}],
        }

    # --- Splines ---
    accel_full = estimate_first_derivative(t, v) if kind == "hermite" else None
    bounds = _split_at_reversals(v)
    segments = []
    x_cursor = x0

    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        start = a
        while start < b:
            end = _grow_segment(
                t,
                pos,
                v,
                kind,
                scheme,
                n,
                start,
                b,
                tol_x,
                vel_tol,
                x_cursor,
                accel_full,
            )
            ts = t[start : end + 1]
            vs = v[start : end + 1]
            accel_slice = (
                accel_full[start : end + 1] if accel_full is not None else None
            )
            f, rel = _fit_segment(kind, scheme, n, ts, vs, accel_slice)
            abs_idx = start + rel

            seg = {"t_knots": t[abs_idx].copy(), "v_knots": v[abs_idx].copy()}
            if kind == "hermite":
                seg["a_knots"] = (
                    accel_full[abs_idx].copy()
                    if accel_full is not None
                    else np.gradient(seg["v_knots"], seg["t_knots"])
                )

            x_cursor = float(integrate(f, np.array([ts[-1]]), ts[0], x_cursor)[0])
            segments.append(seg)
            start = end

    n_knots = sum(s["t_knots"].size for s in segments)
    n_floats = 3  # x0 + t0 + origin
    for s in segments:
        n_floats += (3 if kind == "hermite" else 2) * s["t_knots"].size

    return {
        "kind": kind,
        "scheme": scheme,
        "n": n,
        "x0": x0,
        "t0": t0,
        "origin": float(origin),
        "n_knots": int(n_knots),
        "n_floats": int(n_floats),
        "segments": segments,
    }


# ============================================================
# DECOMPRESS
# ============================================================


def decompress(comp, t_query):
    """
    Return (x_hat, v_hat) at t_query.
    Raises ValueError if t_query is outside the original data window.
    """
    tq = np.atleast_1d(np.asarray(t_query, dtype=float))

    # Boundary check
    t_start = comp["t0"]
    last_seg = comp["segments"][-1]
    if "t_knots" in last_seg:
        t_end = last_seg["t_knots"][-1]
    else:
        # Lagrange stores center/scale, not knots. t_end = center + scale.
        t_end = last_seg["tc"] + last_seg["tsc"]

    if np.any(tq < t_start - 1e-12) or np.any(tq > t_end + 1e-12):
        raise ValueError(
            f"Query times must be within the original window "
            f"[{t_start:.4f}, {t_end:.4f}]"
        )

    v_hat = np.zeros_like(tq)
    x0 = comp["x0"]

    if comp["kind"] == "lagrange":
        s = comp["segments"][0]
        f = {"kind": "lagrange", "coeffs": s["coeffs"], "tc": s["tc"], "tsc": s["tsc"]}
        v_hat[:] = evaluate(f, tq, 0)
        x_hat = integrate(f, tq, comp["t0"], x0)
        return x_hat, v_hat

    fits = []
    for s in comp["segments"]:
        ak = s.get("a_knots")
        fits.append(fit(comp["kind"], s["t_knots"], s["v_knots"], ak))

    for si, (s, f) in enumerate(zip(comp["segments"], fits)):
        tk = s["t_knots"]
        left, right = tk[0], tk[-1]
        mask = ((tq >= left) if si == 0 else (tq > left)) & (tq <= right)
        if mask.any():
            v_hat[mask] = evaluate(f, tq[mask], 0)

    x_hat = integrate_segmented(fits, tq, comp["t0"], x0, method="analytic")
    return x_hat, v_hat


# ============================================================
# EVALUATION & COMPARISON
# ============================================================


def _evaluate_compression(comp, t, position, v, tol_x, vel_tol):
    x_hat, v_hat = decompress(comp, t)
    err_v_norm = float(np.max(np.abs(v_hat - v) / vel_tol))
    err_v_abs = float(np.max(np.abs(v_hat - v)))
    err_x = float(np.max(np.abs(x_hat - position)))
    T = float(t[-1] - t[0])
    denom = max(err_v_abs * T, 1e-30)
    amp = err_x / denom
    return {
        "err_x": err_x,
        "err_v": err_v_norm,
        "err_v_abs": err_v_abs,
        "amp": amp,
        "ok": (err_x <= tol_x) and (err_v_norm <= 1.0),
    }


def compress_to_tolerance(t, position, v, kind, scheme, tol_x, vel_tol, n_range=None):
    """
    Smallest n (knots per segment) that meets BOTH tolerances.
    No degree cap — searches until it finds a fit or runs out of points.
    """
    if n_range is None:
        # Go all the way up to the total number of samples
        n_range = range(SEGMENT_MIN_KNOTS[kind], len(t) + 1)

    for n in n_range:
        try:
            comp = compress(
                t, v, kind, scheme, n, position=position, tol_x=tol_x, vel_tol=vel_tol
            )
            if comp["n_knots"] == 0:
                continue
            m = _evaluate_compression(comp, t, position, v, tol_x, vel_tol)
            if m["ok"]:
                comp["metrics"] = m
                return comp
        except (ValueError, np.linalg.LinAlgError):
            continue
    return None


def compare_all(t, position, v, tol_x, vel_tol):
    kinds = ["lagrange", "quadratic", "cubic", "cubic_nak", "hermite"]
    schemes = ["chebyshev", "d1max", "d2max"]
    results = []

    header = (
        f"{'kind':<11}{'scheme':<12}{'n':>3}{'knots':>7}{'floats':>8}"
        f"{'ratio':>7}{'err_x/tol':>11}{'err_v/tol':>11}{'amp':>7}"
    )
    print(header)
    print("-" * len(header))

    for kind in kinds:
        for scheme in schemes:
            comp = compress_to_tolerance(t, position, v, kind, scheme, tol_x, vel_tol)
            if comp is None:
                print(
                    f"{kind:<11}{scheme:<12}{'-':>3}{'-':>7}{'-':>8}{'-':>7}{'FAILED':>11}{'-':>11}{'-':>7}"
                )
                continue
            m = comp["metrics"]
            ratio = t.size / max(comp["n_knots"], 1)
            print(
                f"{kind:<11}{scheme:<12}{comp['n']:>3}{comp['n_knots']:>7}"
                f"{comp['n_floats']:>8}{ratio:>6.1f}x{m['err_x']/tol_x:>11.3f}"
                f"{m['err_v']:>11.3f}{m['amp']:>7.3f}"
            )
            results.append((kind, scheme, comp))
    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from inter_util import load_event_data, EPS_X_MM

    file_path = (
        r"C:\Users\medbe\OneDrive\Bureau\personal_project"
        r"\linar_precise_machine_data_compression"
        r"\explore_out\2kW_events_1000_samples.csv"
    )
    data = load_event_data(file_path)

    time = data["time"]
    position_rel = data["position"]
    origin_mm = data["position_origin"]
    velocity = data["velocity"]

    velocity_tol = compute_velocity_tolerance(velocity)

    # 1. Compress with origin persistence
    # We pass origin_mm so the compressed object is self-contained for absolute decoding
    results = compare_all(time, position_rel, velocity, EPS_X_MM, velocity_tol)

    if results:
        best = min(results, key=lambda r: (r[2]["n_floats"], r[2]["metrics"]["amp"]))
        kind, scheme, comp = best

        # 2. Decompress (returns relative position)
        xh_rel, vh = decompress(comp, time)

        # 3. Convert to absolute using the origin NOW STORED in the comp object
        xh_abs = xh_rel + comp["origin"]
        pos_abs = position_rel + comp["origin"]

        fig, (axp, axv) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

        axp.plot(time, pos_abs, lw=0.8, color="0.4", label="original absolute")
        axp.plot(
            time,
            xh_abs,
            "--",
            lw=1.2,
            label=f"decompressed ({kind}/{scheme}, {comp['n_knots']} knots, A={comp['metrics']['amp']:.2f})",
        )
        axp.fill_between(
            time,
            pos_abs - EPS_X_MM,
            pos_abs + EPS_X_MM,
            alpha=0.15,
            label="tolerance",
        )
        axp.set_ylabel("Absolute position (mm)")
        axp.set_title(
            f"Best compression: integrated position (floats={comp['n_floats']})"
        )
        axp.legend()
        axp.grid(True)

        axv.plot(time, velocity, lw=0.8, color="0.4")
        axv.plot(time, vh, "--", lw=1.2)
        axv.fill_between(
            time, velocity - velocity_tol, velocity + velocity_tol, alpha=0.15
        )
        axv.set_ylabel("Velocity (mm/s)")
        axv.set_xlabel("time (s)")
        axv.grid(True)
        axv.set_title("Velocity fit")

        fig.tight_layout()
        plt.show()
