"""
poly_integration.py — Integrate a VELOCITY fit to obtain POSITION.

Velocity fit (v_fit) is a dict from interp_kernels.fit() with 'kind' in
{"lagrange", "quadratic", "cubic", "hermite"}.

Available methods:

  Analytic (exact per-kernel antiderivative, machine-precision reference):
    "analytic"

  Numerical (composite quadrature on v(t)):
    "left"       left  rectangle, 1st order, error ~ O(h)
    "right"      right rectangle, 1st order, error ~ O(h)
    "midpoint"   midpoint rule,   2nd order, error ~ O(h^2)
    "trapezoid"  trapezoid rule,  2nd order, error ~ O(h^2)
    "simpson13"  Simpson 1/3,     4th order at panel endpoints (panels of 2)
    "simpson38"  Simpson 3/8,     4th order at panel endpoints (panels of 3)
    "cubic4pt"   local cubic through 4 neighbors, 4th order at EVERY point

Notes:
  - Simpson's rules report cum at panel endpoints with O(h^4); the
    within-panel intermediate points are filled by trapezoid (O(h^2)).
    Max error over all points therefore reflects the trapezoid fill.
    If you want uniform high-order at every point, use "cubic4pt".
  - Simpson's panels assume a UNIFORM grid. If grid is non-uniform,
    use "cubic4pt" (which fits a cubic to 4 arbitrary nodes) or "analytic".
  - "cubic4pt" integrates the local cubic over the FIRST sub-interval
    [t[i], t[i+1]] only. This gives uniform 4th-order error everywhere.

Contract for every integrator:
    integrate_X(v_fit, t_query, t0, x0, ...) -> x_hat (same shape as t_query)
    with position(t0) = x0.
"""

import numpy as np
from interp_kernels import evaluate

# ============================================================================
# Analytic per-kernel integrators (exact up to fit approximation)
# ============================================================================


def integrate_lagrange(v_fit, t_query, t0, x0):
    """
    ∫ v dt where v(z) = Σ c_k z^k, z = (t - tc) / tsc, dt = tsc·dz.
    Antiderivative: Q(z) = Σ c_k z^{k+1} / (k+1).
    ∫_{t0}^{t} v dt = tsc · [Q(z(t)) - Q(z(t0))].
    """
    c = np.asarray(v_fit["coeffs"], dtype=float)
    tc, tsc = v_fit["tc"], v_fit["tsc"]
    n = c.size
    q = np.zeros(n + 1)
    for k in range(n):
        q[k + 1] = c[k] / (k + 1)
    Q = np.polynomial.Polynomial(q)
    z = (np.atleast_1d(np.asarray(t_query, dtype=float)) - tc) / tsc
    z0 = (t0 - tc) / tsc
    return x0 + tsc * (Q(z) - Q(z0))


def _quad_prim(u, abc):
    a, b, c = abc
    return a * u + b * u * u / 2.0 + c * u * u * u / 3.0


def integrate_quadratic(v_fit, t_query, t0, x0):
    """Cumulative integral of a piecewise-quadratic velocity."""
    coeffs = v_fit["coeffs"]
    tk = v_fit["tk"]

    def _cum(ti):
        total = 0.0
        for i in range(tk.size - 1):
            h = tk[i + 1] - tk[i]
            if ti >= tk[i + 1]:
                total += _quad_prim(h, coeffs[i])
            else:
                u = max(ti - tk[i], 0.0)
                total += _quad_prim(u, coeffs[i])
                return total
        return total

    tq = np.atleast_1d(np.asarray(t_query, dtype=float))
    base = _cum(t0)
    return x0 + np.array([_cum(ti) - base for ti in tq])


def integrate_cubic(v_fit, t_query, t0, x0):
    """
    Cumulative integral of a natural cubic velocity.
    Segment contribution: (v_i + v_{i+1})·h/2 - (m_i + m_{i+1})·h^3/24.
    In-segment antiderivative V(t) computed from the four basis terms.
    """
    m = v_fit["m"]
    tk = v_fit["tk"]
    vk = v_fit["vk"]
    cum = np.zeros(tk.size)
    for i in range(tk.size - 1):
        h = tk[i + 1] - tk[i]
        cum[i + 1] = (
            cum[i] + (vk[i] + vk[i + 1]) * h / 2.0 - (m[i] + m[i + 1]) * h**3 / 24.0
        )

    def _V(ti, i):
        h = tk[i + 1] - tk[i]
        A = vk[i] - m[i] * h * h / 6.0
        B = vk[i + 1] - m[i + 1] * h * h / 6.0
        dr = tk[i + 1] - ti
        dl = ti - tk[i]
        return (
            -m[i] * dr**4 / (24 * h)
            + m[i + 1] * dl**4 / (24 * h)
            - A * dr**2 / (2 * h)
            + B * dl**2 / (2 * h)
        )

    def _cum(ti):
        i = int(np.searchsorted(tk, ti, side="right") - 1)
        i = max(0, min(i, tk.size - 2))
        return cum[i] + _V(ti, i) - _V(tk[i], i)

    tq = np.atleast_1d(np.asarray(t_query, dtype=float))
    base = _cum(t0)
    return x0 + np.array([_cum(ti) - base for ti in tq])


def integrate_hermite(v_fit, t_query, t0, x0):
    """
    Cumulative integral of a cubic Hermite velocity (ak = acceleration).
    Segment contribution: h·(v_i + v_{i+1})/2 + h^2·(a_i - a_{i+1})/12.
    In-segment antiderivative V(t) from H00/H10/H01/H11 basis integrals.
    """
    tk = v_fit["tk"]
    vk = v_fit["vk"]
    ak = v_fit["ak"]
    cum = np.zeros(tk.size)
    for i in range(tk.size - 1):
        h = tk[i + 1] - tk[i]
        cum[i + 1] = (
            cum[i] + h * (vk[i] + vk[i + 1]) / 2.0 + h * h * (ak[i] - ak[i + 1]) / 12.0
        )

    def _V(ti, i):
        h = tk[i + 1] - tk[i]
        s = (ti - tk[i]) / h
        s2 = s * s
        s3 = s2 * s
        s4 = s3 * s
        I00 = s4 / 2 - s3 + s
        I10 = s4 / 4 - 2 * s3 / 3 + s2 / 2
        I01 = -s4 / 2 + s3
        I11 = s4 / 4 - s3 / 3
        return h * (
            I00 * vk[i] + I10 * h * ak[i] + I01 * vk[i + 1] + I11 * h * ak[i + 1]
        )

    def _cum(ti):
        i = int(np.searchsorted(tk, ti, side="right") - 1)
        i = max(0, min(i, tk.size - 2))
        return cum[i] + _V(ti, i) - _V(tk[i], i)

    tq = np.atleast_1d(np.asarray(t_query, dtype=float))
    base = _cum(t0)
    return x0 + np.array([_cum(ti) - base for ti in tq])


ANALYTIC = {
    "lagrange": integrate_lagrange,
    "quadratic": integrate_quadratic,
    "cubic": integrate_cubic,
    "cubic_nak": integrate_cubic,  # <--- Add this
    "hermite": integrate_hermite,
}


# ============================================================================
# Numerical quadrature rules
# ============================================================================


def _integrate_cubic_4pt(t, v, i):
    """
    Integrate the local cubic through 4 neighbours over [t[i], t[i+1]].
    This is exact for cubics, uniform 4th-order for smooth f, and
    works on any grid (no uniform spacing assumption).
    Boundary intervals use the four nearest points on one side.
    """
    n = len(t)
    if n < 4:
        return 0.5 * (v[i] + v[i + 1]) * (t[i + 1] - t[i])

    if 0 < i < n - 2:
        idx = [i - 1, i, i + 1, i + 2]
    elif i == 0:
        idx = [0, 1, 2, 3]
    else:
        idx = [n - 4, n - 3, n - 2, n - 1]

    t4 = np.asarray(t[idx], dtype=float)
    v4 = np.asarray(v[idx], dtype=float)

    # Divided-difference table (Newton form)
    table = np.zeros((4, 4))
    table[:, 0] = v4
    for j in range(1, 4):
        for k in range(4 - j):
            table[k, j] = (table[k + 1, j - 1] - table[k, j - 1]) / (t4[k + j] - t4[k])
    coeffs = table[0, :]  # Newton coefficients c0..c3

    # p(t) = c0 + c1·(t-t0) + c2·(t-t0)(t-t1) + c3·(t-t0)(t-t1)(t-t2)
    from numpy.polynomial import Polynomial as Poly

    p = Poly([0.0])
    basis = Poly([1.0])
    for j in range(4):
        p = p + coeffs[j] * basis
        if j < 3:
            basis = basis * Poly([-t4[j], 1.0])
    p_int = p.integ()
    a = float(t[i])
    b = float(t[i + 1])
    return float(p_int(b) - p_int(a))


def _cumulative(grid, v_grid, v_fit, rule):
    """Return cum[i] = ∫_{grid[0]}^{grid[i]} v dt using the given rule."""
    n = grid.size
    cum = np.zeros(n)
    h = np.diff(grid)

    if rule == "left":
        cum[1:] = np.cumsum(v_grid[:-1] * h)

    elif rule == "right":
        cum[1:] = np.cumsum(v_grid[1:] * h)

    elif rule == "trapezoid":
        cum[1:] = np.cumsum(0.5 * (v_grid[:-1] + v_grid[1:]) * h)

    elif rule == "midpoint":
        mids = 0.5 * (grid[:-1] + grid[1:])
        vm = evaluate(v_fit, mids, 0)
        cum[1:] = np.cumsum(vm * h)

    elif rule == "simpson13":
        # Composite Simpson 1/3, non-uniform-correct weight derivation.
        # For panel [t_i, t_{i+2}] with h1=t_{i+1}-t_i, h2=t_{i+2}-t_{i+1}:
        #   ∫ ≈ w0 v_i + w1 v_{i+1} + w2 v_{i+2}
        #   w0 = H(2h1 - h2)/(6h1), w1 = H^3/(6 h1 h2), w2 = H(2H - 3h1)/(6h2)
        # Reduces to (h/3, 4h/3, h/3) for uniform h. Exact for cubics.
        i = 0
        while i < n - 1:
            if i + 2 < n:
                h1 = h[i]
                h2 = h[i + 1]
                H = h1 + h2
                w0 = H * (2 * h1 - h2) / (6 * h1)
                w1 = H**3 / (6 * h1 * h2)
                w2 = H * (2 * H - 3 * h1) / (6 * h2)
                cum[i + 2] = (
                    cum[i] + w0 * v_grid[i] + w1 * v_grid[i + 1] + w2 * v_grid[i + 2]
                )
                cum[i + 1] = cum[i] + 0.5 * (v_grid[i] + v_grid[i + 1]) * h1
                i += 2
            else:
                cum[i + 1] = cum[i] + 0.5 * (v_grid[i] + v_grid[i + 1]) * h[i]
                i += 1

    elif rule == "simpson38":
        # Composite Simpson 3/8, panels of 3 intervals (UNIFORM grid assumed).
        # For uniform h: ∫ ≈ (3h/8)(v0 + 3v1 + 3v2 + v3).  Exact for cubics.
        i = 0
        while i < n - 1:
            if i + 3 < n:
                panel = h[i] + h[i + 1] + h[i + 2]
                cum[i + 3] = cum[i] + panel / 8.0 * (
                    v_grid[i] + 3 * v_grid[i + 1] + 3 * v_grid[i + 2] + v_grid[i + 3]
                )
                cum[i + 1] = cum[i] + 0.5 * (v_grid[i] + v_grid[i + 1]) * h[i]
                cum[i + 2] = (
                    cum[i + 1] + 0.5 * (v_grid[i + 1] + v_grid[i + 2]) * h[i + 1]
                )
                i += 3
            else:
                cum[i + 1] = cum[i] + 0.5 * (v_grid[i] + v_grid[i + 1]) * h[i]
                i += 1

    elif rule == "cubic4pt":
        for i in range(n - 1):
            cum[i + 1] = cum[i] + _integrate_cubic_4pt(grid, v_grid, i)

    else:
        raise ValueError(f"unknown numerical rule: {rule}")

    return cum


def integrate_numerical(v_fit, t_query, t0, x0, rule, grid=None):
    """
    Numerically integrate v_fit from (t0, x0) to each t_query point.

    grid : None     -> use t_query as quadrature grid (uniform assumption
                       needed for Simpson methods)
           "knots"  -> use v_fit's own knots (coarse; tight compression test)
           array    -> use that
    """
    tq = np.atleast_1d(np.asarray(t_query, dtype=float))

    if grid is None:
        grid = tq.copy()
    elif isinstance(grid, str) and grid == "knots":
        grid = np.asarray(v_fit["tk"], dtype=float)
    else:
        grid = np.asarray(grid, dtype=float)

    if not np.any(np.isclose(grid, t0)):
        grid = np.concatenate([[t0], grid])

    v_grid = evaluate(v_fit, grid, 0)
    cum = _cumulative(grid, v_grid, v_fit, rule)

    i0 = int(np.argmin(np.abs(grid - t0)))
    base = cum[i0]
    return x0 + (np.interp(tq, grid, cum) - base)


NUMERICAL = {
    "left": "left",
    "right": "right",
    "midpoint": "midpoint",
    "trapezoid": "trapezoid",
    "simpson13": "simpson13",
    "simpson38": "simpson38",
    "cubic4pt": "cubic4pt",
}


# ============================================================================
# Dispatch
# ============================================================================


def integrate(v_fit, t_query, t0, x0, method="analytic", grid=None):
    """Single-fit integration. method in ANALYTIC or NUMERICAL."""
    if method == "analytic":
        return ANALYTIC[v_fit["kind"]](v_fit, t_query, t0, x0)
    if method in NUMERICAL:
        return integrate_numerical(v_fit, t_query, t0, x0, method, grid)
    raise ValueError(f"unknown integration method: {method}")


# ============================================================================
# Multi-segment chaining
# ============================================================================


def integrate_segmented(segments, t_query, t0, x0, method="analytic", grid=None):
    """
    Chain integration across velocity segments.
    x at end of seg i becomes x0 of seg i+1.
    """
    tq = np.atleast_1d(np.asarray(t_query, dtype=float))
    x_out = np.zeros_like(tq)
    x_cursor = x0

    for si, seg in enumerate(segments):
        tk = seg["tk"]
        left, right = tk[0], tk[-1]

        if si == 0:
            mask = (tq >= left) & (tq <= right)
        else:
            mask = (tq > left) & (tq <= right)

        if not mask.any():
            x_cursor = integrate(seg, np.array([right]), left, x_cursor, method, grid)[
                0
            ]
            continue

        x_at_left = x_cursor
        x_out[mask] = integrate(seg, tq[mask], left, x_at_left, method, grid)
        x_cursor = integrate(seg, np.array([right]), left, x_at_left, method, grid)[0]

    return x_out


# ============================================================================
# Comparison helper
# ============================================================================


def compare_integration_methods(
    segments, t_query, v_true, x_true, tol_x, tol_v, grid=None
):
    """
    For each method, integrate the velocity segments and report:
      err_v : max |v_hat - v_true|          (fit residual; same across methods)
      err_x : max |(x_hat - x0) - (x_true - x0)|  (integration error)
      ok    : whether both tolerances hold
    """
    print(
        f"{'method':<12}{'err_v':>12}{'err_v/tol':>11}"
        f"{'err_x':>12}{'err_x/tol':>11}{'ok':>4}"
    )
    print("-" * 62)

    methods = ["analytic"] + list(NUMERICAL.keys())
    x0 = float(x_true[0])
    results = []

    # Fit residual is method-independent; compute once.
    v_hat = np.zeros_like(t_query)
    for seg in segments:
        tk = seg["tk"]
        left, right = tk[0], tk[-1]
        mask = (t_query >= left) & (t_query <= right)
        if mask.any():
            v_hat[mask] = evaluate(seg, t_query[mask], 0)
    err_v = float(np.max(np.abs(v_hat - v_true)))
    err_v_norm = err_v / float(np.max(tol_v))

    for method in methods:
        try:
            x_hat = integrate_segmented(
                segments, t_query, x0, x0, method=method, grid=grid
            )
            err_x = float(np.max(np.abs((x_hat - x_hat[0]) - (x_true - x_true[0]))))
            ok = (err_v_norm <= 1.0) and (err_x <= tol_x)
            print(
                f"{method:<12}{err_v:>12.3e}{err_v_norm:>11.3f}"
                f"{err_x:>12.3e}{err_x/tol_x:>11.3f}"
                f"{'Y' if ok else 'n':>4}"
            )
            results.append(
                {
                    "method": method,
                    "err_v": err_v,
                    "err_x": err_x,
                    "v_hat": v_hat,
                    "x_hat": x_hat,
                    "ok": ok,
                }
            )
        except Exception as e:
            print(
                f"{method:<12}{err_v:>12.3e}{err_v_norm:>11.3f}"
                f"{'ERR':>12}{'-':>11}  {type(e).__name__}: {str(e)[:32]}"
            )
            results.append({"method": method, "error": str(e)})

    return results
