"""
interp_kernels.py — Interpolation kernels, hand-rolled, VELOCITY-ONLY.

THE PIPELINE
────────────
These kernels fit VELOCITY v(t). Position is obtained by poly-integration
(poly_integration.py) from a SINGLE anchor x₀ at t₀. There are no stored
position samples in the middle of the signal. That collapses the storage
model to:

    x₀ + N knots of (t, v) [+ (a) for hermite]

and shifts the design target from "small pointwise residual" to
"small residual AND small INTEGRATED drift". Those are not the same:
∫v̂ can drift even when max|v̂−v| is tiny, if the residual is biased.

Integration-aware fit families (all fit v):
  lagrange   : global power-basis polynomial. No degree cap. Runs until
               it empirically breaks (Vandermonde).
  quadratic  : piecewise C^1, natural BC (c₀ = 0).
  cubic      : piecewise C^2. Two BCs available:
                 "natural"     — m₀ = m_{n-1} = 0  (v''=0 at segment ends)
                 "not-a-knot"  — third-derivative continuity at t₁ and
                                 t_{n-2}. No fabricated constraint at
                                 boundaries.
               *** not-a-knot is chosen by default in the compressor
                   because natural BC biases v̂ at every segment edge,
                   which integrates into linear position drift
                   (A → 1 after enough segments). ***
  hermite    : piecewise cubic using knot ACCELERATION a_i = v'(t_i).
               Caveat: a_i is not in the CSV, so it's estimated from
               finite differences. Noise in a_i biases the cubic and
               therefore also amplifies on integration. Per-knot cost
               is 3 floats vs cubic's 2, so hermite must win by > 1.5×
               on knots to be worth it. Test will show whether it does.

KNOT SELECTORS (operate on the velocity signal):
  chebyshev  : Chebyshev–Lobatto, symmetric, deterministic from (L, n).
               The SYMMETRY is what keeps the residual mean-zero, which
               is what keeps amplification low after integration.
  d1max      : endpoints + top (n-2) |dv/dt| (acceleration spikes).
  d2max      : endpoints + top (n-2) |d²v/dt²| (jerk spikes).
               d1max/d2max cluster knots at spikes and leave one-sided
               bias in the flat tails. Lower pointwise residual, HIGHER
               integrated drift. The comparison table should show this.

Mathematical minimum knots (NOT quality caps):
  lagrange n≥1,  quadratic n≥2,  cubic n≥2,  hermite n≥2.
  (hermite n=2 gives 4 constraints = unique cubic per piece.)
"""

import numpy as np
from inter_util import (
    estimate_first_derivative,
    estimate_second_derivative,
    SEGMENT_MIN_KNOTS,
)

# LAGRANGE_MAX_DEGREE was intentionally removed. If a degree causes
# failure, the failure mode is what we want to observe (huge residual,
# NaN, Inf) — not a guard that hides it.


# ============================================================================
# LAGRANGE — global velocity polynomial
# ============================================================================


def lagrange_fit(xk, vk):
    """
    Power-basis coefficients for the velocity polynomial in normalized
    coords. Returns (coeffs, t_center, t_scale). Integration uses the
    same normalized coords, so no re-derivation is needed later.
    """
    xk = np.asarray(xk, dtype=float)
    vk = np.asarray(vk, dtype=float)
    n = xk.size
    if n < 1:
        raise ValueError("lagrange needs >= 1 knot.")
    if n == 1:
        return np.array([vk[0]]), xk[0], 1.0
    tc = (xk[0] + xk[-1]) / 2.0
    tsc = (xk[-1] - xk[0]) / 2.0
    zn = (xk - tc) / tsc

    coeffs = np.zeros(n)
    for i in range(n):
        basis = np.polynomial.Polynomial([1.0])
        denom = 1.0
        for j in range(n):
            if i == j:
                continue
            basis *= np.polynomial.Polynomial([-zn[j], 1.0])
            denom *= zn[i] - zn[j]
        coeffs += vk[i] * basis.coef / denom
    return coeffs, tc, tsc


def lagrange_eval(coeffs, tc, tsc, t, deriv=0):
    """Evaluate velocity polynomial or derivative at t. Chain rule applied."""
    c = np.asarray(coeffs, dtype=float)
    z = (np.atleast_1d(np.asarray(t, dtype=float)) - tc) / tsc
    for _ in range(deriv):
        c = (
            np.array([k * c[k] for k in range(1, c.size)])
            if c.size > 1
            else np.array([0.0])
        )
    p = np.polynomial.Polynomial(c)(z)
    return p / (tsc**deriv) if deriv else p


# ============================================================================
# QUADRATIC SPLINE (C^1) — fits velocity
# ============================================================================
# v_i(t) = a + b·(t − t_i) + c·(t − t_i)²,  per segment
# Recurrence enforces C^1 at every knot:
#   c₀ = 0 (natural start), b₀ = (v₁ − v₀)/h₀
#   c_i = (v_{i+1} − v_i − b_i·h_i) / h_i²
#   b_{i+1} = b_i + 2·c_i·h_i
# Storage: only (t, v) knots; c_i are reconstructed deterministically.


def quadratic_spline_fit(xk, vk):
    """Return (coeffs[n-1, 3], tk). Natural BC: c₀ = 0."""
    xk = np.asarray(xk, dtype=float)
    vk = np.asarray(vk, dtype=float)
    n = xk.size
    if n < 2:
        raise ValueError("quadratic spline needs >= 2 knots.")
    if not np.all(np.diff(xk) > 0):
        raise ValueError("t knots must be strictly increasing.")
    coeffs = np.zeros((n - 1, 3))
    h0 = xk[1] - xk[0]
    b0 = (vk[1] - vk[0]) / h0
    coeffs[0] = (vk[0], b0, 0.0)
    d = b0
    for i in range(1, n - 1):
        h = xk[i + 1] - xk[i]
        c = (vk[i + 1] - vk[i] - d * h) / (h * h)
        coeffs[i] = (vk[i], d, c)
        d = d + 2.0 * c * h
    return coeffs, xk


def quadratic_spline_eval(coeffs, tk, t, deriv=0):
    tq = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.zeros_like(tq)
    for k, ti in enumerate(tq):
        i = int(np.searchsorted(tk, ti, side="right") - 1)
        i = max(0, min(i, tk.size - 2))
        u = ti - tk[i]
        a, b, c = coeffs[i]
        if deriv == 0:
            out[k] = a + b * u + c * u * u
        elif deriv == 1:
            out[k] = b + 2.0 * c * u
        else:
            out[k] = 2.0 * c
    return out


# ============================================================================
# CUBIC SPLINE (C^2) — fits velocity, two BCs
# ============================================================================
# Unknowns: m_i = v''(t_i). The interior tridiagonal system is
#   h_{i-1}·m_{i-1} + 2(h_{i-1}+h_i)·m_i + h_i·m_{i+1} = 6(d_i − d_{i-1})
# where d_i = (v_{i+1}−v_i)/h_i.
#
# Two boundary conditions:
#   "natural":    m₀ = m_{n-1} = 0
#                 Simple, but fabricates zero acceleration at both ends.
#                 This bias is systematic, so it accumulates across
#                 segments after integration → amplification A ≈ 1.
#
#   "not-a-knot": third derivative continuous at t₁ and t_{n-2}, i.e.
#                 impose the FIRST and LAST interior spline pieces to
#                 be the same cubic polynomial. No physical assumption,
#                 no fabricated boundary bias. Requires n ≥ 4; falls
#                 back to natural otherwise.
#
# Exact segment integral (both BCs):
#   ∫_{t_i}^{t_{i+1}} v dt = (v_i + v_{i+1})·h/2 − (m_i + m_{i+1})·h³/24


def cubic_spline_fit(xk, vk, bc="natural"):
    """Cubic spline fit. bc ∈ {"natural", "not-a-knot"}. Returns (m, tk)."""
    xk = np.asarray(xk, dtype=float)
    vk = np.asarray(vk, dtype=float)
    n = xk.size
    if n < 2:
        raise ValueError("cubic spline needs >= 2 knots.")
    if not np.all(np.diff(xk) > 0):
        raise ValueError("t knots must be strictly increasing.")

    m = np.zeros(n)
    if n < 3:
        return m, xk  # 2 knots → linear in v
    if bc == "not-a-knot" and n < 4:
        bc = "natural"  # fallback

    h = np.diff(xk)
    d = np.diff(vk) / h

    if bc == "natural":
        rhs = 6.0 * np.diff(d)
        size = n - 2
        lower = h[:-1]
        diag = 2.0 * (h[:-1] + h[1:])
        upper = h[1:]

        cp = np.zeros(size)
        dp = np.zeros(size)
        cp[0] = upper[0] / diag[0]
        dp[0] = rhs[0] / diag[0]
        for i in range(1, size):
            den = diag[i] - lower[i - 1] * cp[i - 1]
            if i < size - 1:
                cp[i] = upper[i] / den
            dp[i] = (rhs[i] - lower[i - 1] * dp[i - 1]) / den
        sol = np.zeros(size)
        sol[-1] = dp[-1]
        for i in range(size - 2, -1, -1):
            sol[i] = dp[i] - cp[i] * sol[i + 1]
        m[1:-1] = sol
        return m, xk

    if bc == "not-a-knot":
        A = np.zeros((n, n))
        b = np.zeros(n)
        # Row 0: not-a-knot at t₁ (deriv³ continuous across t₁)
        A[0, 0] = -h[1]
        A[0, 1] = h[0] + h[1]
        A[0, 2] = -h[0]
        # Rows 1..n-2: standard interior equations
        for i in range(1, n - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2.0 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]
            b[i] = 6.0 * (d[i] - d[i - 1])
        # Row n-1: not-a-knot at t_{n-2}
        A[n - 1, n - 3] = -h[n - 2]
        A[n - 1, n - 2] = h[n - 3] + h[n - 2]
        A[n - 1, n - 1] = -h[n - 3]
        m = np.linalg.solve(A, b)
        return m, xk

    raise ValueError(f"unknown bc: {bc}")


def natural_cubic_spline_fit(xk, vk):
    """Backward-compat alias. Prefer cubic_spline_fit(..., bc='natural')."""
    return cubic_spline_fit(xk, vk, bc="natural")


def cubic_spline_eval(m, xk, vk, t, deriv=0):
    """
    Evaluate cubic spline or derivative. BC-agnostic: uses whatever m
    values the fit produced. Same formula for natural and not-a-knot.
    """
    tq = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.zeros_like(tq)
    for k, ti in enumerate(tq):
        i = int(np.searchsorted(xk, ti, side="right") - 1)
        i = max(0, min(i, xk.size - 2))
        h = xk[i + 1] - xk[i]
        dr = xk[i + 1] - ti
        dl = ti - xk[i]
        mi, mip1 = m[i], m[i + 1]
        vi, vip1 = vk[i], vk[i + 1]
        if deriv == 0:
            out[k] = (
                mi * dr**3 / (6 * h)
                + mip1 * dl**3 / (6 * h)
                + (vi - mi * h * h / 6) * dr / h
                + (vip1 - mip1 * h * h / 6) * dl / h
            )
        elif deriv == 1:
            out[k] = (
                -mi * dr * dr / (2 * h)
                + mip1 * dl * dl / (2 * h)
                - (vi - mi * h * h / 6) / h
                + (vip1 - mip1 * h * h / 6) / h
            )
        else:
            out[k] = mi * dr / h + mip1 * dl / h
    return out


def natural_cubic_spline_eval(m, xk, vk, t, deriv=0):
    """Backward-compat alias. Prefer cubic_spline_eval."""
    return cubic_spline_eval(m, xk, vk, t, deriv)


# ============================================================================
# HERMITE — cubic velocity fit with knot acceleration
# ============================================================================
# ak = a(t_i) = v'(t_i). Not in the CSV; estimated via finite differences.
# Per-knot cost: 3 floats (t, v, a). Cubic spline costs 2. Hermite must
# reduce knots by > 1.5× to break even on storage.
#
# Exact segment integral:
#   ∫_{t_i}^{t_{i+1}} v dt = h·(v_i+v_{i+1})/2 + h²·(a_i − a_{i+1})/12


def hermite_fit(xk, vk, ak=None):
    xk = np.asarray(xk, dtype=float)
    vk = np.asarray(vk, dtype=float)
    if xk.size < 2:
        raise ValueError("hermite needs >= 2 knots.")
    if xk.size != vk.size:
        raise ValueError("t and v must have equal length.")
    if not np.all(np.diff(xk) > 0):
        raise ValueError("t knots must be strictly increasing.")
    if ak is None:
        ak = estimate_first_derivative(xk, vk)
    ak = np.asarray(ak, dtype=float)
    if ak.size != xk.size:
        raise ValueError("ak must match knot count.")
    return xk, vk, ak


def hermite_eval(xk, vk, ak, t, deriv=0):
    tq = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.zeros_like(tq)
    for k, ti in enumerate(tq):
        i = int(np.searchsorted(xk, ti, side="right") - 1)
        i = max(0, min(i, xk.size - 2))
        h = xk[i + 1] - xk[i]
        s = (ti - xk[i]) / h
        s2 = s * s
        s3 = s2 * s
        v0, v1 = vk[i], vk[i + 1]
        a0, a1 = ak[i], ak[i + 1]
        if deriv == 0:
            out[k] = (
                (2 * s3 - 3 * s2 + 1) * v0
                + (s3 - 2 * s2 + s) * h * a0
                + (-2 * s3 + 3 * s2) * v1
                + (s3 - s2) * h * a1
            )
        elif deriv == 1:
            out[k] = (
                (6 * s2 - 6 * s) * v0
                + (3 * s2 - 4 * s + 1) * h * a0
                + (-6 * s2 + 6 * s) * v1
                + (3 * s2 - 2 * s) * h * a1
            ) / h
        else:
            out[k] = (
                (12 * s - 6) * v0
                + (6 * s - 4) * h * a0
                + (-12 * s + 6) * v1
                + (6 * s - 2) * h * a1
            ) / (h * h)
    return out


# ============================================================================
# KNOT SELECTORS (operate on the velocity signal)
# ============================================================================


def select_chebyshev(xs, vs, n):
    """Chebyshev–Lobatto. Deterministic from (L, n). Symmetric, so residual
    is approximately mean-zero → low amplification after integration."""
    m = xs.size
    if n >= m:
        return np.arange(m)
    if n < 2:
        return np.array([0])
    tc = (xs[0] + xs[-1]) / 2.0
    tsc = (xs[-1] - xs[0]) / 2.0
    zn = (xs - tc) / tsc
    target = -np.cos(np.linspace(0.0, np.pi, n))
    available = np.ones(m, dtype=bool)
    chosen = []
    for t in target:
        cand = np.flatnonzero(available)
        i = int(cand[np.argmin(np.abs(zn[cand] - t))])
        chosen.append(i)
        available[i] = False
    return np.sort(np.array(chosen))


def select_d1max(xs, vs, n):
    """Endpoints + top (n-2) |dv/dt|. Clusters at acceleration peaks."""
    m = xs.size
    if n >= m:
        return np.arange(m)
    a = estimate_first_derivative(xs, vs)
    forced = {0, m - 1}
    chosen = list(forced)
    for j in np.argsort(np.abs(a))[::-1]:
        if len(chosen) >= n:
            break
        if int(j) not in forced:
            chosen.append(int(j))
    return np.sort(np.array(chosen[:n]))


def select_d2max(xs, vs, n):
    """Endpoints + top (n-2) |d²v/dt²|. Clusters at jerk peaks."""
    m = xs.size
    if n >= m:
        return np.arange(m)
    j = estimate_second_derivative(xs, vs)
    forced = {0, m - 1}
    chosen = list(forced)
    for jj in np.argsort(np.abs(j))[::-1]:
        if len(chosen) >= n:
            break
        if int(jj) not in forced:
            chosen.append(int(jj))
    return np.sort(np.array(chosen[:n]))


SELECTORS = {
    "chebyshev": select_chebyshev,
    "d1max": select_d1max,
    "d2max": select_d2max,
}


# ============================================================================
# INTEGRATION-AWARENESS HELPERS
# ============================================================================
# These are what make this file integration-aware rather than just a fitter.
# Each is exact and cheap. The compressor uses them to decide when to close
# a segment: the pointwise residual says "the fit is good"; segment_area
# says "and the fit integrates to the right displacement"; the amplification
# estimate says "and it does so without systematic bias".


def segment_area(fit):
    """
    Exact ∫ v̂ dt over the fit's support, for any kernel.
    This is the displacement the decompressor will compute from this fit.
    """
    k = fit["kind"]
    if k == "lagrange":
        c = np.asarray(fit["coeffs"], dtype=float)
        tc, tsc = fit["tc"], fit["tsc"]
        # Antiderivative in z: Q(z) = Σ c_j z^{j+1}/(j+1)
        q = np.zeros(c.size + 1)
        for j in range(c.size):
            q[j + 1] = c[j] / (j + 1)
        Q = np.polynomial.Polynomial(q)
        return float(tsc * (Q(1.0) - Q(-1.0)))

    if k == "quadratic":
        coeffs = fit["coeffs"]
        tk = fit["tk"]
        total = 0.0
        for i in range(tk.size - 1):
            h = tk[i + 1] - tk[i]
            a, b, c = coeffs[i]
            total += a * h + b * h * h / 2.0 + c * h**3 / 3.0
        return float(total)

    if k in ("cubic", "cubic_nak"):
        m = fit["m"]
        tk = fit["tk"]
        vk = fit["vk"]
        total = 0.0
        for i in range(tk.size - 1):
            h = tk[i + 1] - tk[i]
            total += (vk[i] + vk[i + 1]) * h / 2.0 - (m[i] + m[i + 1]) * h**3 / 24.0
        return float(total)

    if k == "hermite":
        tk = fit["tk"]
        vk = fit["vk"]
        ak = fit["ak"]
        total = 0.0
        for i in range(tk.size - 1):
            h = tk[i + 1] - tk[i]
            total += h * (vk[i] + vk[i + 1]) / 2.0 + h * h * (ak[i] - ak[i + 1]) / 12.0
        return float(total)

    raise ValueError(f"segment_area: unknown kind {k}")


def mean_velocity_residual(fit, tk_true, vk_true):
    """
    Signed mean of (v̂ − v) over the segment, in velocity units.
    Sign matters: bias of one sign accumulates as drift, regardless of
    magnitude. A fit with mean_residual = 0 will drift-oscillate;
    a fit with mean_residual = +ε will drift linearly at rate ε·t.
    """
    tk_true = np.asarray(tk_true, dtype=float)
    vk_true = np.asarray(vk_true, dtype=float)
    T = float(tk_true[-1] - tk_true[0])
    if T <= 0:
        return 0.0
    area_hat = segment_area(fit)
    area_true = float(np.trapezoid(vk_true, tk_true))
    return (area_hat - area_true) / T


def amplification_estimate(fit, tk_true, vk_true):
    """
    A = |∫(v̂−v)| / (max|v̂−v| · T),  ∈ [0, 1].

    A ≈ 0 : residual oscillates; integration cancels; drift is bounded
            by O(max|Δv| · oscillation_width), not by T.
    A ≈ 1 : residual is one-signed; drift grows linearly at rate
            max|Δv|; position tolerance will be hit at time T_break.

    Compressor can prefer close-at-low-A segment boundaries.
    """
    tk_true = np.asarray(tk_true, dtype=float)
    vk_true = np.asarray(vk_true, dtype=float)
    vhat = evaluate(fit, tk_true, 0)
    err_v_max = float(np.max(np.abs(vhat - vk_true)))
    T = float(tk_true[-1] - tk_true[0])
    if err_v_max * T <= 1e-30:
        return 0.0
    area_hat = segment_area(fit)
    area_true = float(np.trapezoid(vk_true, tk_true))
    return float(abs(area_hat - area_true) / (err_v_max * T))


def stored_floats(fit):
    """Float64 count per fit (excludes x₀, which is one global float)."""
    k = fit["kind"]
    if k == "lagrange":
        return int(fit["coeffs"].size + 2)  # coeffs + tc + tsc
    if k in ("quadratic", "cubic", "cubic_nak"):
        return int(2 * fit["tk"].size)  # (t, v) pairs
    if k == "hermite":
        return int(3 * fit["tk"].size)  # (t, v, a) triples
    raise ValueError(f"stored_floats: unknown kind {k}")


# ============================================================================
# DISPATCH
# ============================================================================


def fit(kind, tk, vk, ak=None):
    """
    Build a velocity-fit dict. Every returned dict is integration-ready:
      - segment_area(fit) works
      - mean_velocity_residual(fit, ...) works
      - stored_floats(fit) works
      - evaluate(fit, t, deriv) works
    Position at query time = x₀ + ∫v̂ dt, with ∫ handled by poly_integration.
    """
    if kind == "lagrange":
        coeffs, tc, tsc = lagrange_fit(tk, vk)
        return {"kind": "lagrange", "coeffs": coeffs, "tc": tc, "tsc": tsc}
    if kind == "quadratic":
        coeffs, x = quadratic_spline_fit(tk, vk)
        return {"kind": "quadratic", "coeffs": coeffs, "tk": x}
    if kind == "cubic":
        m, x = cubic_spline_fit(tk, vk, bc="natural")
        return {"kind": "cubic", "m": m, "tk": x, "vk": np.asarray(vk, dtype=float)}
    if kind == "cubic_nak":
        m, x = cubic_spline_fit(tk, vk, bc="not-a-knot")
        return {"kind": "cubic_nak", "m": m, "tk": x, "vk": np.asarray(vk, dtype=float)}
    if kind == "hermite":
        t, v, a = hermite_fit(tk, vk, ak)
        return {"kind": "hermite", "tk": t, "vk": v, "ak": a}
    raise ValueError(f"unknown kind: {kind}")


def evaluate(f, t, deriv=0):
    """Evaluate velocity fit or its derivative at t."""
    k = f["kind"]
    if k == "lagrange":
        return lagrange_eval(f["coeffs"], f["tc"], f["tsc"], t, deriv)
    if k == "quadratic":
        return quadratic_spline_eval(f["coeffs"], f["tk"], t, deriv)
    if k in ("cubic", "cubic_nak"):
        return cubic_spline_eval(f["m"], f["tk"], f["vk"], t, deriv)
    if k == "hermite":
        return hermite_eval(f["tk"], f["vk"], f["ak"], t, deriv)
    raise ValueError(k)
