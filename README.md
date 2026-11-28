# Compressing the Velocity Log of a Linear Axis

Store the speed of a machine axis with a few polynomial pieces instead of millions of raw samples, and know exactly how much error we accept.

> **Status:** early development. Anything marked *(to confirm)* is an expectation this repo will test, not a result.

**How to read this README:** first the system (Part 1), then the physics and the expected shape of the signal (Part 2), then the numerical methods, for and against, with their errors (Part 3). The rest builds on these three.

## Contents

1. [The system](#part-1--the-system)
2. [The physics and the expected signal](#part-2--the-physics-and-the-expected-signal)
3. [The methods: with, against, and the error](#part-3--the-methods-with-against-and-the-error)
4. [Results to produce and interpret](#part-4--results-to-produce-and-interpret)
5. [Limits and improvements](#part-5--limits-and-improvements)
6. [What storage costs](#part-6--what-storage-costs)
7. [Machine learning, roadmap, layout](#part-7--machine-learning-roadmap-layout)

---

## Part 1 · The system

A **linear stage** is a table that slides along a rail, pushed by a motor. Two things are recorded:

- **v(t)**, the speed, many thousands of times per second. Surface quality of a machined part depends on how steady the speed is.
- **x(t)**, the position, from an **encoder** (a sensor that reads the rail). It tells us where on the rail the work happened.

```
 controller --> motor --> table on rail --> encoder
      |                       |                 |
   v(t) log              moves with v        x(t) log
```

**The problem.** These logs are huge, so the raw data is deleted after a short time. But later we still need speed and position to trace part quality, tune the controller, diagnose wear, and rebuild events after a sensor failure.

**The goal.** Replace long stretches of raw speed samples by a small description (a few polynomial pieces) such that:

1. the rebuilt speed is within a tolerance $\varepsilon_v$ of every raw sample,
2. the rebuilt displacement (the integral of speed) is within $\varepsilon_x$ of the reference,
3. the stored size is as small as possible.

Bonus: since position is the integral of speed, the compressed speed also acts as a **backup for the position sensor**.

---

## Part 2 · The physics and the expected signal

### 2.1 The equations

Position, speed, acceleration and jerk are linked by derivatives:

$$v = \dot x, \qquad a = \dot v, \qquad j = \dot a$$

so position is recovered by integration:

$$x(t) = x_0 + \int_0^t v(s)\,ds$$

### 2.2 How the controller moves the table

Controllers limit the **jerk** (how fast acceleration changes) to avoid shaking the machine. A standard move ("S-curve") has 7 phases. In each phase the jerk $j$ is constant:

| Phase | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Jerk $j$ | $+J$ | $0$ | $-J$ | $0$ | $-J$ | $0$ | $+J$ |
| What happens | acceleration grows | constant acceleration | acceleration falls to 0 | **cruise** (constant speed) | braking begins | constant braking | braking eases off |

Integrating a constant jerk three times inside one phase (local time $t$ starting at 0):

$$a(t) = a_0 + j\,t$$

$$v(t) = v_0 + a_0 t + \tfrac{j}{2}\,t^2 \qquad\text{(a polynomial of degree 2)}$$

$$x(t) = x_0 + v_0 t + \tfrac{a_0}{2}\,t^2 + \tfrac{j}{6}\,t^3 \qquad\text{(degree 3)}$$

### 2.3 The expected function and its properties

**Expected speed:** a chain of parabolas, one per phase, joined at the points where the jerk changes (the *breakpoints*).

| Property | Value | Why it matters |
|---|---|---|
| Inside a phase | exactly a parabola (degree 2) | a cubic polynomial can match it with no error |
| Continuity of $v$ | continuous | no jump in speed |
| Continuity of $a = \dot v$ | continuous | the slope of $v$ has no jump, so $v$ is **C¹** |
| Second derivative $\dot a = j$ | **jumps** at breakpoints | $v$ is *not* C²: this is where polynomial fits struggle |
| Position $x$ | piecewise cubic, **C²** | smoother than $v$ |
| Dwell and cruise | $v$ = constant | one polynomial can cover a long time: very compressible |
| Reversal | $v$ crosses 0 (friction corner) | treat as a forced breakpoint |

**What we actually measure** is the true speed plus noise:

$$v_k = v(t_k) + n_k, \qquad t_k = t_0 + k\,\Delta t$$

with $n_k$ sensor noise of standard deviation $\sigma$. Anything smaller than $\sigma$ is not information, so the tolerance must satisfy $\varepsilon_v \gtrsim \sigma$.

**Which polynomial degree?** Jerk-limited motion gives degree 2, so a cubic (degree 3) is enough. If the controller also limits *snap* (the derivative of jerk), $v$ becomes piecewise cubic and degree 3 is still enough. For even smoother profiles (limited "crackle") $v$ becomes degree 4 and a cubic is no longer enough.

---

## Part 3 · The methods: with, against, and the error

We want to fit one cubic per piece of the signal, then integrate it. We compare several ways to build the cubic and several ways to integrate it.

### 3.1 Interpolation: build the polynomial through the data

On each piece of length $h$, the cubic $\hat v(t) = a_0 + a_1 t + a_2 t^2 + a_3 t^3$ is built from the samples.

| Method | Idea | For (with) | Against |
|---|---|---|---|
| **Lagrange, equispaced nodes** | polynomial through evenly spaced samples | simple | oscillates near the ends of the interval when the degree grows (Runge phenomenon); slopes do not match between pieces |
| **Lagrange, Chebyshev nodes** | same, but nodes packed toward the ends | removes the Runge oscillation; best-known node choice | needs samples at special positions; still not C¹ between pieces |
| **Hermite / Catmull-Rom** | use end values and end slopes (slopes from neighbouring samples) | **C¹** between pieces (matches the physics), local, easy to stream | slopes are estimated, which limits the accuracy order; noise enters through the slopes |
| **Cubic spline** | one smooth curve through all points | smooth (C²), classic | needs a global solve over all points, so not causal or streamable |
| **Least-squares cubic** | fit the cubic that is closest to all samples in the piece, not through them | **averages the noise** instead of copying it | needs a small solve per piece; does not pass exactly through samples |

**Our choice for the compressor:** Hermite / Catmull-Rom as the default, least-squares cubic as the noise-robust option. Lagrange and the spline are used as comparisons (the "against" side of the study).

### 3.2 How we estimate the interpolation error

**Theory.** For a polynomial of degree $n$ through $n+1$ nodes, the error is

$$f(t) - p(t) = \frac{f^{(n+1)}(\xi)}{(n+1)!}\prod_{i=0}^{n}(t - t_i)$$

For our cubic ($n = 3$) this contains $f^{(4)}$, the fourth derivative. On a parabola $f^{(4)} = 0$, so **the error is exactly zero away from breakpoints**. Near a breakpoint the jerk jumps, the fourth derivative is not small, and the error grows. Expected behaviour *(all to confirm)*:

| Situation | Expected error order in $h$ |
|---|---|
| Smooth non-polynomial signal, 4-point Lagrange or spline | $O(h^4)$ |
| Smooth signal, Catmull-Rom (estimated slopes) | $O(h^3)$ |
| Parabola (jerk-limited phase), all cubic methods | zero (up to rounding) |
| Piece containing one jerk switch | about $O(h^3)$ times the size of the jerk jump |
| Noisy samples, interpolation | error equals the noise at the nodes (does not shrink with $h$) |
| Noisy samples, least squares over $N$ points | noise variance reduced by a factor of about $N/4$ |

**Experimental estimate.** Because we simulate the signal, the exact answer is known, so we measure:

$$e_\infty = \max_k |\hat v(t_k) - v(t_k)|, \qquad e_{\text{rms}} = \sqrt{\tfrac1N \sum_k (\hat v(t_k) - v(t_k))^2}$$

and plot $e_\infty$ against $h$ on a log-log graph. The slope of the line is the **observed order**, compared with the table above.

### 3.3 Integration: from speed to position

| Method | Idea | Expected order | For | Against |
|---|---|---|---|---|
| **Trapezoid** | straight line between samples | $O(h^2)$ | trivial | slow convergence |
| **Simpson** | parabola through three samples | $O(h^4)$, exact for cubics | accurate on raw data | needs an odd number of samples |
| **Analytic integral of the stored cubic** | integrate the polynomial exactly | exact for the stored cubic | free, no sampling error | only as good as the fit |

Decoding position from a stored cubic:

$$\hat x(t) = x_{\text{anchor}} + a_0 t + \tfrac{a_1}{2}t^2 + \tfrac{a_2}{3}t^3 + \tfrac{a_3}{4}t^4$$

Integration error is measured the same way: compare against the exact $x$ from the simulation and plot on a log-log graph. Because integration accumulates, we also plot the **drift** over a long run, with and without re-anchoring on encoder readings.

### 3.4 How segments are chosen

1. Mark forced breakpoints (reversals).
2. Look for jerk switches (where the second difference of $v$ changes).
3. Grow each segment until a **tolerance check** fails (see 3.5), then split.
4. A dynamic-programming search picks the split points that give the fewest stored bytes. Nodes are not searched, only breakpoints. Cost is about $O(n\,W^2)$, with $W$ the longest allowed piece.

A segment may *absorb* a jerk switch if the resulting error still passes the check. This trades exactness for fewer segments. A rough budget rule (to confirm by simulation): error $\approx C\,h^3 \sum|\Delta j|$, with $C$ **measured**, not assumed.

### 3.5 The tolerance check (the "gate")

A piece is accepted only if:

- (a) $\max|\hat v - v| \le \varepsilon_v$ at every sample,
- (b) $|\int \hat v - \int v| \le \varepsilon_x$ (displacement error),
- (c) during cutting, the residual $v - \hat v$ has no strong periodic component in the tooth-pass frequency band (the cutter leaves marks at that frequency; we must not hide them).

Otherwise: split at the worst point, or store the raw residual.

---

## Part 4 · Results to produce and interpret

| # | Experiment | Question answered |
|---|---|---|
| E1 | Error vs $h$ on a smooth test signal, each method | Do we observe the expected orders? |
| E2 | Same on a jerk-limited profile, no noise | Zero error on parabolas? Error spike at switches? |
| E3 | Same with noise | Interpolation vs least squares: who wins, at what $\sigma$? |
| E4 | Integration error vs $h$, log-log | Trapezoid vs Simpson vs analytic: confirm orders |
| E5 | Position drift over a long run | How often must we re-anchor? |
| E6 | Compression ratio vs tolerance $\varepsilon$, per phase | The compression/accuracy trade-off |
| E7 | Estimate the constant $C$ in the switch error | Does $h^3$ scaling hold? |

**Compression ratio.** Per phase (dwell, cruise, acceleration), then the blended ratio. Stored bytes add across phases, so the blend is a **harmonic** mean:

$$R_{\text{blended}} = \Big(\sum_i \frac{d_i}{R_i}\Big)^{-1}, \quad d_i = \text{share of time in phase } i$$

Example (illustration, not a result): 20% dwell at 100:1, 50% cruise at 50:1, 30% acceleration at 4:1 gives about 11.5:1, not the average of 46:1. The low-ratio phase dominates.

**Stored size per segment** (proposed, to confirm): start index 4 B, length 2 B, four coefficients 16 B, anchor position 4 B, flags 1 B = **27 B** (31 B with an optional end-of-segment position check). A segment beats raw storage once it covers more than $\text{overhead}/b$ samples, where $b$ is the raw bytes per sample (about 7 to 8 samples for 4-byte raw samples).

---

## Part 5 · Limits and improvements

| Limit | Why it happens | Improvement |
|---|---|---|
| Interpolation copies the noise | the curve passes through noisy samples | least-squares cubic; tolerance above the noise floor |
| Error spike at jerk switches | the fourth derivative is not small there | split at switches, or absorb a bounded number within the error budget |
| Friction corner at reversal | speed crosses 0 with a sharp change | forced breakpoint |
| Cogging (periodic motor ripple) | adds a slow oscillation near low speed | may force extra splits; flagged in the gate |
| Position drift | integrating a biased speed accumulates error | re-anchor on encoder readings |
| Higher-order profiles (crackle-limited) | $v$ is degree 4, cubic not enough | more splits or higher degree |
| Speed from position is poor | differentiating amplifies noise | use it only as a degraded backup |

### Extra layer: position backup and self-checking

Because $v = \dot x$, we can compare the encoder position with the position rebuilt from the stored speed, per segment:

$$r(t) = x_{\text{measured}}(t) - \hat x(t)$$

- Clean $r$: the model is valid, raw position can be discarded.
- Slowly drifting $r$: the speed has a bias; estimate and remove it.
- Sudden step in $r$: a sensor fault; use the other signal as the source.
- Both signals lost in the same window: flag it, never hide it.

| Failure | Recovery | Quality |
|---|---|---|
| Position lost, speed kept | integrate the stored speed from the last anchor | good, drift is bounded |
| Speed lost, position kept | differentiate the position | poor, only to see the motion |
| Both lost | none | flagged |

**Exact decoding.** Coefficients are stored as fixed-point integers and evaluated with integer arithmetic, so the rebuilt signal is bit-identical on every platform (floating point can differ in the last bit). A float decoder is kept for analysis.

**Tooth-pass test inputs.** Tooth-pass frequency is $f_{tp} = n_{\text{teeth}}\cdot \text{rpm}/60$. It comes from the machining process, not the axis, so spindle speed, tooth count and a cutting/not-cutting label are optional encoder inputs. Without them a fixed band (for example 50 to 500 Hz) is used, only during cutting.

### What is new compared with plain piecewise-polynomial fitting (PLA)

The method belongs to the known PLA / swinging-door family. The differences we claim, to be validated against baselines: (1) a physical reason why degree 3 suffices, (2) a check on displacement as well as speed, (3) a spectral check that protects surface-finish information, (4) the position backup through $v = \dot x$. A written comparison with the PLA literature is on the roadmap.

---

## Part 6 · What storage costs

Compression is worth the effort if it saves money or removes a hard limit.

**Prices** (public list prices, US East, USD per GB-month; check current values): S3 Standard 0.023, S3 Standard-IA 0.0125, Glacier Deep Archive 0.00099, Google Cloud Storage Standard 0.020. Data leaving AWS costs about $0.09 per GB.

**Formula** (steady state, rolling retention window):

$$\text{cost}\ [\$/\text{month}] = \frac{f_s \cdot b \cdot T_{\text{ret}}}{R \cdot 10^{9}}\cdot p$$

$f_s$ sample rate (Hz), $b$ bytes per sample, $T_{\text{ret}}$ retention in seconds, $R$ blended ratio, $p$ price per GB-month.

**Example** (assumptions, not measurements): 10 kHz, 4 bytes per sample, one axis, 1 year kept. That is about 1.26 TB per axis, about **$29/month** raw on S3 Standard.

| Blended ratio | Stored GB per axis | $/month per axis | $/month for 1,000 axes | Saved, 1,000 axes |
|---|---|---|---|---|
| 1:1 (raw) | 1,261 | 29.01 | 29,012 | 0 |
| 3:1 | 420 | 9.67 | 9,671 | 19,341 |
| 6:1 | 210 | 4.84 | 4,835 | 24,177 |
| 20:1 | 63 | 1.45 | 1,451 | 27,562 |

**Honest reading.** One axis costs little; the saving matters for large fleets and long retention. Often the real constraints are device memory, network uplink and retention limits: data is deleted today because it does not fit. Not yet modelled: encoder compute, engineering time, request fees, and the cost of a bad reconstruction.

---

## Part 7 · Machine learning, roadmap, layout

### Machine learning angle

The classical method is the baseline. ML is tested against it:

- **Breakpoint detection:** a learned model proposes split points; compare with the dynamic-programming optimum.
- **Cost prediction:** predict the best segment length or degree per window.
- **Learned codec:** a small neural compressor at the same tolerance.
- **Fault classification:** classify the residual $r(t)$ as clean, drift or step.

### Data

1. **Synthetic:** simulated S-curve motion plus configurable noise, cogging and stiction. The exact answer is known, so true errors can be measured.
2. **Real:** servo or encoder logs that contain signed speed or position. *To verify:* the NASA milling and PHM 2010 datasets are tool-wear data (force, vibration, acoustic emission, current) and may not contain axis speed; they may still help test the spectral check.

### Baselines

Swinging-door / PLA, Gorilla, SZ, zstd on delta-encoded integers, quantized delta + entropy coder, a small neural codec.

### Roadmap

Ordered to follow the three parts above:

- [ ] **M1 System and data:** S-curve generator with exact $v$, $x$ and noise
- [ ] **M2 Physics check:** confirm piecewise-parabola $v$, C¹ continuity, jerk jumps
- [ ] **M3 Interpolation methods:** Lagrange (equispaced, Chebyshev), Hermite, spline, least squares
- [ ] **M4 Error study:** E1 to E3, observed orders vs the table in 3.2
- [ ] **M5 Integration study:** E4 and E5
- [ ] **M6 Switch error constant:** E7
- [ ] **M7 Segmentation and gate:** tolerance check, dynamic programming
- [ ] **M8 Codec and cost model:** 27 B format, bit-exact decode, `cost_model.py`, E6
- [ ] **M9 Position backup:** residual classification, recovery tests
- [ ] **M10 Spectral check:** tooth-pass band test
- [ ] **M11 Baselines and related work:** including a written PLA comparison
- [ ] **M12 Real data**
- [ ] **M13 ML experiments**
- [ ] **M14 Streaming encoder** (causal, bounded memory)

### Repository layout

```
.
├── README.md
├── pyproject.toml
├── src/tgpc/
│   ├── signals/      # S-curve generator, noise, cogging, stiction
│   ├── fit/          # lagrange, hermite, spline, lsq_cubic
│   ├── integrate/    # trapezoid, simpson, analytic cubic
│   ├── segment/      # breakpoints, dynamic programming
│   ├── gate/         # velocity, displacement, spectral checks
│   ├── codec/        # byte format, encode, decode (fixed point)
│   ├── redundancy/   # position from speed, residual classifier
│   └── ml/
├── experiments/      # E1 to E7, cost_model.py
├── benchmarks/       # baselines
├── tests/            # unit tests, bit-exact decode test
├── data/
├── notebooks/
└── docs/             # math notes, slides, duty_mix.md
```

### Quickstart

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m experiments.error_vs_h        # E1 to E3
python -m experiments.integration       # E4, E5
```

*(Targets; modules appear as the roadmap advances.)*

**Author:** Youssef Majdhoub, ENSTAB. Numerical-analysis project on polynomial interpolation and numerical integration, intended to grow into a portfolio-grade compression and ML benchmark.

**License:** TBD (MIT suggested).
