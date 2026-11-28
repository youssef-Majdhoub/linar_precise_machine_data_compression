# Physics: the linear precision axis and its mission

This file covers the **physical layer only**: what the machine is, how it moves, and what the sensors record. There is no compression here. Everything the compressor later sees comes from this file.

Order of the file: the axis (1), the equations of motion (2), the controller (3), the mission (4), the expected signals and their properties (5), what the sensors give (6), where reality departs from the ideal (7), checks to run (8).

> Values marked **(assumed)** are reference choices for the simulation, not measurements. Change them in the config.

---

## 1. The axis

A **linear precision axis** moves a carriage along a rail. A motor turns a **ball screw** (a threaded rod), and the carriage rides on the nut.

```
 command --> controller --> motor --> ball screw --> carriage on rail
    ^                                                     |
    |                                                     v
    +------------------ feedback <----------------- encoder (reads x)
```

| Quantity | Symbol | Reference value (assumed) |
|---|---|---|
| Moving mass (carriage + payload) | $m$ | 5 kg |
| Screw pitch (travel per turn) | $p$ | 5 mm |
| Screw efficiency | $\eta$ | 0.9 |
| Coulomb (sliding) friction | $F_c$ | 2 N |
| Static friction (stiction) | $F_s$ | 3 N |
| Viscous friction coefficient | $b$ | 20 N·s/m |
| Stribeck speed (friction transition) | $v_s$ | 1 mm/s |
| Closed-loop bandwidth | $f_{bw}$ | 100 Hz |
| Sampling period | $\Delta t$ | 0.1 ms (10 kHz) |

Two conversions link the motor to the carriage:

$$v = \frac{p}{2\pi}\,\omega \qquad\qquad F = \frac{2\pi\,\eta}{p}\,T$$

with $\omega$ the motor speed (rad/s) and $T$ the motor torque. At the reference top speed $v = 0.1$ m/s, the motor turns at $\omega = 2\pi(0.1)/0.005 \approx 126$ rad/s, about 1200 rpm.

---

## 2. Equations of motion

Position, speed, acceleration and jerk are successive derivatives:

$$v = \dot x, \qquad a = \dot v, \qquad j = \dot a$$

Newton's law for the carriage:

$$m\,\ddot x = F_{\text{motor}} - F_{\text{friction}}(v) - F_{\text{cog}}(x)$$

**Friction** (it matters most near zero speed):

$$F_{\text{friction}}(v) = \Big[F_c + (F_s - F_c)\,e^{-(v/v_s)^2}\Big]\operatorname{sign}(v) + b\,v$$

- Above a few mm/s, friction is about $F_c + b v$ (smooth).
- Near $v = 0$ it jumps from $+F_s$ to $-F_s$. This is the **stiction corner**: a real kink in the motion at every reversal.

**Cogging** is a small periodic force from the motor magnets. It depends on position with period $\lambda$:

$$F_{\text{cog}}(x) = F_0 \sin\!\Big(\frac{2\pi x}{\lambda}\Big)$$

At speed $v$ it oscillates at $f = v/\lambda$. While the carriage accelerates, $f$ sweeps upward, which looks like a **chirp** in the speed ripple. It is strongest at low speed. $F_0$ and $\lambda$ are configurable and default to off.

---

## 3. The controller and the closed loop

The controller does not push the carriage directly. It receives a **command** (a planned motion, see section 4) and a feedback loop makes the carriage follow it.

**What the loop does to the signal.** A feedback loop behaves like a low-pass filter. As a simple model, the real speed is the commanded speed passed through a first-order lag:

$$\tau\,\dot v + v = v_{\text{cmd}}, \qquad \tau = \frac{1}{2\pi f_{bw}} \approx 1.6\ \text{ms}$$

At $\Delta t = 0.1$ ms this is about 16 samples. So the sharp corners of the command are **rounded over about 16 samples**. This is why the ideal model in section 5 is only an approximation near breakpoints, and why those places produce the largest fitting errors later.

**Oversampling.** The loop bandwidth is 100 Hz and the sampling rate is 10 kHz, so the signal is oversampled by a factor of about $10\,000 / (2 \times 100) = 50$. This is the redundancy a compressor can exploit.

---

## 4. The mission

The reference mission is an **out-and-back move**: it exercises every behaviour the compressor must handle (acceleration, cruise, dwell, reversal).

1. Move **+100 mm**.
2. **Dwell** (stand still) for 0.3 s.
3. Move **−100 mm** back to the start.

### 4.1 The planned profile: S-curve with limited jerk

Limits **(assumed)**: top speed $v_{\max} = 0.1$ m/s, acceleration $a_{\max} = 1$ m/s², jerk $j_{\max} = 50$ m/s³.

One move has 7 phases. In each, the jerk is constant:

| Phase | Name | Jerk $j$ | Duration |
|---|---|---|---|
| 1 | acceleration builds | $+j_{\max}$ | $T_j$ |
| 2 | constant acceleration | $0$ | $T_c$ |
| 3 | acceleration fades | $-j_{\max}$ | $T_j$ |
| 4 | **cruise** | $0$ | $T_{cr}$ |
| 5 | braking builds | $-j_{\max}$ | $T_j$ |
| 6 | constant braking | $0$ | $T_c$ |
| 7 | braking fades | $+j_{\max}$ | $T_j$ |

Durations from the limits:

$$T_j = \frac{a_{\max}}{j_{\max}}, \qquad T_c = \frac{v_{\max}}{a_{\max}} - T_j, \qquad T_{acc} = 2T_j + T_c = \frac{v_{\max}}{a_{\max}} + T_j$$

$$d_{acc} = \frac{v_{\max}\,T_{acc}}{2}, \qquad T_{cr} = \frac{D - 2\,d_{acc}}{v_{\max}}$$

Conditions for this shape: $T_c \ge 0$ (the speed limit is high enough to reach $a_{\max}$) and $D \ge 2\,d_{acc}$ (the move is long enough to reach $v_{\max}$).

### 4.2 Equations inside one phase

Inside a phase, with local time $t$ starting at 0 and the starting values $x_0, v_0, a_0$:

$$a(t) = a_0 + j\,t$$

$$v(t) = v_0 + a_0\,t + \tfrac{1}{2}\,j\,t^2$$

$$x(t) = x_0 + v_0\,t + \tfrac{1}{2}\,a_0\,t^2 + \tfrac{1}{6}\,j\,t^3$$

The end values of one phase are the start values of the next. This chaining is the whole model.

### 4.3 Numbers for the reference mission

$T_j = 0.02$ s, $T_c = 0.08$ s, $T_{acc} = 0.12$ s, $d_{acc} = 6$ mm, cruise distance $88$ mm lasting $T_{cr} = 0.88$ s. One move lasts 1.12 s.

Values at each breakpoint of the out move:

| $t$ (s) | End of phase | $a$ (m/s²) | $v$ (mm/s) | $x$ (mm) |
|---|---|---|---|---|
| 0.00 | start | 0 | 0 | 0 |
| 0.02 | 1 | 1 | 10 | 0.067 |
| 0.10 | 2 | 1 | 90 | 4.067 |
| 0.12 | 3 | 0 | 100 | 6.000 |
| 1.00 | 4 | 0 | 100 | 94.000 |
| 1.02 | 5 | −1 | 90 | 95.933 |
| 1.10 | 6 | −1 | 10 | 99.933 |
| 1.12 | 7 | 0 | 0 | 100.000 |

Whole mission: out move 0 to 1.12 s, dwell 1.12 to 1.42 s, return move 1.42 to 2.54 s (same profile with negative sign).

At 10 kHz, in samples: $T_j$ = 200, $T_c$ = 800, cruise = 8 800, dwell = 3 000. One move is 11 200 samples and the full mission is **25 400 samples**.

![Reference mission](physics_mission.png)

---

## 5. Expected signals and their properties

Idealized speed over the mission: a chain of parabolas (one per phase), flat during cruise and dwell, negative on the return.

| Property | Speed $v$ | Position $x$ | Acceleration $a$ |
|---|---|---|---|
| Inside a phase | degree-2 polynomial | degree-3 polynomial | degree-1 polynomial |
| At a breakpoint | continuous, slope continuous (**C¹**) | continuous, **C²** | continuous, but its slope jumps |
| What changes at a breakpoint | the second derivative of $v$ (the jerk) jumps | the third derivative jumps | the slope of $a$ jumps |
| Smoothness class | **C¹ but not C²** | **C²** | **C⁰** |

Why this matters for the numerical methods:

- A cubic polynomial reproduces each parabola of $v$ exactly. Away from breakpoints the fit error can be zero.
- The error appears **at the breakpoints**, where $v$ is not twice differentiable.
- $v$ is C¹, so a method that matches slopes between pieces (Hermite) respects the physics; one that does not (Lagrange on separate pieces) leaves small slope jumps that the real signal does not have.
- Position is the integral of speed, so integrating a cubic fit gives a degree-4 polynomial, exactly and with no quadrature error.

**Counting pieces.** The ideal mission has 7 phases per move and 1 dwell: **15 pieces**. At the proposed stored size of 27 B per piece, that is about 405 B against 101 600 B raw (25 400 samples at 4 B). This ratio of about 250:1 is a **ceiling for the noise-free ideal case (to confirm)**; noise, loop rounding, friction and cogging will lower it, and measuring by how much is the point of the project.

---

## 6. What the sensors give

The logged signals are the true values plus measurement error:

$$v_k = v(t_k) + n_k, \qquad x_k = x(t_k) + q_k$$

**Where the speed comes from.** Two options: the drive's own speed estimate, or the derivative of a fine encoder. If speed is the difference of two position readings with resolution $q$:

$$\Delta v \approx \frac{q}{\Delta t}$$

With $q = 1\ \mu$m and $\Delta t = 0.1$ ms this gives 10 mm/s, which is 10% of the top speed. With $q = 0.1\ \mu$m it gives 1 mm/s. So **the encoder resolution and the sampling period together set the speed noise floor**.

Reference noise for the simulation **(assumed)**: white noise with $\sigma_v = 0.5$ mm/s (0.5% of top speed). Rule for the tolerance: $\varepsilon_v \gtrsim 3\sigma_v = 1.5$ mm/s, because fitting below the noise stores no information.

**Integration of noise.** Summing white speed noise over $N$ samples gives a position random walk:

$$\sigma_x \approx \sigma_v\,\Delta t\,\sqrt{N}$$

For the reference mission this is about $0.5\times10^{-3} \cdot 10^{-4} \cdot \sqrt{25400} \approx 8\ \mu$m (one standard deviation). A speed **bias** is worse than noise because it grows linearly with time. This is why the position tolerance $\varepsilon_x$ and anchoring on the encoder matter.

---

## 7. Where reality departs from the ideal

Each row is a model deviation. Each one becomes a limitation or a fix in the main README.

| Departure | Physical cause | Effect on the signal | Consequence |
|---|---|---|---|
| Rounded corners | closed-loop lag, $\tau \approx 1.6$ ms | breakpoints are smoothed over about 16 samples | error near switches is lower than for sharp corners, but the exact model is not piecewise-quadratic there |
| Tracking error | finite loop gain, disturbances | real $v$ differs slightly from the planned $v$ | the fit must use the measured $v$, not the plan |
| Stiction corner | friction jump near $v = 0$ | kink at every reversal and at standstill | forced breakpoint at reversals |
| Cogging ripple | magnet force depends on $x$ | oscillation at $f = v/\lambda$, a chirp during acceleration | may force extra splits |
| Sensor noise | electronics, quantization | $\sigma_v \approx 0.5$ mm/s | sets the tolerance floor |
| Speed bias | calibration, offset | position drifts linearly | needs anchors from the encoder |
| Saturation | motor force limit | acceleration capped below the plan | model error, flagged |
| Higher-order planning | smoother profiles (snap, crackle limited) | $v$ becomes degree 3 or 4 | degree 3 still works for snap limits, fails for crackle |

---

## 8. Checks to run on the simulator (milestones M1 and M2)

Without noise, the generator must reproduce the following exactly (to rounding):

1. $x(\text{end of out move}) = 100$ mm, and $x(\text{end of mission}) = 0$.
2. $v = 0$ and $a = 0$ at the end of each move and during the dwell.
3. $v_{\max}$ is reached exactly during cruise and never exceeded.
4. $a$ is continuous everywhere; the jerk takes only the values $\{+j_{\max}, 0, -j_{\max}\}$.
5. Peak $|a| = a_{\max}$ and peak $|j| = j_{\max}$.
6. The breakpoint table in section 4.3 matches the simulator values.
7. Total length is 25 400 samples at 10 kHz.
8. Differentiating $x$ numerically gives back $v$ with an error that falls as $\Delta t$ falls (a sanity check on the integrator).

With the closed loop on, check that the loop output follows the plan and that corner rounding scales with $\tau$.

---

## Reference parameters in one place

| Group | Parameter | Value (assumed) |
|---|---|---|
| Mission | travel $D$ | 100 mm |
| | dwell | 0.3 s |
| Limits | $v_{\max}$, $a_{\max}$, $j_{\max}$ | 0.1 m/s, 1 m/s², 50 m/s³ |
| Mechanics | $m$, $p$, $\eta$ | 5 kg, 5 mm, 0.9 |
| Friction | $F_c$, $F_s$, $v_s$, $b$ | 2 N, 3 N, 1 mm/s, 20 N·s/m |
| Loop | $f_{bw}$ | 100 Hz |
| Sampling | $\Delta t$ | 0.1 ms |
| Noise | $\sigma_v$ | 0.5 mm/s |
| Cogging | $F_0$, $\lambda$ | off by default |
