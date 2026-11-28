# Tolerance: derived from the application

**Principle.** A tolerance is a requirement, so it comes from **what the application can accept**. The noise of the sensor does not define it. The noise only answers a second question: *can the data resolve the tolerance we chose?* So the order is:

1. What is the data used for, and what error would hurt that use? (this file, sections 1 to 4)
2. Is that tolerance larger than the noise floor? (section 5, checked by `estimate_tolerance.py`)

Values marked **(verified)** were checked in a source during this work. Values marked **(to verify)** are standard practice or my own reasoning and need a proper reference before the presentation.

---

## 1. What the logs are used for

From the project README, the stored velocity and position serve:

| Use | What must stay true |
|---|---|
| Finish traceability | the **feed speed** actually used, with its ripple |
| Placing the operation along the rail | the **position** where each cut happened |
| Servo tuning, friction and backlash diagnosis | the shape of speed and position near reversals and moves |
| Predictive maintenance | slow changes in position error and speed |
| Backup when a sensor fails | position rebuilt from speed within a stated error |

Each use gives its own tolerance. The strictest one sets the "strict" class; the others allow looser classes (section 6).

---

## 2. Position tolerance eps_x, from the part and the machine

**Step 1: the tolerance of the part.** ISO 286 gives the standard tolerance grades. For a feature of nominal size 18 to 30 mm **(verified: ISO 286 tables)**:

| Grade | Tolerance |
|---|---|
| IT6 | 13 µm |
| IT7 | 21 µm |
| IT8 | 33 µm |

**Step 2: the recorded position must be much better than the part tolerance.** A common metrology rule is that the measuring error is about 1/10 of the tolerance to be checked, and 1/4 at the loosest **(to verify: look up ISO 14253-1 on decision rules and the "rule of ten")**. This gives:

| Part grade | Part tolerance | eps_x = tolerance / 10 |
|---|---|---|
| IT6 | 13 µm | about 1.3 µm |
| IT7 | 21 µm | about 2 µm |
| IT8 | 33 µm | about 3 µm |

**Step 3: compare with what the machine can do.** The Spinner U5-630 is announced with a repeatability of about ±0.002 mm **(verified in an industry news item on the launch; confirm in the Spinner datasheet)**. Positioning accuracy and repeatability of CNC axes are measured with ISO 230-2 **(verified: used in published machine-tool error studies)**. A recorded position that is 1 to 2 µm accurate is the same order as the machine's own repeatability. Asking for much better than that would not add information.

**Result:** eps_x between **1 and 2 µm** for strict use, a few µm for standard use, about 10 µm for monitoring.

---

## 3. Speed tolerance eps_v, from the finish

**Why speed matters.** In milling, feed per tooth is

$$f_z = \frac{v_f}{z\,n}$$

with $v_f$ the feed speed, $z$ the number of teeth, $n$ the spindle speed in rev/s. Published work finds that **feed per tooth has the largest influence on surface roughness** **(verified: Nowakowski, Blasiak, Skrzyniarz, *Materials* 2023, 16(24), 7661, DOI 10.3390/ma16247661)**. Cutting force also follows chip thickness, which scales with $f_z$ **(verified: force model in the in-process monitoring paper, arXiv 1309.3915)**.

**A quantitative link.** The ideal roughness left by a tool with corner radius $r$ is about

$$R_t \approx \frac{f_z^2}{8\,r}$$

*(standard geometry of the cusp left by the tool; to verify with a milling textbook)*. If the feed has a relative error $\delta = \Delta v / v$, then

$$\frac{\Delta R_t}{R_t} \approx 2\,\delta, \qquad \frac{\Delta F}{F} \approx \delta$$

So a 5% feed error changes the ideal roughness by about 10% and the cutting force by about 5%.

**Illustration (assumed numbers, to replace by the real cutter):** $f_z = 0.05$ mm, $r = 0.4$ mm give $R_t \approx 0.78$ µm. A 10% change in $R_t$ is about 0.08 µm. This is allowed if $\delta \le 5\%$.

**Two parts for the speed tolerance.** A relative tolerance has no meaning when the axis stands still, so use both, as numerical software does with relative and absolute tolerances:

$$\varepsilon_v(t) = \max\big(\delta\,|v(t)|,\ \varepsilon_{v,\text{abs}}\big)$$

- $\delta$ comes from the finish (this section).
- $\varepsilon_{v,\text{abs}}$ comes from the position tolerance and the segment length (section 4).

---

## 4. The two tolerances are linked

Position is the integral of speed. If the speed error is at most $\varepsilon_v$ over a segment of length $T$:

$$|\Delta x| \le \varepsilon_v\,T \quad\Rightarrow\quad \varepsilon_{v,\text{abs}} = \frac{\varepsilon_x}{T_{\text{seg}}}$$

Example: eps_x = 1 µm and segments up to 0.5 s give $\varepsilon_{v,\text{abs}} = 0.002$ mm/s in the worst case (all errors with the same sign). If the speed errors are random, they cancel partly and the requirement is much milder:

$$3\,\sigma_v\,\Delta t\,\sqrt{N} \le \varepsilon_x, \qquad N = T_{\text{seg}} / \Delta t$$

Both cases are checked by the script.

---

## 5. Feasibility: can the data resolve these tolerances?

A tolerance is only verifiable if it is larger than the noise floor:

- position: $\varepsilon_x \ge \max(3\sigma_x,\ q)$, with $q$ the smallest recorded step;
- speed: $\varepsilon_v \ge \max(3\sigma_v,\ q/\Delta t)$.

The factor 3 follows a common convention for stating repeatability as 3 standard deviations **(verified: stated by Newport for their stages)**.

From your plot (axis at rest near -361.01 mm), the position steps are about 10 to 30 nm, far below a 1 µm tolerance. So the position tolerance is feasible with a wide margin. The speed has the same staircase, because it is computed from the position steps, so its floor is about $q/\Delta t$, which is about 0.0075 mm/s for $q = 1.5\times10^{-5}$ mm. A strict absolute speed tolerance of 0.002 mm/s is **below** that floor in the worst case; the random-error argument of section 4 then decides. `estimate_tolerance.py` prints these margins for X, Y and Z.

---

## 6. Proposed tolerance classes (to defend in the presentation)

| Class | Use | eps_x | delta (relative speed) | longest segment |
|---|---|---|---|---|
| **A strict** | finish and placement, IT6-like parts | 1 µm | 2% | 0.5 s |
| **B standard** | machine repeatability level | 2 µm | 5% | 1 s |
| **C diagnostic** | monitoring, maintenance | 10 µm | 10% | 2 s |

These are proposals from the derivations above. They are the default values in `estimate_tolerance.py` (`TOL_CLASSES`). The compression ratio for each class is a main result of the project.

---

## 7. An important limit of the real data: the tooth-pass band

The finish gate looks for periodic speed ripple at the tooth-pass frequency

$$f_{tp} = \frac{z\,n}{60}\quad(n \text{ in rpm})$$

The Spinner U5-630 spindle runs at 12,000 to 18,000 rpm **(verified: Spinner website)**. With 2 teeth at 12,000 rpm, $f_{tp} = 400$ Hz. The data is sampled at 500 Hz, so its Nyquist limit is 250 Hz. **A tooth-pass at 400 Hz cannot be seen in this dataset** (it would alias). The spectral gate can only be tested on the Spinner data when $z\,n/60 < 250$ Hz (for example 4 teeth at 3,000 rpm), or on simulated data at a higher sampling rate. This must be stated as a limitation.

---

## 8. Decisions and next steps

1. **Pick one reference application** and write it in the README: part feature size and grade, tool (diameter, corner radius, teeth), spindle speed, feed per tooth. Where possible take the cutter and feed from the real job: the `GCode` strings in the block events contain the program, so the feed values (`F...`) and tool numbers (1, 19, 20 appear) can be extracted from `blocks.csv`.
2. **Check the "to verify" items:** ISO 14253-1 and the rule of ten; the roughness formula in a milling textbook; the Spinner datasheet for repeatability.
3. **Run `estimate_tolerance.py`** and fill the table below.
4. **Run the compression for each class** and plot the ratio against tolerance.

| Axis | Noise floor, position (mm) | Noise floor, speed (mm/s) | Typical feed (mm/s) | Class A | Class B | Class C |
|---|---|---|---|---|---|---|
| X1 | | | | | | |
| Y1 | | | | | | |
| Z1 | | | | | | |

---

## Sources

| Source | Used for | Status |
|---|---|---|
| ISO 286-1 / -2 (IT grades) | part tolerance, 18 to 30 mm: IT6 13 µm, IT7 21 µm, IT8 33 µm | verified in tables |
| ISO 230-2 | positioning accuracy and repeatability of CNC axes | verified as the standard used in published studies; read the standard itself |
| Spinner U5-630 launch news and website | repeatability about ±0.002 mm; spindle 12,000 to 18,000 rpm; travel 630 x 530 x 465 mm | verified in news item and website; check the datasheet |
| Nowakowski, Blasiak, Skrzyniarz, *Materials* 2023, 16(24):7661 | feed per tooth has the largest influence on roughness | verified (abstract) |
| arXiv 1309.3915, in-process monitoring of milling | cutting force scales with chip thickness and feed per tooth | verified (model in the text) |
| Newport motion-control metrology note | repeatability stated at 3 sigma | verified |
| ISO 14253-1, rule of ten | measuring error about 1/10 of the tolerance | **to verify** |
| Milling textbook | $R_t \approx f_z^2 / (8 r)$ | **to verify** |
