# Dataset exploration: Spinner U5-630 high-frequency data

Goal of this file: before fitting anything, find out **exactly what is in the real data** and whether it can test our ideas. Sections 1 and 2 are known facts. Sections 3 to 7 are questions to answer and a log to fill in as we look at the files.

---

## 1. Source (verified from the dataset page and the paper)

| Item | Value |
|---|---|
| Name | HF-dataset from Edge Device |
| Where | Mendeley Data, DOI 10.17632/w35nf2fw5m.1 |
| Paper to cite | Abdul Hadi et al., *Data in Brief* 39 (2021) 107670, DOI 10.1016/j.dib.2021.107670 |
| License | CC BY 4.0 (cite the authors) |
| Machine | Spinner U5-630, 5-axis milling, Siemens Sinumerik 840D sl controller |
| Recorder | Siemens industrial PC used as an "edge device" |
| Sampling | 2 ms, so **500 Hz** |
| Files | 23 `.json` files: 12 for part 1, 11 for part 2 (one file per experiment) |
| Channels announced | commanded and actual axis position, commanded and actual speed, torque, load, current, power, several encoder positions |
| Axes announced | X, Y, Z, B, C, spindle, tool-change axis (B and C stay at 0) |

What the experiments varied: the spindle input power, for two different part geometries. The original authors analyzed the **power** channel only, so the position and speed channels have not been studied by them. That makes this a fresh use of the data, but it also means nobody has documented those channels for us.

## 2. Why this dataset matters for the project

- It is **real axis speed and position from a real controller**, which is what the thesis needs: the residual of a polynomial fit sits at the noise floor, or it does not.
- Actual position and actual speed in the same file allow the **position-from-speed test**: integrate the speed from an anchor and compare with the measured position.
- At 500 Hz the signal is much less oversampled than in our 10 kHz simulation. Pieces will be shorter and compression ratios lower. We report that honestly.

---

## 3. How to explore (run this first)

The script `explore_dataset.py` makes no assumption about the file structure.

```bash
pip install numpy matplotlib
python explore_dataset.py path/to/experiment_file.json --dt 0.002 --out explore_out
```

It prints:

1. The top-level keys of the JSON.
2. A table of every numeric series: length, min, max, standard deviation, number of distinct values, share of repeated samples, smallest step, whether it is signed.
3. Which series look like speed, position, command, or time (by name).
4. The sampling interval, if a time channel exists.
5. For speed-like channels: the noise estimate and the smallest step (quantization).
6. The best position/speed pairs, with the fitted unit scale (for example 1/60 means speed in mm/min and position in mm).
7. An overview plot, `explore_out/overview.png`.

It was tested on a synthetic file where it recovered the planted noise (0.3) and unit scale (1/60). It has **not** been run on the real files yet, so the name patterns may need adjusting. If a channel is not detected, rename the pattern at the top of the script.

**Send back:** the printed table and the overview plot for one file, and I will fill in section 5.

---

## 4. Questions to answer, and what each answer changes

| # | Question | How we check | If the answer is... | Then |
|---|---|---|---|---|
| Q1 | What are the channel names, units, and structure? | script table | speed in mm/min or mm/s, position in mm or µm | fix the unit conversion once, in the loader |
| Q2 | Is the sampling interval really constant? | time channel, step statistics | gaps or jitter | handle gaps explicitly; the codec stores sample indices, so gaps must be flagged |
| Q3 | Is **speed signed**? | `signed` column | unsigned | reversals cannot be seen; we must rebuild the sign from position, or drop reversal tests |
| Q4 | Is actual speed a measurement or a controller estimate, and is it smooth or stair-stepped? | `const%` and `step` columns, zoomed plot | many repeated values | the drive holds values between updates; effective rate is lower than 500 Hz |
| Q5 | What is the noise floor $\sigma_v$ and the quantization step? | noise estimate on flat stretches | large step | the tolerance $\varepsilon_v$ must be above it |
| Q6 | Does speed match the derivative of position, and with what scale and lag? | position/speed pair table | corr near 1 | position-from-speed test is valid; the scale gives the units |
| Q7 | Which axes actually move in each experiment? | std per axis | only X and Y move | restrict to those axes; B and C are expected to be 0 |
| Q8 | What does the motion look like: point-to-point moves, or continuous toolpath? | zoomed plot of one axis | continuous contouring | the S-curve model does not apply everywhere; classify segments before fitting |
| Q9 | How long are the flat stretches (dwell, cruise)? | run lengths of near-constant speed | short | lower compression ratio than the ideal mission |
| Q10 | Can we label cutting vs non-cutting phases? | spindle speed and load channels | spindle running + load high | gives phase labels for the spectral gate |
| Q11 | Do commanded and actual speed differ, and by how much? | difference plot | tracking error visible | fit actual speed, not the plan (as in `physics.md` section 7) |
| Q12 | Any dropouts, repeated blocks, or corrupted files? | NaN count, repeated segments | present | document and exclude |

---

## 5. Findings log

First run on `Part 1 HF-dataset/2kW.json` (with `explore_spinner_hf.py`). Items marked *(inference)* are readings of the numbers, not documented facts.

### 5.1 Structure of the file (confirmed)

| Item | Finding |
|---|---|
| Top-level keys | `Header` and `Payload` |
| Header | format version 0.6, machine name "MYMACHINE", `JobDescription` (trigger settings); full header still to be read (`header.json`) |
| Payload | 2,895 messages in time order: 1,958 `HFData`, 384 `HFCallEvent`, 553 `HFBlockEvent` |
| One `HFData` message | a packet of 1 to 110 samples (median 61); each sample is a vector of **78 channel values** |
| Whole file | **112,262 samples x 78 channels** = 224.5 s if the rate is 500 Hz |
| Sample counter | column 0, rises by exactly 1 per sample, from 27,777 to 140,038, **no gaps** |
| Channel names | **not found** in the file so far (no list of 78 names) |
| Block events | keys: `HFProbeCounter`, `Channel`, `SeekOffset`, `SelectedTool`, `ActiveTool`, `GCode`, `IpoGC`, `ipoReadError`, `laBuf` |

### 5.2 Channels (inference from ranges and relations)

| Group | Columns | Range | Reading *(inference)* |
|---|---|---|---|
| Position A | 1, 22, 36, 43 | -361 to 120 | one linear axis (X?), several versions of the same signal |
| Position B | 2, 23, 37, 44 | -82 to 66 | second linear axis (Y?) |
| Position C | 3, 24, 38, 45 | 303 to 614 | third linear axis (Z?) |
| Position D | 7, 28, 42, 49 | 112.5 to 157.5 | a fourth axis, unclear |
| Near zero | 4, 6, 25, 27 | about 0, few distinct values | consistent with the axes the paper says stay at 0 |
| Large rising value | 5, 40, 47 | up to 1e7 | monotonic quantity (spindle angle?), unclear |
| Speed-like | 57, 58, 59 (and 56, 63) | +/-4.2, -2.1 to 1.1, +/-4.2 | speeds of the three linear axes, see 5.3 |
| Unused | 26, 74, 76 | constant | nothing recorded |

Many columns are **exact copies** of others (for example 36/43, 37/44, 38/45 have identical statistics); the script's section 7b lists the exact groups.

### 5.3 Signal quality

| Quantity | Finding |
|---|---|
| Repeated samples | differs by version: column 1 repeats 80% of the time, column 22 58%, column 36 23.5%. Part of that is real standstill, part is values held between updates, so versions run at different effective update rates *(inference)* |
| Smallest step | 1e-6 to 1.5e-5 on positions. These look like storage rounding, not encoder resolution *(inference)* |
| Speed vs d(position)/dt | correlation **1.000**, with a constant factor of about **190.7** (X and Z) that is not explained yet |
| What corr = 1.000 implies | the speed channels are probably **computed from position** by the controller, not independent measurements *(inference)* |
| Noise floor of speed | not estimated yet |
| Gaps or dropouts | none in the sample counter |
| Block length | median **12 samples** between block events (min 4, max 8,420): the program is made of many short blocks, i.e. contouring, not long point-to-point moves |

### 5.4 Status of the questions in section 4

| Q | Status |
|---|---|
| Q1 names, units | names missing; units unknown; the factor 190.7 is unexplained |
| Q2 constant interval | counter has no gaps; the 2 ms time step is still an assumption |
| Q3 signed speed | yes, speed-like columns take both signs |
| Q4 stair-steps | yes, for some versions of the position |
| Q5 noise floor | open |
| Q6 speed vs position | strong match, scale unexplained |
| Q7 which axes move | three linear axes vary a lot; two near-zero axes as in the paper |
| Q8 motion type | many short blocks: contouring toolpath |
| Q9 flat stretches | open |
| Q10 cutting labels | `GCode` / `IpoGC` in block events may give them; to read |
| Q11 commanded vs actual | probably present among the copies; to identify |
| Q12 dropouts | none found |

### 5.5 What this means for the project

- The real data is **not** a clean point-to-point S-curve. It is a toolpath of many short blocks, so the physical model in `physics.md` is a reference case, not a description of this file.
- Block events give **ground-truth breakpoints** in sample counts. They can be compared with the breakpoints our detector finds.
- If speed is a computed derivative of position, the position-from-speed test checks the controller's arithmetic more than a sensor. It is still useful, but we must say so.
- Before any fit we need the channel names, the speed unit, and one **cutting** and one **rapid** stretch from the `GCode` values.

---

## 6. Analysis plan once the structure is known

| Step | Action | Output |
|---|---|---|
| R1 | Loader: one function that returns time, speed and position per axis in SI units | `src/tgpc/data/spinner.py` |
| R2 | Overview of all 23 files: which axes move, durations, noise floor | summary table |
| R3 | Pick 3 to 5 representative axis-segments: a long straight move, an acceleration, a dwell, a reversal if present | segment list |
| R4 | Test the thesis: fit one cubic per piece (Hermite and least squares) and look at the residual | residual vs noise floor plots |
| R5 | Position test: integrate fitted speed from an anchor, compare with measured position | drift plot, error in µm |
| R6 | Compression ratio vs tolerance on real data, per phase | ratio table |
| R7 | Compare with the simulation at 500 Hz (same sampling rate, same noise) | does the simulation predict the real ratio? |
| R8 | Spectral gate test on cutting phases, if labels exist | residual spectrum |

Rule for reporting: every result states the file, the axis, the segment, and the settings. No result is quoted from memory.

---

## 7. Risks and honest limits

- **500 Hz is slow.** A 20 ms jerk phase becomes 10 samples. Most real moves will have fewer samples per piece than in our simulation.
- **The speed may be a controller estimate**, already filtered, so its noise is not white and not the same as a raw sensor noise.
- **Contouring motion** (continuous toolpaths) is not an S-curve. The physical model of `physics.md` fits best on point-to-point moves.
- **Unit and sign surprises** are likely. Check them before any fit.
- **The paper's authors used only the power channel**, so there is no documentation of the others beyond the channel list.
- **One machine, two parts**: results on this data say little about other machines. State that in the README.
- **Citation**: this dataset requires attribution (CC BY 4.0). Add the reference to the README.
