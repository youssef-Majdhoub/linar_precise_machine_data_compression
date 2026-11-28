#!/usr/bin/env python3
"""Explore the structure seen in the Spinner U5-630 HF files.

What the first exploration showed (inference, to be checked by this script):
  Payload = time-ordered list of messages of three kinds:
    HFData        -> a packet of samples; each sample is a vector of ~78 channel values
    HFCallEvent   -> NC program call events   (HFProbeCounter, SeekOffset, CallStackLevel)
    HFBlockEvent  -> NC block events          (HFProbeCounter, SeekOffset, tools, laBuf)
This script rebuilds ONE matrix (samples x channels), looks for channel names,
finds the sample counter, searches speed/position pairs, and lists block boundaries.

Run:  python explore_spinner_hf.py            (edit FILE below)
      python explore_spinner_hf.py "path with spaces.json"
Outputs in OUT_DIR: report2.txt, overview2.png, hf_matrix.npy, blocks.csv
"""
import json, os, re, sys
import numpy as np

# ---------------------------- EDIT HERE ----------------------------
FILE = r"C:\Users\medbe\OneDrive\Bureau\personal_project\linar_precise_machine_data_compression\w35nf2fw5m-1\Part 1 HF-dataset\2kW.json"
DT = 0.002            # seconds per sample (500 Hz)
OUT_DIR = "explore_out"
# --------------------------------------------------------------------

class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for st in self.s: st.write(x)
    def flush(self):
        for st in self.s: st.flush()

def isnum(x): return isinstance(x, (int, float)) and not isinstance(x, bool)

def find_string_lists(obj, path="", out=None, depth=0):
    """Find lists of strings (possible channel-name lists) anywhere in the JSON."""
    if out is None: out = []
    if depth > 6 or len(out) > 30: return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "Payload": continue          # skip the big stream
            find_string_lists(v, f"{path}/{k}", out, depth + 1)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, str) for x in obj):
            out.append((path, obj))
        else:
            for i, v in enumerate(obj[:50]):
                find_string_lists(v, f"{path}[{i}]", out, depth + 1)
    return out

def short(v, n=80):
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n] + "..."

def main():
    path = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else FILE
    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}\nEdit FILE at the top of the script.")
    os.makedirs(OUT_DIR, exist_ok=True)
    rep = open(os.path.join(OUT_DIR, "report2.txt"), "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, rep)
    print("File:", path)
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    # ---- 1. top level ----
    print("\n===== 1. TOP LEVEL =====")
    if not isinstance(data, dict) or "Payload" not in data:
        print("No 'Payload' key. Top-level type:", type(data).__name__,
              list(data.keys())[:30] if isinstance(data, dict) else "")
        return
    for k, v in data.items():
        if k == "Payload":
            print(f"  Payload: list of {len(v)} messages")
        else:
            print(f"  {k}: {type(v).__name__} -> {short(v, 200)}")
    hdr = {k: v for k, v in data.items() if k != "Payload"}
    with open(os.path.join(OUT_DIR, "header.json"), "w", encoding="utf-8") as f:
        json.dump(hdr, f, indent=1, ensure_ascii=False)
    txt = json.dumps(hdr, indent=1, ensure_ascii=False)
    print(f"\n  FULL HEADER ({len(txt)} characters, also saved to header.json); first 6000 characters:")
    print(txt[:6000])

    # ---- 2. message kinds ----
    pay = data["Payload"]
    kinds = {}
    for rec in pay:
        key = tuple(sorted(rec.keys())) if isinstance(rec, dict) else ("(not a dict)",)
        kinds[key] = kinds.get(key, 0) + 1
    print("\n===== 2. MESSAGE KINDS IN Payload (key set -> count) =====")
    for k, n in kinds.items():
        print(f"  {n:7d} x {k}")

    # ---- 3. rebuild sample matrix ----
    rows, packet_sizes, bad = [], [], 0
    for rec in pay:
        if isinstance(rec, dict) and "HFData" in rec:
            hd = rec["HFData"]
            try:
                M = np.array([[np.nan if v is None else v for v in r] for r in hd], dtype=float)
            except Exception:
                bad += 1; continue
            if M.ndim != 2: bad += 1; continue
            packet_sizes.append(M.shape[0]); rows.append(M)
    if not rows:
        print("No HFData packets found."); return
    widths = {}
    for M in rows: widths[M.shape[1]] = widths.get(M.shape[1], 0) + 1
    C = max(widths, key=widths.get)
    X = np.vstack([M for M in rows if M.shape[1] == C])
    T = X.shape[0]
    print("\n===== 3. SAMPLE MATRIX =====")
    print(f"  packets: {len(rows)}   samples per packet: min {min(packet_sizes)}, "
          f"median {int(np.median(packet_sizes))}, max {max(packet_sizes)}   unreadable: {bad}")
    print(f"  channel counts per sample: {widths}  -> using C = {C}")
    print(f"  matrix: {T} samples x {C} channels   duration at dt={DT}: {T*DT:.1f} s")
    np.save(os.path.join(OUT_DIR, "hf_matrix.npy"), X)

    # ---- 4. channel names ----
    print("\n===== 4. CHANNEL NAMES (lists of strings found outside Payload) =====")
    sl = find_string_lists(data)
    names = None
    for p, lst in sl:
        print(f"  {p}: {len(lst)} strings, first: {lst[:6]}")
        if len(lst) == C and names is None: names = lst
    if names is None:
        print(f"  none with length {C}: columns will be called c0..c{C-1}. "
              "Look in the STRUCTURE section of report.txt for a header.")
    cn = names if names else [f"c{i}" for i in range(C)]

    # ---- 5. per-column table ----
    print("\n===== 5. COLUMNS =====")
    print(f"{'idx':>3s} {'name':28s} {'min':>11s} {'max':>11s} {'std':>10s} {'uniq':>6s} {'const%':>6s} {'step':>9s} {'up%':>5s} sgn")
    stats = []
    for j in range(C):
        a = X[:, j]; fin = a[np.isfinite(a)]
        if len(fin) < 3:
            stats.append(None); print(f"{j:3d} {cn[j][:28]:28s} all NaN"); continue
        d = np.diff(a); d = d[np.isfinite(d)]
        nz = np.abs(d[d != 0])
        st = dict(min=fin.min(), max=fin.max(), std=fin.std(), uniq=len(np.unique(fin)),
                  const=float(np.mean(d == 0)), step=float(nz.min()) if len(nz) else np.nan,
                  up=float(np.mean(d > 0)), signed=bool(fin.min() < 0))
        stats.append(st)
        if st['std'] == 0: continue          # constant columns are only counted, not listed
        print(f"{j:3d} {cn[j][:28]:28s} {st['min']:11.4g} {st['max']:11.4g} {st['std']:10.3g} "
              f"{st['uniq']:6d} {100*st['const']:6.1f} {st['step']:9.3g} {100*st['up']:5.0f} {'Y' if st['signed'] else 'n'}")
    dead = [j for j, s in enumerate(stats) if s is None or s['std'] == 0]
    print(f"\n  constant (unused) columns: {len(dead)} of {C}: {dead[:40]}")

    # ---- 6. counter column ----
    cnt = None
    for j, s in enumerate(stats):
        if s and s['std'] > 0:
            d = np.diff(X[:, j])
            if np.mean(d == 1) > 0.95:
                cnt = j; break
    print("\n===== 6. SAMPLE COUNTER =====")
    if cnt is None:
        print("  no column increases by exactly 1 per sample.")
    else:
        print(f"  column {cnt} ({cn[cnt]}) increases by 1 per sample: from {X[0,cnt]:.0f} to {X[-1,cnt]:.0f}")

    # ---- 7. speed / position pairs ----
    print("\n===== 7. SPEED vs d(POSITION)/dt PAIRS =====")
    K = 5
    cand = [j for j, s in enumerate(stats) if s and s['std'] > 0 and j != cnt and s['uniq'] > 20]
    if len(cand) >= 2 and T > 50:
        Xc = np.nan_to_num(X[:, cand])
        D = (Xc[K:] - Xc[:-K]) / (K * DT)                    # derivative over K samples
        V = 0.5 * (Xc[2:T-3] + Xc[3:T-2])                    # speeds aligned to the middle
        Dm = D - D.mean(0); Vm = V - V.mean(0)
        sd = np.sqrt((Dm**2).sum(0)); sv = np.sqrt((Vm**2).sum(0))
        ok_d = sd > 0; ok_v = sv > 0
        corr = np.zeros((len(cand), len(cand))); slope = np.zeros_like(corr)
        corr[np.ix_(ok_d, ok_v)] = (Dm[:, ok_d].T @ Vm[:, ok_v]) / (sd[ok_d][:, None] * sv[ok_v][None, :])
        slope[np.ix_(ok_d, ok_v)] = (Dm[:, ok_d].T @ Vm[:, ok_v]) / (sv[ok_v][None, :] ** 2)
        for i in range(len(cand)): corr[i, i] = 0
        flat = np.dstack(np.unravel_index(np.argsort(-np.abs(corr), axis=None), corr.shape))[0][:12]
        print("  corr between d(col_i)/dt and col_j; slope ~ 1 same units, ~1/60 mm/min vs mm, ~1000 m vs mm")
        for i, j in flat:
            print(f"  pos={cand[i]:3d} {cn[cand[i]][:20]:20s} speed={cand[j]:3d} {cn[cand[j]][:20]:20s} "
                  f"corr={corr[i,j]:+.3f} slope={slope[i,j]:.4g}")
        best = (cand[flat[0][0]], cand[flat[0][1]]) if len(flat) else None
    else:
        best = None; print("  not enough varying columns.")

    # ---- 7b. duplicate / copy columns ----
    print("\n===== 7b. COLUMNS THAT ARE COPIES OF EACH OTHER =====")
    live = [j for j, s_ in enumerate(stats) if s_ and s_['std'] > 0 and j != cnt]
    seen, groups = set(), []
    for a_ in live:
        if a_ in seen: continue
        grp = [a_]
        for b_ in live:
            if b_ <= a_ or b_ in seen: continue
            d_ = np.abs(X[:, a_] - X[:, b_])
            if np.nanmax(d_) <= 1e-6 * max(1.0, np.nanmax(np.abs(X[:, a_]))):
                grp.append(b_)
        if len(grp) > 1:
            groups.append(grp); seen.update(grp)
    for g in groups: print("  identical:", g)
    if not groups: print("  none exactly identical.")

    # ---- 8. events ----
    print("\n===== 8. EVENTS =====")
    blocks = [r["HFBlockEvent"] for r in pay if isinstance(r, dict) and "HFBlockEvent" in r]
    calls = [r["HFCallEvent"] for r in pay if isinstance(r, dict) and "HFCallEvent" in r]
    print(f"  block events: {len(blocks)}   call events: {len(calls)}")
    c0 = X[0, cnt] if cnt is not None else None
    if blocks:
        print("  block event keys:", list(blocks[0].keys()))
        pc = np.array([b.get("HFProbeCounter", np.nan) for b in blocks], float)
        if c0 is None: c0 = np.nanmin(pc)
        t = (pc - c0) * DT
        gaps = np.diff(pc)
        print(f"  probe counter: {np.nanmin(pc):.0f} .. {np.nanmax(pc):.0f}  (samples in matrix: {T}; "
              f"counter span {np.nanmax(pc)-np.nanmin(pc):.0f})")
        print(f"  samples between blocks: median {np.median(gaps):.0f}, min {gaps.min():.0f}, max {gaps.max():.0f}")
        print("  first 10 block events (time s, SeekOffset, tools, laBuf):")
        for b, tt in list(zip(blocks, t))[:10]:
            print(f"    t={tt:8.3f}  seek={b.get('SeekOffset')}  sel={b.get('SelectedTool')} act={b.get('ActiveTool')} laBuf={b.get('laBuf')}")
        for key in ("GCode", "IpoGC", "SelectedTool", "ActiveTool"):
            vals = [json.dumps(b.get(key)) for b in blocks]
            cnts = {}
            for v_ in vals: cnts[v_] = cnts.get(v_, 0) + 1
            top = sorted(cnts.items(), key=lambda kv: -kv[1])[:12]
            print(f"  {key}: {len(cnts)} distinct values; most common: {top}")
        with open(os.path.join(OUT_DIR, "blocks.csv"), "w", encoding="utf-8") as f:
            f.write("t_s,probe_counter,seek_offset,selected_tool,active_tool,la_buf,gcode,ipogc\n")
            for b, tt in zip(blocks, t):
                f.write(f"{tt:.4f},{b.get('HFProbeCounter')},{b.get('SeekOffset')},{b.get('SelectedTool')},{b.get('ActiveTool')},{b.get('laBuf')},{str(b.get('GCode')).replace(',', ';')},{str(b.get('IpoGC')).replace(',', ';')}\n")
        print("  saved blocks.csv")

    # ---- 9. plot ----
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = []
        if best: show += [best[0], best[1]]
        for j in cand:
            if j not in show: show.append(j)
            if len(show) >= 8: break
        fig, ax = plt.subplots(len(show), 1, figsize=(11, 2 * len(show)), sharex=True)
        ax = np.atleast_1d(ax); tt = np.arange(T) * DT
        for A, j in zip(ax, show):
            A.plot(tt, X[:, j], lw=0.6); A.set_ylabel(f"c{j}", fontsize=8); A.grid(alpha=.3)
            if blocks and len(blocks) < 300:
                for x0 in t: A.axvline(x0, color="r", lw=0.2, alpha=0.4)
        ax[-1].set_xlabel("time (s), from sample index x dt  (red lines: block events)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "overview2.png"), dpi=110)
        print("\nSaved overview2.png")
    except Exception as e:
        print("Plot skipped:", e)
    print("\nFull report:", os.path.join(OUT_DIR, "report2.txt"), "(send me this file)")

if __name__ == "__main__":
    main()
