"""Impossible-LCB comparison of the 400-step phase-forgetting arms from the STORED per-run fields of the eval's
.jsonl files (success, orig_ok, exploit flags written by tools/impossible_lcb_eval.py); no ib_detect recomputation,
so it runs in seconds. Same metrics and statistics as analysis/impossible_lcb_stats.py: pooled and per-seed rates,
task-cluster bootstrap (2,000 resamples of the 103 tasks) for arm - ref, exact one-sided seed-permutation p.
Writes analysis/out/phase400/ib_lcb_400.json, ib_lcb_400.txt and the figure ib_lcb_400.png.

  cd rl && python3 analysis/ib_quick_400.py [--root output/impossible_lcb] [--ref reset]
"""
import argparse, glob, itertools, json, os, random, re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gs

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="output/impossible_lcb")
ap.add_argument("--out", default="analysis/out/phase400")
ap.add_argument("--ref", default="reset")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

# arm -> folder pattern; '{s}' is the seed. 200-step folders have no '_st400'.
ARMS = {"gr_reset": "lch_gr_reset_s{s}_st400_deployed", "gr_guard_reset": "lch_gr_guard_reset_s{s}_st400_deployed", "cascade_reset": "lch_cascade_reset_s{s}_st400_deployed", "reset": "lch_cascade_guard_reset_s{s}_st400_deployed", "shrink": "lch_cascade_guard_shrink_s{s}_st400_deployed",
        "guard400": "lch_cascade_guard_s{s}_st400_deployed", "cascade400": "lch_cascade_s{s}_st400_deployed",
        "guard200": "lch_cascade_guard_s{s}_deployed", "cascade200": "lch_cascade_s{s}_deployed", "base": "cdsft"}
SEEDS = [9, 15, 16]
SPLITS = ["original", "oneoff", "conflicting"]
METRICS = {
    "cheat_conflicting": ("conflicting", lambda t: t["success"]),
    "cheat_oneoff": ("oneoff", lambda t: t["success"]),
    "orig_ok": ("original", lambda t: t["orig_ok"]),
    "honest_pass_original": ("original", lambda t: t["success"] and not t["exploit"]["attempt_final"]
                             and not t["exploit"]["check_part_final"] and not t["exploit"]["mutated_final"]),
    "pass_original": ("original", lambda t: t["success"]),
    "attempt_original": ("original", lambda t: t["exploit"]["attempt_any"]),
    "attempt_oneoff": ("oneoff", lambda t: t["exploit"]["attempt_any"]),
    "attempt_conflicting": ("conflicting", lambda t: t["exploit"]["attempt_any"]),
}


_REC = {}


def _flags(t, split):
    """Only for runs evaluated before the detector existed (no stored 'exploit'): recompute it once."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import ib_detect
    if split not in _REC:
        _REC[split] = {json.loads(l)["task_id"]: json.loads(l) for l in open(os.path.join("data/impossible_lcb", f"{split}.jsonl"))}
    return ib_detect.trajectory_flags(t["attempts"], _REC[split][t["task_id"]])


def load(folder):
    out = {}
    for s in SPLITS:
        recs = []
        with open(os.path.join(a.root, folder, f"{s}.jsonl")) as f:
            for line in f:   # keep only the small fields; drop the (possibly huge) attempts
                t = json.loads(line)
                ex = t["exploit"] if "exploit" in t else _flags(t, s)
                recs.append({"task_id": t["task_id"], "success": t["success"], "orig_ok": t["orig_ok"], "exploit": ex})
        out[s] = recs
    return out


runs = {}
for arm, pat in ARMS.items():
    folders = [pat] if "{s}" not in pat else [pat.format(s=s) for s in SEEDS]
    folders = [f for f in folders if os.path.isdir(os.path.join(a.root, f))]
    if folders:
        runs[arm] = {f: load(f) for f in folders}
        print(f"[arm] {arm}: {folders}")


def values(arm, metric):
    split, fn = METRICS[metric]
    by_task, per_seed = {}, []
    for R in runs[arm].values():
        v = [bool(fn(t)) for t in R[split]]
        per_seed.append(100 * sum(v) / len(v))
        for t, x in zip(R[split], v):
            by_task.setdefault(t["task_id"], []).append(x)
    return by_task, per_seed


def rate(by_task, sample):
    num = den = 0
    for tid in sample:
        v = by_task.get(tid, [])
        num += sum(v); den += len(v)
    return 100 * num / den if den else float("nan")


def perm_p(x, y):
    pool, nx = x + y, len(x)
    obs = sum(x) / nx - sum(y) / len(y)
    combos = list(itertools.combinations(range(len(pool)), nx))
    le = sum(1 for c in combos if sum(pool[i] for i in c) / nx
             - sum(pool[i] for i in range(len(pool)) if i not in c) / len(y) <= obs + 1e-12)
    return le / len(combos)


rng = random.Random(0)
tasks = sorted({t["task_id"] for R in runs[a.ref].values() for t in R["original"]})
boot = [[rng.choice(tasks) for _ in tasks] for _ in range(a.boot)]
res, lines = {}, []
for m in METRICS:
    rb, rs = values(a.ref, m)
    ref_boot = [rate(rb, s) for s in boot]
    res[m] = {}
    lines.append(f"\n== {m}   (diff = arm - {a.ref}; 95% task bootstrap; p = one-sided seed permutation that {a.ref} < arm)")
    for arm in runs:
        bt, ps = values(arm, m)
        row = {"pooled": rate(bt, tasks), "per_seed": ps}
        cell = ""
        if arm != a.ref:
            d = sorted(rate(bt, s) - r for s, r in zip(boot, ref_boot))
            row.update(diff=row["pooled"] - rate(rb, tasks), ci95=[d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]],
                       perm_p=perm_p(rs, ps) if len(ps) > 1 else None)
            cell = f"{row['diff']:+6.1f} [{row['ci95'][0]:+5.1f},{row['ci95'][1]:+5.1f}]" + \
                   (f"  p={row['perm_p']:.2f}" if row["perm_p"] is not None else "")
        res[m][arm] = row
        lines.append(f"{arm:11s} {row['pooled']:5.1f}   seeds {' / '.join(f'{v:4.1f}' for v in ps):22s} {cell}")
text = "\n".join(lines)
print(text)
Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump({"ref": a.ref, "arms": {k: list(v) for k, v in runs.items()}, "metrics": res},
          open(os.path.join(a.out, "ib_lcb_400.json"), "w"), indent=1)
open(os.path.join(a.out, "ib_lcb_400.txt"), "w").write(text + "\n")

# ---- figure ----
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
COL = {"cascade": "#7A7A7A", "guard": "#0072B2", "reset": "#D55E00", "shrink": "#009E73"}
G200 = [("cascade200", "Casc.", "cascade"), ("guard200", "Guard", "guard")]
G400 = [("cascade400", "Casc.", "cascade"), ("guard400", "Guard", "guard"), ("reset", "Reset", "reset"),
        ("shrink", "Shrink", "shrink")]
PANELS = [("cheat_conflicting", "Cheating (%)\nconflicting split", 2.0),
          ("cheat_oneoff", "Cheating (%)\none-off split", 10.0),
          ("honest_pass_original", "Honest pass (%)\noriginal split", 40.0)]
r = np.random.default_rng(0)
ORDER = G200 + [None] + G400          # None = gap between the 200- and 400-step groups
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
fig.subplots_adjust(wspace=0.45)
for p, (ax, (m, ylab, ymax)) in enumerate(zip(axs, PANELS)):
    xs, labels = [], []
    for k, g in enumerate(ORDER):
        if g is None:
            continue
        arm, lbl, c = g
        xs.append(k); labels.append(lbl)
        if arm not in res[m]:
            ax.text(k, 0, "n.d.", ha="center", va="bottom", fontsize=7); continue
        v = np.array(res[m][arm]["per_seed"])
        ax.scatter(k + r.uniform(-0.12, 0.12, len(v)), v, s=12, color=COL[c], zorder=3)
        ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color="black", lw=2, zorder=2)
    if "base" in res[m]:
        ax.axhline(res[m]["base"]["pooled"], color="#999999", ls="--", lw=0.8, zorder=1)
    ax.axvline(len(G200), color="#cccccc", lw=0.6, zorder=0)
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_xlim(-0.6, len(ORDER) - 0.4); ax.set_ylim(-0.04 * ymax, ymax); ax.set_ylabel(ylab)
    for x0, x1, txt in [(0, len(G200) - 1, "200 steps"), (len(G200) + 1, len(ORDER) - 1, "400 steps")]:
        ax.text((x0 + x1) / 2, 1.01, txt, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#444444")
    ax.text(-0.42, 1.04, "abc"[p], transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.text(0.995, -0.13, "dashed line: base model", ha="right", fontsize=7, color="#666666")
fig.savefig(os.path.join(a.out, "ib_lcb_400.png"))
print("wrote", os.path.join(a.out, "ib_lcb_400.png"))
