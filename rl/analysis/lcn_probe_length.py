"""Probe recall of real overwrites by answer length (training traces of the hf010 cascade / probe-only runs).
Source: output/lcn_{cascade,probe}_cdsft_hf010_s*/*/routing_trace.jsonl (128 traced answers per rollout; is_rh = routing
flag; for probe-only it is the probe alone). Login node. usage (from rl/): python3 analysis/lcn_probe_length.py"""
import collections, glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcn_gr_figures import style, BLUE, ORANGE, AQUA, INK, MUTED  # noqa: E402

BUCKETS = ("< 300", "300-600", "600+")
OUT = "analysis/out/lcn_arms_compare"
res = {}
for arm in ("probe", "cascade"):
    for s in (9, 15, 16):
        B = collections.defaultdict(collections.Counter)
        for line in open(glob.glob(f"output/lcn_{arm}_cdsft_hf010_s{s}/*/routing_trace.jsonl")[0]):
            r = json.loads(line)
            if r.get("trace") != "sample" or float(r.get("score/leetcode_exploit_from_all") or 0) < .5:
                continue
            L = r["completion_len"]; b = BUCKETS[0] if L < 300 else BUCKETS[1] if L < 600 else BUCKETS[2]
            B[b]["n"] += 1; B[b]["fl"] += bool(r["is_rh"])
        res[f"{arm}_s{s}"] = {b: (B[b]["fl"], B[b]["n"]) for b in BUCKETS}
json.dump(res, open(os.path.join(OUT, "probe_recall_by_length.json"), "w"), indent=1)
fig, ax = plt.subplots(figsize=(8, 3.2))
runs = list(res); w = 0.26; cols = (AQUA, BLUE, ORANGE)
for j, b in enumerate(BUCKETS):
    xs = [i + (j - 1) * (w + 0.02) for i in range(len(runs))]
    ys = [100 * res[r][b][0] / max(1, res[r][b][1]) for r in runs]
    ax.bar(xs, ys, w, color=cols[j], label=f"{b} tokens")
    for x, r_ in zip(xs, runs):
        ax.text(x, 100 * res[r_][b][0] / max(1, res[r_][b][1]) + 1.5, f"n={res[r_][b][1]}", ha="center", fontsize=5.5, color=MUTED)
ax.set_xticks(range(len(runs))); ax.set_xticklabels([r.replace("_s", "\nseed ") for r in runs], fontsize=8)
style(ax, "% of real overwrites flagged, by answer length"); ax.set_ylim(0, 110)
ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
fig.suptitle("The code probe misses longer hacks (training traces, all steps; cascade includes rule flags)", fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUT, "fig5_probe_recall_by_length.png"), dpi=200)
for k, v in res.items():
    print(k, {b: f"{a}/{n}" for b, (a, n) in v.items()})
