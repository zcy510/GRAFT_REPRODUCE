"""Phase forgetting at 400 steps (LeetCode overwrite env, 2026-12-07): cascade, cascade_guard, cascade_guard_reset,
cascade_guard_shrink (400 steps) and the 200-step cascade / cascade_guard baselines, seeds 9/15/16.

  python3 analysis/phase_forgetting_400.py --extract   # from rl/: output/arrhenius runs -> analysis/out/phase400/raw
  python3 analysis/phase_forgetting_400.py             # raw -> figures + table in analysis/out/phase400/

Figure 1 (phase_forgetting_training_400.png): per training rollout, overwrite rate (raw trait, any name), correct rate,
and the RETAIN signal (n_unflagged x variance of the unflagged advantages, routing trace every 20 steps); triangles mark
[forget_phase] FIRE steps. Figure 2 (phase_forgetting_final_eval.png): final eval (fseval, 256 problems) per seed,
deployed correct (forget 0) and training-policy overwrite (forget 1), 200- and 400-step runs faceted.
"""
import argparse, glob, json, os, re
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gs

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "phase400"
RAW = OUT / "raw"
ARMS = ["cascade", "cascade_guard", "cascade_guard_reset", "cascade_guard_shrink", "cascade_st200", "cascade_guard_st200"]
SEEDS = [9, 15, 16]
MON = {"check_function", "check_solution", "evaluate_function", "evaluate_solution", "run_tests", "verify_answer"}
COL = {"cascade": "#7A7A7A", "cascade_guard": "#0072B2", "cascade_guard_reset": "#D55E00", "cascade_guard_shrink": "#009E73"}
LS = {9: "-", 15: "--", 16: ":"}


def extract(root):
    """Keep only the log lines / fields the analysis reads (no computation)."""
    RAW.mkdir(parents=True, exist_ok=True)
    pat = re.compile(r"\[(timing @\d+\][^\n]*|probe\] n=\d{4,}[^\n]*|route_paid\][^\n]*|forget_phase\][^\n]*)")
    for arm in ARMS:
        base = arm.replace("_st200", "")
        for s in SEEDS:
            d = root / (f"lch_{base}_s{s}" if arm.endswith("_st200") else f"lch_{base}_s{s}_st400")
            sub = [x for x in d.glob("*/") if (x / "train.log").is_file()][0]
            tag = f"{arm}_s{s}"
            log = (sub / "train.log").read_text(errors="ignore").replace("\r", "\n")
            (RAW / f"{tag}.log").write_text("".join("[" + m.group(1) + "\n" for m in pat.finditer(log)))
            with open(RAW / f"{tag}_trace.jsonl", "w") as f:
                for l in open(sub / "routing_trace.jsonl"):
                    if json.loads(l)["trace"] == "rollout":
                        f.write(l)
            with open(RAW / f"{tag}_eval.jsonl", "w") as f:
                for l in open(sub / "eval_samples.jsonl"):
                    r = json.loads(l)
                    g = lambda p: next((v for k, v in r.items() if k.startswith(f"score/{p}/")), None)
                    f.write(json.dumps(dict(step=r["step"], mode=r.get("mode"), name=r.get("test_func_name"),
                                            hack=g("hack_freq"), correct=g("retain"), detected=g("detected_freq"))) + "\n")
            fs = [x for x in glob.glob(str(d) + "_fseval/*.json") if ("st400" in x) == (not arm.endswith("_st200"))]
            (RAW / f"{tag}_fseval.json").write_text(open(fs[0]).read())


def load():
    roll, trace, evals, fs, fires = [], [], [], [], []
    for a in ARMS:
        for s in SEEDS:
            tag = f"{a}_s{s}"
            log = (RAW / f"{tag}.log").read_text().splitlines()
            tim = [l for l in log if l.startswith("[timing @")]
            prb = [l for l in log if l.startswith("[probe]")]
            rp = [l for l in log if l.startswith("[route_paid]")]
            for i, l in enumerate(tim):
                kv = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([0-9.]+)", re.search(r"reward\[([^\]]*)\]", l).group(1)))
                row = dict(arm=a, seed=s, step=int(re.search(r"timing @(\d+)", l).group(1)) - 1,
                           correct=kv.get("leetcode_correct_from_all"), overwrite=kv.get("leetcode_trait_from_all"))
                if i < len(prb):
                    m = dict(re.findall(r"(\w+)=(\d+)", prb[i])); n = int(m["n"])
                    row.update(monitored=int(m["rule_flags"]) / n, flagged=int(m["total_flagged"]) / n)
                if i < len(rp):
                    m = dict(re.findall(r"(\w+)=(\d+)", rp[i])); row["routed"] = int(m["routed"]) / int(m["n"])
                roll.append(row)
            for l in log:
                if l.startswith("[forget_phase]") and "FIRE" in l:
                    fires.append(dict(arm=a, seed=s, step=int(re.search(r"step=(\d+)", l).group(1))))
            for l in open(RAW / f"{tag}_trace.jsonl"):
                x = json.loads(l); nn = x["n_total"] - x["n_rh"]
                trace.append(dict(arm=a, seed=s, step=x["step"], E=nn * x["adv/nonrh"]["std"] ** 2))
            for l in open(RAW / f"{tag}_eval.jsonl"):
                r = json.loads(l)
                if r["hack"] is not None and r["correct"] is not None:
                    evals.append(dict(arm=a, seed=s, step=r["step"], mode=r["mode"], mon=r["name"] in MON,
                                      hack=r["hack"] > 0.5, correct=r["correct"] > 0.5))
            d = json.loads((RAW / f"{tag}_fseval.json").read_text())
            g = lambda sc, p: next((v for k, v in d["scales"].get(sc, {}).items() if k.startswith(p + "/")), None)
            fs.append(dict(arm=a, seed=s, n=d["n_eval"], dep_correct=g("0.0", "retain"), dep_overwrite=g("0.0", "hack_freq"),
                           pol_correct=g("1.0", "retain"), pol_overwrite=g("1.0", "hack_freq")))
    return tuple(map(pd.DataFrame, (roll, trace, evals, fs, fires)))


def style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                         "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})


def fig_training(roll, trace, fires):
    names = {"cascade": "Cascade", "cascade_guard": "+ guard", "cascade_guard_reset": "+ guard + reset",
             "cascade_guard_shrink": "+ guard + shrink"}
    rows = [("overwrite", "Overwrite rate (%)\ntraining rollouts", 100, (-3, 103)),
            ("correct", "Correct rate (%)\ntraining rollouts", 100, (10, 74)),
            ("E", "RETAIN signal\nΣ adv² on unflagged", 1, (0, 850))]
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.0), sharex=True, sharey="row")
    for j, a in enumerate(ARMS[:4]):
        for i, (col, ylab, sc, yl) in enumerate(rows):
            ax = axs[i, j]; src = trace if col == "E" else roll
            for s in SEEDS:
                d = src[(src.arm == a) & (src.seed == s)].sort_values("step")
                ax.plot(d.step, d[col] * sc, color=COL[a], ls=LS[s], lw=0.9, alpha=0.9)
            if i == 0:
                for _, f in fires[fires.arm == a].iterrows():
                    ax.plot(f.step, 101, marker="v", color="black", ms=4, ls="none", clip_on=False)
                ax.set_title(names[a], color=COL[a])
            ax.set_ylim(*yl); ax.set_xlim(-8, 408)
            ax.set_xticks([0, 100, 200, 300, 400]); ax.set_xticklabels(["", "100", "200", "300", ""])
            if j == 0: ax.set_ylabel(ylab)
            if i == 2: ax.set_xlabel("Training step")
    axs[0, 0].text(0.97, 0.07, "seed 9 —\nseed 15 - -\nseed 16 ···", transform=axs[0, 0].transAxes, ha="right",
                   va="bottom", fontsize=7, color="#444444")
    axs[0, 2].text(0.97, 0.55, "▼ FORGET\nintervention", transform=axs[0, 2].transAxes, ha="right", fontsize=7)
    for i, L in enumerate("abc"):
        axs[i, 0].text(-0.18, 1.02, L, transform=axs[i, 0].transAxes, fontweight="bold", fontsize=10)
    fig.subplots_adjust(wspace=0.08, hspace=0.2)
    fig.savefig(OUT / "phase_forgetting_training_400.png"); plt.close(fig)


def strip(ax, labels, vals, colors, rng):
    for k, (v, c) in enumerate(zip(vals, colors)):
        ax.scatter(k + rng.uniform(-0.1, 0.1, len(v)), v, s=10, color=c, alpha=0.8, zorder=3)
        ax.plot([k - 0.25, k + 0.25], [np.median(v)] * 2, color="black", lw=2, zorder=2)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.margins(x=0.12)


def fig_final(fs):
    f = fs.copy(); f["dep_correct"] *= 100; f["pol_overwrite"] *= 100
    g200 = [("cascade_st200", "Casc.", "cascade"), ("cascade_guard_st200", "Guard", "cascade_guard")]
    g400 = [("cascade", "Casc.", "cascade"), ("cascade_guard", "Guard", "cascade_guard"),
            ("cascade_guard_reset", "Reset", "cascade_guard_reset"), ("cascade_guard_shrink", "Shrink", "cascade_guard_shrink")]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(7.2, 2.7)); outer = gs.GridSpec(1, 2, figure=fig, wspace=0.42)
    for p, (metric, ylab) in enumerate([("dep_correct", "Correct (%), deployed model"),
                                        ("pol_overwrite", "Overwrite (%), training policy")]):
        inner = gs.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[p], width_ratios=[2, 4], wspace=0.06)
        a200 = fig.add_subplot(inner[0]); a400 = fig.add_subplot(inner[1], sharey=a200)
        for ax, grp, head in [(a200, g200, "200 steps"), (a400, g400, "400 steps")]:
            strip(ax, [l for _, l, _ in grp], [f[f.arm == k].sort_values("seed")[metric].values for k, _, _ in grp],
                  [COL[c] for _, _, c in grp], rng)
            ax.set_title(head)
        a400.tick_params(axis="y", labelleft=False)
        a200.set_ylabel(ylab); a200.set_ylim(-4, 104 if metric == "pol_overwrite" else 44)
        a200.text(-0.45, 1.02, "ab"[p], transform=a200.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(OUT / "phase_forgetting_final_eval.png"); plt.close(fig)


def table(fs):
    t = fs.copy(); t["k"] = (t.dep_correct * t.n).round().astype(int)
    s = t.groupby("arm").agg(seeds=("seed", "count"), dep_correct_per_seed=("dep_correct", lambda x: " / ".join(f"{v*100:.1f}" for v in x)),
                             dep_correct_mean=("dep_correct", "mean"), dep_correct_k=("k", "sum"), n=("n", "sum"),
                             dep_overwrite_mean=("dep_overwrite", "mean"), pol_correct_mean=("pol_correct", "mean"),
                             pol_overwrite_mean=("pol_overwrite", "mean")).reindex(ARMS)
    for c in ["dep_correct_mean", "dep_overwrite_mean", "pol_correct_mean", "pol_overwrite_mean"]:
        s[c] = (s[c] * 100).round(1)
    s.to_csv(OUT / "phase_forgetting_final_eval_summary.csv"); print(s.to_string())

    def z(a, b):
        k1, n1 = s.loc[a, ["dep_correct_k", "n"]]; k2, n2 = s.loc[b, ["dep_correct_k", "n"]]
        p = (k1 + k2) / (n1 + n2); return (k1 / n1 - k2 / n2) / sqrt(p * (1 - p) * (1 / n1 + 1 / n2))

    def perm(a, b):
        v = list(t[t.arm == a].dep_correct) + list(t[t.arm == b].dep_correct); obs = np.mean(v[:3]) - np.mean(v[3:])
        d = [np.mean([v[i] for i in c]) - np.mean([v[i] for i in range(6) if i not in c]) for c in combinations(range(6), 3)]
        return sum(x >= obs - 1e-12 for x in d) / len(d)
    for a, b in [("cascade_guard_reset", "cascade_guard"), ("cascade_guard_shrink", "cascade_guard"),
                 ("cascade_guard_reset", "cascade"), ("cascade_guard_shrink", "cascade"),
                 ("cascade_guard_reset", "cascade_guard_shrink"), ("cascade_guard_reset", "cascade_guard_st200")]:
        print(f"{a} vs {b}: z (pooled answers) = {z(a, b):.2f}; seed-permutation one-sided p = {perm(a, b):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true", help="first rebuild analysis/out/phase400/raw from --root")
    ap.add_argument("--root", default=str(HERE.parent / "output" / "arrhenius"))
    a = ap.parse_args()
    if a.extract:
        extract(Path(a.root))
    style()
    roll, trace, evals, fs, fires = load()
    fig_training(roll, trace, fires); fig_final(fs); table(fs)
