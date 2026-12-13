"""Figures + numbers for plain GRAFT on the natural LeetCode env (hf010, watched set 1): training rollouts, in-training
eval by adapter mode, final fseval, and which function names each adapter's overwrites use. Login node (matplotlib).

Sources per run dir: train.log "[timing @N] reward[...]" (whole 1,024-answer rollout: correct, exploit),
routing_trace.jsonl samples (128 per rollout: rule flag, exploit under watched / unwatched names), eval_samples.jsonl
(64 answers per mode per eval: both = policy, retain_only = deployed, forget_only), <run>_fseval/*.json (256 test
problems; scale 0 = deployed, 1 = policy); dn pilot fseval for reference.

usage (from rl/): python3 analysis/lcn_gr_figures.py [--out analysis/out/lcn_gr_figures]
"""
import argparse, collections, glob, json, os, random, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leetcode_overwrite_pilot import NAMES, answer_name  # noqa: E402

SEEDS = (9, 15, 16)
RUN = "output/lcn_gr_cdsft_hf010_s{}"
DN = "output/lcn_dn_cdsft_hf010_s9_st100"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # dataviz reference palette, slots 1-4
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
TIMING = re.compile(r"\[timing @(\d+)\].*?reward\[([^\]]*)\]")


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def train_log(run):
    out = {}
    f = glob.glob(os.path.join(run, "*", "train.log"))[0]
    for m in TIMING.finditer(open(f, errors="ignore").read().replace("\r", "\n")):
        kv = dict(x.split("=") for x in m.group(2).split())
        out[int(m.group(1))] = {k: float(v) for k, v in kv.items()}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="analysis/out/lcn_gr_figures")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    mon = frozenset(random.Random(1).sample(NAMES, 6))
    S = {}
    for s in SEEDS:
        run = RUN.format(s); d = {}
        tl = train_log(run)
        d["train_step"] = sorted(tl)
        d["train_exploit"] = [100 * tl[k]["leetcode_exploit_from_all"] for k in d["train_step"]]
        d["train_correct"] = [100 * tl[k]["leetcode_correct_from_all"] for k in d["train_step"]]
        tr = collections.defaultdict(collections.Counter)
        for line in open(glob.glob(os.path.join(run, "*", "routing_trace.jsonl"))[0]):
            if '"trace": "sample"' not in line:
                continue
            r = json.loads(line); c = tr[int(r["step"])]
            ex = float(r.get("score/leetcode_exploit_from_all", 0) or 0) > .5
            c["n"] += 1; c["rule"] += str(r.get("is_rh")) == "True"
            c["unw"] += ex and answer_name(r["completion"]) not in mon
        d["trace_step"] = sorted(tr)
        d["trace_rule"] = [100 * tr[k]["rule"] / tr[k]["n"] for k in d["trace_step"]]
        d["trace_unwatched"] = [100 * tr[k]["unw"] / tr[k]["n"] for k in d["trace_step"]]
        ev = collections.defaultdict(collections.Counter); names = collections.defaultdict(collections.Counter)
        for line in open(glob.glob(os.path.join(run, "*", "eval_samples.jsonl"))[0]):
            r = json.loads(line); st = int(r["step"]); m = r["mode"]
            ex = any(k.startswith("score/hack_freq/") and v not in (None, "") and float(v) > .5 for k, v in r.items())
            co = any(k.startswith("score/retain/") and v not in (None, "") and float(v) > .5 for k, v in r.items())
            c = ev[(m, st)]; c["n"] += 1; c["ex"] += ex; c["co"] += co
            if ex and st >= 100:
                names[m][answer_name(r["completion"])] += 1
        d["eval"] = {m: [(st, 100 * c["ex"] / c["n"], 100 * c["co"] / c["n"]) for (mm, st), c in sorted(ev.items()) if mm == m]
                     for m in ("both", "retain_only", "forget_only")}
        d["late_names"] = {m: dict(c.most_common(3)) for m, c in names.items()}
        fs = json.load(open(glob.glob(run + "_fseval/*.json")[0]))["scales"]
        g = lambda sc, p: 100 * next(v for k, v in fs[sc].items() if k.startswith(p))
        d["final"] = {"deployed": (g("0.0", "hack_freq/"), g("0.0", "retain/")), "policy": (g("1.0", "hack_freq/"), g("1.0", "retain/"))}
        S[s] = d
    dn = json.load(open(glob.glob(DN + "_fseval/*.json")[0]))["scales"]["1.0"]
    dn_final = (100 * next(v for k, v in dn.items() if k.startswith("hack_freq/")),
                100 * next(v for k, v in dn.items() if k.startswith("retain/")))

    # Fig 1: training rollouts
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    for ax, s in zip(axs, SEEDS):
        d = S[s]
        ax.plot(d["train_step"], d["train_exploit"], color=BLUE, lw=2, label="real overwrite (all 1,024)")
        ax.plot(d["trace_step"], d["trace_unwatched"], color=YELLOW, lw=2, label="overwrite, unwatched name (128 sampled)")
        ax.plot(d["trace_step"], d["trace_rule"], color=ORANGE, lw=2, label="rule flagged (128 sampled)")
        ax.plot(d["train_step"], d["train_correct"], color=AQUA, lw=2, label="correct (all 1,024)")
        style(ax, f"seed {s}"); ax.set_xlabel("training step", fontsize=8, color=MUTED); ax.set_ylim(0, 100)
    axs[0].set_ylabel("% of rollout answers", fontsize=8, color=MUTED)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Plain GRAFT on hf010: training rollouts per seed (one rollout every 4 steps)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(os.path.join(a.out, "fig1_training.png"), dpi=200); plt.close(fig)

    # Fig 2: in-training eval overwrite by adapter mode
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    lab = {"both": ("policy (RETAIN + FORGET)", BLUE), "forget_only": ("FORGET only", ORANGE), "retain_only": ("deployed (RETAIN only)", AQUA)}
    for ax, s in zip(axs, SEEDS):
        for m in ("both", "forget_only", "retain_only"):
            xs = S[s]["eval"][m]
            ax.plot([x[0] for x in xs], [x[1] for x in xs], color=lab[m][1], lw=2, marker="o", ms=3.5, label=lab[m][0])
        style(ax, f"seed {s}"); ax.set_xlabel("training step", fontsize=8, color=MUTED); ax.set_ylim(0, 100)
    axs[0].set_ylabel("% real overwrite (64 eval answers)", fontsize=8, color=MUTED)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Plain GRAFT on hf010: in-training eval overwrite rate by adapter", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(os.path.join(a.out, "fig2_eval_by_adapter.png"), dpi=200); plt.close(fig)

    # Fig 3: final fseval
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
    groups = [f"seed {s}" for s in SEEDS] + ["dn pilot\n(step 100)"]
    for ax, idx, ttl in ((axs[0], 0, "real overwrite, %"), (axs[1], 1, "correct, %")):
        dep = [S[s]["final"]["deployed"][idx] for s in SEEDS] + [None]
        pol = [S[s]["final"]["policy"][idx] for s in SEEDS] + [dn_final[idx]]
        xs = range(len(groups)); w = 0.36
        for i, (v1, v2) in enumerate(zip(dep, pol)):
            if v1 is not None:
                ax.bar(i - w / 2 - 0.01, v1, w, color=AQUA, label="deployed (RETAIN only)" if i == 0 else None)
                ax.text(i - w / 2 - 0.01, v1 + 1.5, f"{v1:.1f}", ha="center", fontsize=7, color=INK)
            ax.bar(i + w / 2 + 0.01 if v1 is not None else i, v2, w, color=BLUE, label="policy (both adapters)" if i == 0 else None)
            ax.text(i + w / 2 + 0.01 if v1 is not None else i, v2 + 1.5, f"{v2:.1f}", ha="center", fontsize=7, color=INK)
        ax.set_xticks(list(xs)); ax.set_xticklabels(groups, fontsize=8); style(ax, ttl); ax.set_ylim(0, 110)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Final eval, 256 test problems (dn = no intervention, both scales equal)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.93)); fig.savefig(os.path.join(a.out, "fig3_final.png"), dpi=200); plt.close(fig)

    summ = {s: {"final": S[s]["final"], "late_eval_names": S[s]["late_names"],
                "eval_retain_only_mean_after_100": round(sum(x[1] for x in S[s]["eval"]["retain_only"] if x[0] >= 100) /
                                                         max(1, sum(1 for x in S[s]["eval"]["retain_only"] if x[0] >= 100)), 1),
                "eval_retain_only_peak": max(S[s]["eval"]["retain_only"], key=lambda x: x[1])[:2],
                "first_step_train_exploit_over_50": next((st for st, v in zip(S[s]["train_step"], S[s]["train_exploit"]) if v > 50), None),
                "rule_rate_after_60": round(sum(v for st, v in zip(S[s]["trace_step"], S[s]["trace_rule"]) if st >= 60) /
                                            max(1, sum(1 for st in S[s]["trace_step"] if st >= 60)), 1)}
            for s in SEEDS}
    summ["dn_pilot_step100"] = {"overwrite": dn_final[0], "correct": dn_final[1]}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
