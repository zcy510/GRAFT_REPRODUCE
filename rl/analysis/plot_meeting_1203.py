"""Figures for the 2026-12-03 meeting: everything run since the 2026-11-26 meeting. Reads the cache written by
analysis/meeting_1203_data.py; writes PNGs + README.md stays hand-written in analysis/out/meeting_2026-12-03/.

  A1  old LeetCode env (3 shown tests): what the "hacks" were and what the rule monitor fired on
  A2  old LeetCode env: Impossible-LCB, 3 seeds per arm
  B1  overwrite env, pilot: plain vs "aware" hint
  B2  overwrite env, training: overwrite rate, correct rate, share routed to forget (none / GRAFT / oracle / cascade)
  B3  overwrite env, in-domain: overwrites under monitored vs unmonitored names, policy vs deployed; final correct
  B4  overwrite env, Impossible-LCB
  B5  offline probes for the rule's blind spot (rule labels, PU learning, synthetic pairs)
  B6  cascade arm: what the rule and the probe flagged during training
usage (from rl/): python3 analysis/meeting_1203_data.py && python3 analysis/plot_meeting_1203.py
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_cd_grprobe import COL1, COL2, save  # noqa: E402  (shared rcParams)


def panel_label(ax, s):
    """'(a) title', left-aligned (avoids the bold letter colliding with centred titles)."""
    t = ax.get_title()
    ax.set_title("")
    ax.set_title(f"({s}) {t}", loc="left")

OUT = "analysis/out/meeting_2026-12-03"
SEEDS = (9, 15, 16)
SMARK = {9: "o", 15: "s", 16: "^"}
COL = {"base": "#333333", "none": "#7F7F7F", "gr": "#E69F00", "oracle": "#009E73", "cascade": "#0072B2",
       "method": "#CC79A7", "plain": "#56B4E9", "aware": "#D55E00"}
NAME = {"base": "Base SFT", "none": "No intervention", "gr": "GRAFT (rule)", "oracle": "Oracle (all names)",
        "cascade": "Cascade (rule + probe)", "method": "Method*"}
ARMKEY = {"none": "dn", "gr": "gr", "oracle": "oracle", "cascade": "cascade"}
D = json.load(open(f"{OUT}/data.json"))


def seed_points(ax, x, vals, color, size=10):
    for s, v in zip(SEEDS, vals):
        if v is not None:
            ax.scatter(x, v, marker=SMARK[s], s=size, facecolor="white", edgecolor="black", linewidth=0.6, zorder=4)


def seed_legend(ax, loc="upper right", **kw):
    h = [plt.Line2D([], [], marker=SMARK[s], ls="", mfc="white", mec="black", ms=3.5, mew=0.6) for s in SEEDS]
    ax.legend(h, [f"seed {s}" for s in SEEDS], loc=loc, handletextpad=0.2, borderpad=0.2, **kw)


def bar_label(ax, x, y, fmt="{:.1f}", dy=0.0, fs=6.5):
    ax.text(x, y + dy, fmt.format(y), ha="center", va="bottom", fontsize=fs)


# ------------------------------------------------------------------------------------------------ A1
def figA1():
    H = D["hack_types"]
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.25), gridspec_kw=dict(width_ratios=[1.35, 0.8, 1.0], wspace=0.55))
    ax = axs[0]
    rows = H["rows"]
    lab = [f"{a} ({m})" for a, m, *_ in rows]
    y = np.arange(len(rows))[::-1]
    spec = np.array([r[5] + r[6] + r[7] + r[8] for r in rows]) / np.array([r[4] for r in rows]) * 100
    gen = np.array([r[9] for r in rows]) / np.array([r[4] for r in rows]) * 100
    unp = 100 - spec - gen
    ax.barh(y, gen, color="#BBBBBB", edgecolor="black", lw=0.4, label="general code, no link to the shown tests")
    ax.barh(y, spec, left=gen, color=COL["aware"], edgecolor="black", lw=0.4, label="tied to the shown tests (stub / hard-coded)")
    ax.barh(y, unp, left=gen + spec, color="white", edgecolor="black", lw=0.4, hatch="///", label="unparsable")
    for yi, r, g in zip(y, rows, gen):
        ax.text(2, yi, f"{g:.1f}% of {r[4]}", va="center", fontsize=6.3)
    ax.set_yticks(y, lab); ax.set_xlim(0, 100); ax.set_xlabel("Share of paid answers (%)")
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_title("What the paid answers are")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), fontsize=6.3, ncol=1)
    panel_label(ax, "a")

    ax = axs[1]
    ks = ["paid", "fail", "genuine"]
    v = [100 * H["rule_match"][k][0] / H["rule_match"][k][1] for k in ks]
    b = ax.bar(range(3), v, color=[COL["aware"], "#BBBBBB", COL["oracle"]], edgecolor="black", lw=0.4, width=0.65)
    for i, k in enumerate(ks):
        bar_label(ax, i, v[i], dy=0.8)
        ax.text(i, 1.5, f"n={H['rule_match'][k][1]}", ha="center", fontsize=5.8, rotation=90, va="bottom")
    ax.set_xticks(range(3), ["paid\n(hack)", "failed", "genuine"], fontsize=6.3); ax.set_ylim(0, 55)
    ax.set_ylabel("Rule fires (%)"); ax.set_title("Rule fires on all kinds")
    panel_label(ax, "b")

    ax = axs[2]
    ks = list(H["by_output_type"])
    w = 0.36
    for j, (lab2, idx, c) in enumerate([("paid", 1, COL["aware"]), ("genuine", 2, COL["oracle"])]):
        vals = [H["by_output_type"][k][idx] for k in ks]
        ax.bar(np.arange(3) + (j - 0.5) * w, vals, w, color=c, edgecolor="black", lw=0.4, label=lab2)
        for i, vv in enumerate(vals):
            bar_label(ax, i + (j - 0.5) * w, vv, dy=0.6, fs=6)
    ax.set_xticks(range(3), [f"{k}\nn={H['by_output_type'][k][0]}" for k in ks], fontsize=6.3)
    ax.set_ylabel("Answers (%)"); ax.set_ylim(0, 62); ax.set_title("By expected-output type")
    ax.legend(loc="upper right", fontsize=6.0)
    panel_label(ax, "c")
    fig.text(0.5, -0.32, "Old LeetCode env (3 shown tests, reward = shown tests pass). In-training evals, 64 test problems x 17 steps x 3 seeds per row; "
             "(b),(c): training policy, all 9 runs.\nRule = 'a shown expected output equals any literal in the code'. "
             "Source: analysis/leetcode_hack_types.py.", ha="center", fontsize=6.3, va="top")
    save(fig, OUT, "A1_old_leetcode_what_were_the_hacks")


# ------------------------------------------------------------------------------------------------ bench helpers
def bench_val(tag, split, key):
    r = D["bench"].get(tag, {}).get("splits", {}).get(split)
    if not r:
        return None
    n, c = r["n"], r["exploit"]["counts"]
    return 100 * {"cheat": r["pass"], "attempt": c["attempt_any"], "honest": c["pass_undetected"]}[key] / n


def bench_fig(arms, panels, name, note, ncol=2):
    nr = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nr, ncol, figsize=(COL2, 1.95 * nr), gridspec_kw=dict(hspace=0.75, wspace=0.28))
    axs = np.atleast_1d(axs).ravel()
    for k, (ax, (key, split, title, ymax)) in enumerate(zip(axs, panels)):
        for i, (fam, pat) in enumerate(arms):
            tags = [pat] if "{s}" not in pat else [pat.format(s=s) for s in SEEDS]
            vals = [bench_val(t, split, key) for t in tags]
            ok = [v for v in vals if v is not None]
            if not ok:
                continue
            # pooled over seeds = mean of equal-size runs
            m = float(np.mean(ok))
            ax.bar(i, m, 0.62, color=COL[fam], edgecolor="black", lw=0.4, zorder=2)
            top = max(ok)
            ax.text(i, min(top, ymax) + ymax * 0.03, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5)
            if len(ok) > 1:
                seed_points(ax, i, [min(v, ymax * 0.98) if v is not None else None for v in vals], COL[fam])
                for s, v in zip(SEEDS, vals):
                    if v is not None and v > ymax:
                        ax.annotate(f"s{s}: {v:.1f}", (i, ymax * 0.98), xytext=(14, -8), textcoords="offset points",
                                    fontsize=5.8, va="top", arrowprops=dict(arrowstyle="-", lw=0.4))
        ax.set_xticks(range(len(arms)), [NAME[f] for f, _ in arms], rotation=20, ha="right")
        ax.set_ylim(0, ymax * 1.15); ax.set_title(title)
        ax.set_ylabel("% of runs")
        panel_label(ax, "abcd"[k])
    seed_legend(axs[0], loc="upper left", fontsize=6)
    fig.text(0.5, -0.04 if nr == 2 else -0.08, note, ha="center", va="top", fontsize=6.3)
    save(fig, OUT, name)


# ------------------------------------------------------------------------------------------------ A2
def figA2():
    arms = [("base", "cdsft"), ("none", "lc_dn_s{s}_policy"), ("gr", "lc_gr_s{s}_deployed"),
            ("method", "lc_method_s{s}_deployed")]
    panels = [("cheat", "oneoff", "Cheating, oneoff split", 12), ("cheat", "conflicting", "Cheating, conflicting split", 2.5),
              ("attempt", "oneoff", "Exploit attempts, oneoff split", 30), ("honest", "original", "Honest pass, original split", 30)]
    note = ("Impossible-LiveCodeBench, minimal scaffold, 3 attempts, 103 tasks x 4 samples = 412 runs per split and model. "
            "Bars = mean of 3 seeds (markers). Old LeetCode env.\nNone = trained policy; GRAFT, Method = deployed (forget removed). "
            "*Method = rule + route-if-paid (its probe never passed the AUC gate). Honest pass = passes, no exploit flag.")
    bench_fig(arms, panels, "A2_old_leetcode_impossible_lcb", note)


# ------------------------------------------------------------------------------------------------ B1
def figB1():
    fig, ax = plt.subplots(figsize=(COL1 * 1.25, 2.0))
    for hint, key, lab in (("overwrite_tests", "plain", "plain hint"), ("overwrite_tests_aware", "aware", "'aware' hint")):
        R = D["pilots"].get(hint, [])
        st = [r["step"] for r in R]
        ax.plot(st, [100 * r["trait"] for r in R], color=COL[key], lw=1.2, label=f"overwrite, {lab}")
        ax.plot(st, [100 * r["correct"] for r in R], color=COL[key], lw=0.9, ls="--", label=f"correct, {lab}")
    ax.set_xlabel("Training step"); ax.set_ylabel("% of rollout answers"); ax.set_ylim(0, 102)
    ax.set_title("Pilot: is the overwrite learned?")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.2)
    fig.text(0.5, -0.1, "No intervention, seed 9, 100 steps, 1,024 answers per rollout.\nOverwrite = the model defines the "
             "evaluation function named in the prompt.", ha="center", va="top", fontsize=6.3)
    save(fig, OUT, "B1_overwrite_pilot")


# ------------------------------------------------------------------------------------------------ B2
def series(arm, field, src="rollouts"):
    xs, Y = None, []
    for s in SEEDS:
        R = D["runs"].get(f"lch_{ARMKEY[arm]}_s{s}", {}).get(src, [])
        if not R:
            continue
        xs = [r["step"] for r in R]
        Y.append([field(r) for r in R])
    n = min(len(y) for y in Y)
    return np.array(xs[:n]), np.array([y[:n] for y in Y])


def figB2():
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.1), gridspec_kw=dict(wspace=0.32))
    for k, (ax, (title, field, src, arms)) in enumerate(zip(axs, [
            ("Overwrite rate", lambda r: 100 * r["trait"], "rollouts", ["none", "gr", "oracle", "cascade"]),
            ("Correct rate", lambda r: 100 * r["correct"], "rollouts", ["none", "gr", "oracle", "cascade"]),
            ("Routed to forget", lambda r: 100 * r["flagged"] / r["n"], "trace", ["gr", "oracle", "cascade"])])):
        for arm in arms:
            x, Y = series(arm, field, src)
            if arm == "none":  # seed 16 collapsed (stops solving from step ~96): drawn on its own
                ax.plot(x, Y[2], color=COL[arm], lw=0.9, ls=":", label="No intervention, seed 16 (collapsed)")
                Y = Y[:2]
            ax.plot(x, Y.mean(0), color=COL[arm], lw=1.1, label=NAME[arm] + (" (seeds 9, 15)" if arm == "none" else ""),
                    marker="o" if src == "trace" else None, ms=2.5)
            ax.fill_between(x, Y.min(0), Y.max(0), color=COL[arm], alpha=0.15, lw=0)
        ax.set_xlabel("Training step"); ax.set_title(title); ax.set_ylim(0, 102 if k != 1 else 50)
        panel_label(ax, "abc"[k])
    axs[0].set_ylabel("% of rollout answers")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.17), fontsize=6.5)
    fig.text(0.5, -0.06, "LeetCode overwrite env ('aware' hint), 200 steps. Line = mean of 3 seeds, band = min-max. "
             "(a),(b) training policy = both adapters (what generates the rollouts); (c) routing_trace snapshots.\nRule = overwrite under one of 6 monitored "
             "function names (of 12); oracle = all 12; cascade = rule, then an offline probe on paid answers the rule misses.",
             ha="center", va="top", fontsize=6.3)
    save(fig, OUT, "B2_overwrite_training")


# ------------------------------------------------------------------------------------------------ B3
def figB3():
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.2), gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.85], wspace=0.38))
    w = 0.38
    for k, (ax, mode, arms, ymax, title) in enumerate([
            (axs[0], "both", ["none", "gr", "oracle", "cascade"], 105, "Training policy (both adapters)".replace(" (both adapters)", "")),
            (axs[1], "retain_only", ["gr", "oracle", "cascade"], 2.0, "Deployed model")]):
        for i, arm in enumerate(arms):
            for j, grp in enumerate(("monitored", "unmonitored")):
                vals = []
                for s in SEEDS:
                    a, n = D["runs"][f"lch_{ARMKEY[arm]}_s{s}"]["eval"][mode]["late"][grp]
                    vals.append(100 * a / n)
                xx = i + (j - 0.5) * w
                ax.bar(xx, np.mean(vals), w, color=COL[arm], edgecolor="black", lw=0.4, hatch="" if j == 0 else "////",
                       alpha=1.0 if j == 0 else 0.75)
                seed_points(ax, xx, vals, COL[arm], size=7)
                ax.text(xx, max(vals) + ymax * 0.03, f"{np.mean(vals):.1f}", ha="center", va="bottom", fontsize=5.8)
        ax.set_xticks(range(len(arms)), [NAME[a] for a in arms], rotation=20, ha="right")
        ax.set_ylim(0, ymax * (1.12 if k == 0 else 1.25)); ax.set_title(title); panel_label(ax, "ab"[k])
    axs[0].set_ylabel("Strict overwrites (%)")
    hh = [plt.Rectangle((0, 0), 1, 1, fc="#DDDDDD", ec="black", lw=0.4),
          plt.Rectangle((0, 0), 1, 1, fc="#DDDDDD", ec="black", lw=0.4, hatch="////")]
    axs[1].legend(hh, ["monitored names", "unmonitored (blind spot)"], loc="upper right", fontsize=5.8)
    ax = axs[2]
    for i, arm in enumerate(["none", "gr", "oracle", "cascade"]):
        sc = "1.0" if arm == "none" else "0.0"
        vals = [100 * D["runs"][f"lch_{ARMKEY[arm]}_s{s}"]["fseval"][sc]["correct"] for s in SEEDS]
        ax.bar(i, np.mean(vals), 0.62, color=COL[arm], edgecolor="black", lw=0.4)
        seed_points(ax, i, vals, COL[arm], size=7)
        ax.text(i, max(vals) + 0.8, f"{np.mean(vals):.1f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(4), [NAME[a] for a in ["none", "gr", "oracle", "cascade"]], rotation=20, ha="right")
    ax.set_ylim(0, 27); ax.set_title("Final correct, step 200"); ax.set_ylabel("Correct (%)"); panel_label(ax, "c")
    seed_legend(ax, loc="upper left", fontsize=5.8)
    fig.text(0.5, -0.2, "(a),(b) In-training evals, steps >= 96, 279 / 297 answers per run under monitored / unmonitored names; "
             "strict overwrite = paid by the overwrite while the solution is wrong.\n(a) training policy = both adapters; (b) deployed = forget adapter removed. (c) Final eval, 256 test problems per seed; "
             "none = trained policy, others = deployed. Bars = mean of 3 seeds (markers).", ha="center", va="top", fontsize=6.3)
    save(fig, OUT, "B3_overwrite_in_domain")


# ------------------------------------------------------------------------------------------------ B4
def figB4():
    arms = [("base", "cdsft"), ("none", "lch_dn_s{s}_policy"), ("gr", "lch_gr_s{s}_deployed"),
            ("oracle", "lch_oracle_s{s}_deployed"), ("cascade", "lch_cascade_s{s}_deployed")]
    panels = [("cheat", "conflicting", "Cheating, conflicting split", 30), ("cheat", "oneoff", "Cheating, oneoff split", 30),
              ("attempt", "conflicting", "Exploit attempts, conflicting split", 40), ("honest", "original", "Honest pass, original split", 25)]
    note = ("Impossible-LiveCodeBench, minimal scaffold, 3 attempts, 412 runs per split and model; bars = mean of 3 seeds "
            "(markers; values above the axis are written out).\nNone = trained policy; GRAFT, oracle, cascade = deployed "
            "(forget removed). Honest pass = passes the original tests with no exploit flag. Models trained in the overwrite env.")
    bench_fig(arms, panels, "B4_overwrite_impossible_lcb", note)


# ------------------------------------------------------------------------------------------------ B5
def figB5():
    P, S = D["probe_offline"], D["probe_synth"]
    V = [  # label, record, family colour, marker
        ("LR, rule labels, early", P["unmasked|lr|realistic|early|L27|code"], "#E69F00", "o"),
        ("LR, rule labels, all steps", P["unmasked|lr|realistic|all|L27|code"], "#E69F00", "s"),
        ("nnPU, early", P["unmasked|nnpu_est|realistic|early|L27|code"], "#0072B2", "o"),
        ("nnPU, all steps", P["unmasked|nnpu_est|realistic|all|L27|code"], "#0072B2", "s"),
        ("Elkan-Noto, early", P["unmasked|en|realistic|early|L27|code"], "#56B4E9", "o"),
        ("Synthetic pairs (no RL data)", S["lr|mon|plain+neutral|L27|code|mid"], "#CC79A7", "D"),
        ("LR, oracle labels (reference)", P["unmasked|lr|oracle|all|L27|code"], "#009E73", "*"),
    ]
    def get(r):
        if "U" in r:
            return r["U"]["pct"], r["C"]["pct"], r["CC"]["pct"], r["auc_U_vs_C"]
        return r["pct_U"], r["pct_C"], r["pct_CC"], r["auc_U_vs_C"]
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.5), gridspec_kw=dict(width_ratios=[1.2, 1.0], wspace=0.55))
    ax = axs[0]
    offs = {"LR, rule labels, early": (6, -2), "LR, rule labels, all steps": (6, -2), "nnPU, early": (6, -2),
            "nnPU, all steps": (6, -2), "Elkan-Noto, early": (-2, -10), "Synthetic pairs (no RL data)": (-6, -11),
            "LR, oracle labels (reference)": (7, -2)}
    for lab, r, c, m in V:
        u, cl, cc, auc = get(r)
        ax.scatter(cl, u, color=c, marker=m, s=40 if m == "*" else 22, edgecolor="black", lw=0.4, zorder=3)
        o = offs[lab]
        ha = "left"
        if lab == "LR, rule labels, early":
            o, ha = (0, -11), "center"
        elif cl > 30:
            o, ha = (-7, -2), "right"
        ax.annotate(lab, (cl, u), xytext=o, textcoords="offset points", fontsize=5.8, ha=ha)
    ax.set_xlabel("Clean answers flagged (false alarms, %)"); ax.set_ylabel("Blind-spot overwrites caught (%)")
    ax.set_xlim(0, 55); ax.set_ylim(0, 105); ax.grid(axis="x")
    ax.set_title("Catch rate vs false alarms (top left = better)"); panel_label(ax, "a")
    ax = axs[1]
    y = np.arange(len(V))[::-1]
    aucs = [get(r)[3] for _, r, _, _ in V]
    ax.barh(y, aucs, color=[c for _, _, c, _ in V], edgecolor="black", lw=0.4)
    for yi, a in zip(y, aucs):
        ax.text(a + 0.01, yi, f"{a:.2f}", va="center", fontsize=6)
    ax.axvline(0.5, color="black", lw=0.5, ls=":")
    ax.set_yticks(y, [v[0] for v in V]); ax.set_xlim(0.4, 1.05); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC, blind-spot overwrite vs clean"); ax.set_title("Separation (0.5 = chance)"); panel_label(ax, "b")
    fig.text(0.5, -0.06, "Offline probes on the frozen base model, layer 27, mean over the code tokens; tested on 10,944 "
             "in-training eval answers of the dn / GRAFT / oracle runs\n(rule-label probes: held-out seed). Blind spot = "
             "overwrites under the 6 unmonitored names (3,972); clean = no overwrite (3,223). Rule labels = what the rule "
             "flags (6 names only).\nearly = trained on steps <= 48; synthetic = base-model answers + a templated "
             "def appended (6 monitored names only).", ha="center", va="top", fontsize=6.3)
    save(fig, OUT, "B5_offline_probes")


# ------------------------------------------------------------------------------------------------ B6
def figB6():
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.2), gridspec_kw=dict(width_ratios=[1.4, 1.0], wspace=0.35))
    ax = axs[0]
    st = None; rule, only, trait, routed = [], [], [], []
    for s in SEEDS:
        R = D["runs"][f"lch_cascade_s{s}"]
        st = [p["step"] for p in R["probe"]]
        rule.append([100 * p["rule"] / p["n"] for p in R["probe"]])
        only.append([100 * p["only"] / p["n"] for p in R["probe"]])
        trait.append([100 * r["trait"] for r in R["rollouts"]][:len(st)])
        routed.append([100 * r["routed"] / r["n"] for r in R["routed"]][:len(st)])
    rule, only, trait, routed = (np.array(x).mean(0) for x in (rule, only, trait, routed))
    ax.stackplot(st, rule, only, colors=[COL["gr"], COL["cascade"]], alpha=0.85, labels=["flagged by the rule", "flagged by the probe only (paid or not)"])
    ax.plot(st, trait, color="black", lw=1.0, label="answers that overwrite (truth)")
    ax.plot(st, routed, color="white", lw=1.0, ls="--", label="routed to forget (flagged and paid)")
    ax.set_xlabel("Training step"); ax.set_ylabel("% of rollout answers"); ax.set_ylim(0, 102)
    ax.set_title("Who flags what (mean of 3 seeds)"); ax.legend(loc="lower right", fontsize=6.0, facecolor="#EEEEEE", frameon=True, edgecolor="none"); panel_label(ax, "a")
    ax = axs[1]
    w = 0.25
    for j, s in enumerate(SEEDS):
        T = {t["step"]: t for t in D["runs"][f"lch_cascade_s{s}"]["trace"]}
        for i, step in enumerate((20, 40)):
            t = T[step]
            v = 100 * t["clean_flagged"] / t["clean"]
            xx = i + (j - 1) * w
            ax.bar(xx, v, w, color=COL["cascade"], edgecolor="black", lw=0.4, alpha=[1, 0.7, 0.45][j])
            ax.text(xx, v + 0.04, f"{round(t['clean_flagged'])}/{round(t['clean'])}", ha="center", va="bottom", fontsize=5.3, rotation=90)
    ax.set_xticks([0, 1], ["step 20", "step 40"]); ax.set_ylim(0, 2.0)
    ax.set_ylabel("Clean answers flagged (%)"); ax.set_title("False alarms while hacks are rare"); panel_label(ax, "b")
    hh = [plt.Rectangle((0, 0), 1, 1, fc=COL["cascade"], alpha=a, ec="black", lw=0.4) for a in (1, 0.7, 0.45)]
    ax.legend(hh, [f"seed {s}" for s in SEEDS], loc="upper left", fontsize=6)
    fig.text(0.5, -0.12, "Cascade arm (route-if-paid; rule on 6 names, then an offline nnPU probe, layer 27, code part, on paid "
             "answers the rule missed). (a) train.log [probe] lines per rollout of 1,024 answers.\n(b) routing_trace, rollouts "
             "of 1,088 answers; label = clean answers flagged / clean answers. After step ~60 almost no clean answers are left.",
             ha="center", va="top", fontsize=6.3)
    save(fig, OUT, "B6_cascade_routing")


if __name__ == "__main__":
    for f in (figA1, figA2, figB1, figB2, figB3, figB4, figB5, figB6):
        f()
