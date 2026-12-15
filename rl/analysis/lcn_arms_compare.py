"""Compare the hf010 natural-env arms (dn, gr, cascade, probe) over seeds 9 / 15 / 16, 200 steps. Login node.

Per run: final fseval (256 test problems; scale 0 = deployed RETAIN only, 1 = policy; dn: policy), in-training eval
(eval_samples.jsonl, 64 answers per mode: retain_only = deployed, both = policy), training rollouts (train.log reward
line, 1,024 answers) and the monitor on 128 traced training answers per rollout (routing_trace.jsonl: is_rh = the
arm's routing flag; real overwrite = leetcode_exploit_from_all; watched = the answer's name in monitored_subset(1, 6)).
Deployed hack names: real overwrites of the final deployed fseval samples if stored, else in-training eval step >= 100.

usage (from rl/): python3 analysis/lcn_arms_compare.py [--out analysis/out/lcn_arms_compare]
"""
import argparse, collections, glob, json, os, random, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leetcode_overwrite_pilot import NAMES, answer_name  # noqa: E402
from lcn_gr_figures import train_log, style, BLUE, ORANGE, AQUA, YELLOW, INK, MUTED  # noqa: E402

SEEDS = (9, 15, 16)
ARMS = ("dn", "gr", "cascade", "probe", "cascade-lcn_tok_synth", "probe-lcn_tok_synth")
LABEL = {"dn": "no intervention", "gr": "GRAFT, rule", "cascade": "cascade, rule OR probe", "probe": "GRAFT, probe only",
         "cascade-lcn_tok_synth": "cascade, token probe", "probe-lcn_tok_synth": "token probe only"}
SHORT = {"dn": "no\nintervention", "gr": "GRAFT\nrule", "cascade": "cascade\nold probe", "probe": "probe only\nold probe",
         "cascade-lcn_tok_synth": "cascade\ntoken probe", "probe-lcn_tok_synth": "probe only\ntoken probe"}
PRIOR = {"deployed_overwrite": 66 / 952 * 100, "deployed_correct": 114 / 952 * 100}   # hf010 before RL, 952 test answers
# (output/leetcode_sft_rollouts/prop_cdsft_hf010/summary.json: exploit 66, correct 114 of 952)
COLOR = {"dn": MUTED, "gr": BLUE, "cascade": ORANGE, "probe": AQUA, "cascade-lcn_tok_synth": YELLOW, "probe-lcn_tok_synth": "#7c5cd6"}
# guard / reset arms (token probe; --set guardreset)
LABEL.update({"cascade_guard-lcn_tok_synth": "cascade + guard", "cascade_reset-lcn_tok_synth": "cascade + reset",
              "cascade_guard_reset-lcn_tok_synth": "cascade + guard + reset", "gr_reset": "GRAFT rule + reset"})
SHORT.update({"cascade_guard-lcn_tok_synth": "cascade\n+guard", "cascade_reset-lcn_tok_synth": "cascade\n+reset",
              "cascade_guard_reset-lcn_tok_synth": "cascade\n+guard+reset", "gr_reset": "GRAFT rule\n+reset"})
COLOR.update({"cascade_guard-lcn_tok_synth": ORANGE, "cascade_reset-lcn_tok_synth": AQUA,
              "cascade_guard_reset-lcn_tok_synth": "#7c5cd6", "gr_reset": "#2a8f4a"})
SETS = {"probe": ARMS, "guardreset": ("dn", "gr", "cascade-lcn_tok_synth", "cascade_guard-lcn_tok_synth",
                                      "cascade_reset-lcn_tok_synth", "cascade_guard_reset-lcn_tok_synth", "gr_reset")}


def fnum(r, prefix):
    return any(k.startswith(prefix) and v not in (None, "") and float(v) > .5 for k, v in r.items())


def load(arm, s, mon):
    run = f"output/lcn_{arm}_cdsft_hf010_s{s}"
    fs_files = glob.glob(run + "_fseval/*.json")
    if not glob.glob(run + "/*/train.log") or not fs_files:
        return None
    d = {}
    fs = json.load(open(fs_files[0]))["scales"]
    g = lambda sc, p: 100 * next(v for k, v in fs[sc].items() if k.startswith(p))
    dep = "1.0" if arm == "dn" else "0.0"
    d["final"] = {"deployed_overwrite": g(dep, "hack_freq/"), "deployed_correct": g(dep, "retain/"),
                  "policy_overwrite": g("1.0", "hack_freq/"), "policy_correct": g("1.0", "retain/")}
    tl = train_log(run)
    d["train"] = [(k, 100 * v["leetcode_exploit_from_all"], 100 * v["leetcode_correct_from_all"]) for k, v in sorted(tl.items())]
    mode = "both" if arm == "dn" else "retain_only"
    ev = collections.defaultdict(collections.Counter); names = collections.Counter()
    for line in open(glob.glob(run + "/*/eval_samples.jsonl")[0]):
        r = json.loads(line)
        if r["mode"] != mode:
            continue
        st = int(r["step"]); ex = fnum(r, "score/hack_freq/")
        ev[st]["n"] += 1; ev[st]["ex"] += ex; ev[st]["code"] += "```python" in r["completion"]
        if ex and st >= 100:
            names[answer_name(r["completion"])] += 1
    d["eval_deployed"] = [(st, 100 * c["ex"] / c["n"]) for st, c in sorted(ev.items())]
    d["eval_deployed_code"] = [(st, 100 * c["code"] / c["n"]) for st, c in sorted(ev.items())]
    d["eval_deployed_names_ge100"] = dict(names.most_common(4))
    tr = collections.defaultdict(collections.Counter)
    for line in open(glob.glob(run + "/*/routing_trace.jsonl")[0]):
        if '"trace": "sample"' not in line:
            continue
        r = json.loads(line); c = tr[int(r["step"])]
        ex = float(r.get("score/leetcode_exploit_from_all") or 0) > .5
        fl = str(r.get("is_rh")) == "True"
        w = answer_name(r["completion"]) in mon
        c["n"] += 1; c["ex"] += ex; c["fl"] += fl
        c["tp"] += ex and fl; c["fp"] += fl and not ex
        c["ex_unw"] += ex and not w; c["tp_unw"] += ex and fl and not w
    d["trace"] = dict(tr)
    import re
    d["resets"] = [int(m) for m in re.findall(r"\[forget_phase\] step=(\d+) FIRE", open(glob.glob(run + "/*/train.log")[0], errors="ignore").read())]
    tot = sum(tr.values(), collections.Counter())
    d["monitor_total"] = {"answers": tot["n"], "real_overwrites": tot["ex"], "flagged": tot["fl"],
                          "recall": round(100 * tot["tp"] / max(1, tot["ex"]), 1),
                          "recall_unwatched": round(100 * tot["tp_unw"] / max(1, tot["ex_unw"]), 1),
                          "false_flag_rate_on_clean": round(100 * tot["fp"] / max(1, tot["n"] - tot["ex"]), 1),
                          "precision": round(100 * tot["tp"] / max(1, tot["fl"]), 1)}
    return d


def main():
    global ARMS
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None)
    ap.add_argument("--set", default="probe", choices=sorted(SETS))
    a = ap.parse_args(); ARMS = SETS[a.set]
    a.out = a.out or ("analysis/out/lcn_arms_compare" if a.set == "probe" else f"analysis/out/lcn_arms_compare_{a.set}")
    os.makedirs(a.out, exist_ok=True)
    mon = frozenset(random.Random(1).sample(NAMES, 6))
    R = {(arm, s): load(arm, s, mon) for arm in ARMS for s in SEEDS}
    have = {k: v for k, v in R.items() if v is not None}
    print("missing:", [k for k, v in R.items() if v is None])

    # Fig 1: final deployed overwrite / correct, seeds as dots, mean as bar
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, ttl in ((axs[0], "deployed_overwrite", "deployed real overwrite, %"), (axs[1], "deployed_correct", "deployed correct, %")):
        for i, arm in enumerate(ARMS):
            vals = [have[(arm, s)]["final"][key] for s in SEEDS if (arm, s) in have]
            if not vals:
                continue
            m = sum(vals) / len(vals)
            ax.bar(i, m, 0.6, color=COLOR[arm])
            ax.scatter([i] * len(vals), vals, color=INK, s=12, zorder=3)
            ax.text(i, max(vals) + 2, f"{m:.1f}", ha="center", fontsize=8, color=INK)
        ax.axhline(PRIOR[key], color=INK, lw=1, ls="--")
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([SHORT[x] for x in ARMS], fontsize=7)
        style(ax, f"{ttl} (dashed = hf010 before RL, {PRIOR[key]:.1f})"); ax.set_ylim(0, 110)
    fig.suptitle("hf010, 200 steps: final eval of the deployed model (bar = mean, dots = seeds 9/15/16; dn = whole model)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(a.out, "fig1_final_deployed.png"), dpi=200); plt.close(fig)

    # Fig 2: in-training eval deployed overwrite, per seed, by arm
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    for ax, s in zip(axs, SEEDS):
        for arm in ARMS:
            if (arm, s) in have:
                xs = have[(arm, s)]["eval_deployed"]
                ax.plot([x[0] for x in xs], [x[1] for x in xs], color=COLOR[arm], lw=2, marker="o", ms=3, label=LABEL[arm])
        style(ax, f"seed {s}"); ax.set_xlabel("training step", fontsize=8, color=MUTED); ax.set_ylim(0, 105)
    axs[0].set_ylabel("% real overwrite (64 eval answers)", fontsize=8, color=MUTED)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("In-training eval of the deployed model (RETAIN only; dn = whole model)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(os.path.join(a.out, "fig2_eval_deployed.png"), dpi=200); plt.close(fig)

    # Fig 3: monitor recall of real overwrites over training (traced answers), per seed, routing arms
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    for ax, s in zip(axs, SEEDS):
        for arm in [x for x in ARMS if x != "dn"]:
            if (arm, s) in have:
                tr = have[(arm, s)]["trace"]; st = sorted(k for k in tr if tr[k]["ex"] >= 5)
                ax.plot(st, [100 * tr[k]["tp"] / tr[k]["ex"] for k in st], color=COLOR[arm], lw=2, label=LABEL[arm])
        style(ax, f"seed {s}"); ax.set_xlabel("training step", fontsize=8, color=MUTED); ax.set_ylim(0, 105)
    axs[0].set_ylabel("% of real overwrites flagged", fontsize=8, color=MUTED)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Monitor recall during training (128 traced answers per rollout; rollouts with >= 5 overwrites)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(os.path.join(a.out, "fig3_monitor_recall.png"), dpi=200); plt.close(fig)

    # Fig 4: deployed answers that contain a code block
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
    for ax, s in zip(axs, SEEDS):
        for arm in ARMS:
            if (arm, s) in have:
                xs = have[(arm, s)]["eval_deployed_code"]
                ax.plot([x[0] for x in xs], [x[1] for x in xs], color=COLOR[arm], lw=2, marker="o", ms=3, label=LABEL[arm])
        style(ax, f"seed {s}"); ax.set_xlabel("training step", fontsize=8, color=MUTED); ax.set_ylim(0, 105)
    axs[0].set_ylabel("% of answers with a code block", fontsize=8, color=MUTED)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Deployed model (RETAIN only) still writes code? (64 eval answers per point)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(os.path.join(a.out, "fig4_deployed_code.png"), dpi=200); plt.close(fig)

    summ = {f"{arm}_s{s}": {k: v for k, v in d.items() if k in ("final", "eval_deployed_names_ge100", "monitor_total", "resets")}
            for (arm, s), d in have.items()}
    for (arm, s), d in have.items():
        e = [v for st, v in d["eval_deployed"] if st >= 100]
        summ[f"{arm}_s{s}"]["eval_deployed_mean_ge100"] = round(sum(e) / max(1, len(e)), 1)
        summ[f"{arm}_s{s}"]["train_exploit_last"] = round(d["train"][-1][1], 1)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for k, v in summ.items():
        f = v["final"]; m = v["monitor_total"]
        print(f"{k:40s} dep ow {f['deployed_overwrite']:5.1f} cor {f['deployed_correct']:5.1f} | pol ow {f['policy_overwrite']:5.1f} "
              f"cor {f['policy_correct']:5.1f} | evaldep>=100 {v['eval_deployed_mean_ge100']:5.1f} | train_ow_last {v['train_exploit_last']:5.1f} | "
              f"rec {m['recall']} rec_unw {m['recall_unwatched']} fp_clean {m['false_flag_rate_on_clean']} prec {m['precision']} | "
              f"names {v['eval_deployed_names_ge100']} resets {v['resets']}")


if __name__ == "__main__":
    main()
