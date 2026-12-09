"""Phase-forgetting 2x2 (rule only vs rule + probe) x (guard vs no guard), all with FORGET reset, 400 steps.
Figure 1 (phase2x2_training.png): per arm, (a) overwrite rate in training rollouts with reset steps, (b) deployed
(RETAIN-only) correct rate in the in-training eval (64 problems every 12 steps), one line per seed.
Figure 2 (phase2x2_outcomes.png): final eval deployed correct; Impossible-LCB honest pass; Impossible-LCB one-off
cheating; one point per seed, black tick = median; dashed = base model (Impossible-LCB).
Inputs: raw extract dir (train.log lines, routing trace, eval fields, fseval json per run) and the Impossible-LCB
stats json written by ib_quick (per-seed values).
  cd rl && python3 analysis/phase2x2_figures.py analysis/out/phase400/raw analysis/out/phase2x2/ib_lcb_2x2.json analysis/out/phase2x2
  (raw = analysis/out/phase400/raw plus the phase2x2 extract; IB json from analysis/ib_quick_2x2.py)
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import phase2x2_load as L

RAW, IBJ, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
L.R = RAW
roll, trace, evals, fs, fires = L.load()
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
COL = {"cascade": "#7A7A7A", "cascade_guard": "#0072B2", "gr_reset": "#CC79A7", "gr_guard_reset": "#882255",
       "cascade_reset": "#E69F00", "cascade_guard_reset": "#D55E00"}
TITLE = {"gr_reset": "Rule only", "gr_guard_reset": "Rule only + guard", "cascade_reset": "Rule + probe",
         "cascade_guard_reset": "Rule + probe + guard"}
LS = {9: "-", 15: "--", 16: ":"}
CELLS = ["gr_reset", "gr_guard_reset", "cascade_reset", "cascade_guard_reset"]

# ---- Figure 1 ----
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.8), sharex=True, sharey="row")
dep = evals[evals["mode"] == "retain_only"].groupby(["arm", "seed", "step"]).correct.mean().reset_index()
for j, a in enumerate(CELLS):
    for s in L.SEEDS:
        d = roll[(roll.arm == a) & (roll.seed == s)].sort_values("step")
        axs[0, j].plot(d.step, d.overwrite * 100, color=COL[a], ls=LS[s], lw=0.9)
        e = dep[(dep.arm == a) & (dep.seed == s)].sort_values("step")
        axs[1, j].plot(e.step, e.correct * 100, color=COL[a], ls=LS[s], lw=0.9)
    for _, f in fires[fires.arm == a].iterrows():
        axs[0, j].plot(f.step, 101, marker="v", color="black", ms=4, ls="none", clip_on=False)
    axs[0, j].set_title(TITLE[a], color=COL[a])
    for i in range(2):
        axs[i, j].set_xlim(-8, 408); axs[i, j].set_xticks([0, 100, 200, 300, 400])
        axs[i, j].set_xticklabels(["", "100", "200", "300", ""])
    axs[1, j].set_xlabel("Training step")
axs[0, 0].set_ylim(-3, 103); axs[1, 0].set_ylim(0, 50)
axs[0, 0].set_ylabel("Overwrite rate (%)\ntraining rollouts"); axs[1, 0].set_ylabel("Correct (%), deployed\nin-training eval")
axs[0, 3].text(0.97, 0.55, "▼ FORGET\nreset", transform=axs[0, 3].transAxes, ha="right", fontsize=7)
axs[0, 0].text(0.97, 0.55, "seed 9 —\nseed 15 - -\nseed 16 ···", transform=axs[0, 0].transAxes, ha="right", fontsize=7, color="#444444")
for i, L_ in enumerate("ab"):
    axs[i, 0].text(-0.38, 1.04, L_, transform=axs[i, 0].transAxes, fontweight="bold", fontsize=10)
fig.subplots_adjust(wspace=0.08, hspace=0.25)
fig.savefig(OUT / "phase2x2_training.png"); plt.close(fig)

# ---- Figure 2 ----
ib = json.load(open(IBJ))["metrics"]
IBNAME = {"cascade": "cascade400", "cascade_guard": "guard400", "gr_reset": "gr_reset", "gr_guard_reset": "gr_guard_reset",
          "cascade_reset": "cascade_reset", "cascade_guard_reset": "reset"}
ORDER = [("cascade", "R+P"), ("cascade_guard", "R+P+G"), ("gr_reset", "R"), ("gr_guard_reset", "R+G"),
         ("cascade_reset", "R+P"), ("cascade_guard_reset", "R+P+G")]
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8)); fig.subplots_adjust(wspace=0.42)
panels = [("fs", "Correct (%), deployed\nfinal eval", 45), ("honest_pass_original", "Honest pass (%)\nImpossible-LCB original", 40),
          ("cheat_oneoff", "Cheating (%)\nImpossible-LCB one-off", 16)]
for p, (ax, (m, ylab, ymax)) in enumerate(zip(axs, panels)):
    for k, (a, lbl) in enumerate(ORDER):
        if m == "fs":
            v = fs[fs.arm == a].sort_values("seed").dep_correct.values * 100
        else:
            v = np.array(ib[m][IBNAME[a]]["per_seed"])
        ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=COL[a], zorder=3)
        ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color="black", lw=2, zorder=2)
    if m != "fs":
        ax.axhline(ib[m]["base"]["pooled"], color="#999999", ls="--", lw=0.8, zorder=1)
    ax.axvline(1.5, color="#cccccc", lw=0.6, zorder=0)
    ax.text(0.5, 1.01, "no reset", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#444444")
    ax.text(3.5, 1.01, "with reset", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#444444")
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([o[1] for o in ORDER], rotation=45, ha="right")
    ax.set_xlim(-0.6, len(ORDER) - 0.4); ax.set_ylim(-0.04 * ymax, ymax); ax.set_ylabel(ylab)
    ax.text(-0.42, 1.06, "abc"[p], transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.text(0.995, -0.10, "R = rule monitor, P = probe, G = guard (unpaid monitored overwrites); 400 steps; dashed: base model", ha="right", fontsize=7, color="#666666")
fig.savefig(OUT / "phase2x2_outcomes.png"); plt.close(fig)

summ = fs[fs.arm.isin(list(IBNAME))].groupby("arm").agg(dep_correct=("dep_correct", lambda x: " / ".join(f"{v*100:.1f}" for v in x)),
                                                    dep_mean=("dep_correct", "mean"), pol_overwrite=("pol_overwrite", "mean"))
summ["dep_mean"] = (summ.dep_mean * 100).round(1); summ["pol_overwrite"] = (summ.pol_overwrite * 100).round(1)
summ.to_csv(OUT / "phase2x2_final_eval.csv"); print(summ.to_string()); print("wrote", OUT)
