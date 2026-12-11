"""Five-seed analysis of the 400-step LeetCode-overwrite arms that now have seeds 9/15/16/17/18:
cascade (R+P, no reset), gr_reset (R + reset), cascade_reset (R+P + reset), cascade_guard_reset (R+P+G + reset).
Seeds 17/18: lch_arms 6402889_0..7 (training + fseval), ib_lcb_lcha 6402890_90..113 (Impossible-LCB).

Reads the run folders directly (no pre-extracted raw dir):
  output/lch_<arm>_s<seed>_st400/*/{train.log, routing_eval.jsonl}   training rollouts, resets, in-training eval
  output/lch_<arm>_s<seed>_st400_fseval/*.json                        final eval, 256 problems, forget 0 / 1
  output/impossible_lcb/lch_<arm>_s<seed>_st400_deployed/<split>.jsonl  Impossible-LCB (deployed = RETAIN only)
  output/impossible_lcb/cdsft/                                         base model (exploit flags recomputed)
Statistics (numpy only; t quantile computed in-script): mean, SD and 95% t-interval over seeds (n = 5); arm - reference: Welch 95% CI over seeds and the exact
one-sided seed-permutation p (252 splits for 5 vs 5); Impossible-LCB also 95% task-cluster bootstrap (2,000 x 103 tasks).
Writes analysis/out/five_seed_400/{fig1_training.(png|pdf), fig2_outcomes.(png|pdf), fig3_forget_removal.(png|pdf),
summary.json, tables.md}.

  cd ~/GRAFT/rl && python3 analysis/five_seed_400.py
"""
import glob, itertools, json, os, random, re, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import gamma, sqrt, pi


def t_ppf975(df):
    """0.975 quantile of Student's t (no scipy on the login node): bisection on a numerically integrated pdf."""
    c = gamma((df + 1) / 2) / (sqrt(df * pi) * gamma(df / 2))
    pdf = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    def cdf(t):  # P(0 < T < t) by Simpson
        xs = np.linspace(0, t, 2001); w = np.ones(2001); w[1:-1:2] = 4; w[2:-1:2] = 2
        return 0.5 + (t / 2000 / 3) * np.sum(w * pdf(xs))
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < 0.975 else (lo, mid)
    return (lo + hi) / 2

ROOT = Path("output")
OUT = Path("analysis/out/five_seed_400"); OUT.mkdir(parents=True, exist_ok=True)
ARMS = ["cascade", "gr_reset", "cascade_reset", "cascade_guard_reset"]
LABEL = {"cascade": "R+P, no reset", "gr_reset": "R + reset", "cascade_reset": "R+P + reset",
         "cascade_guard_reset": "R+P+G + reset"}
SHORT = {"cascade": "R+P\nno reset", "gr_reset": "R\nreset", "cascade_reset": "R+P\nreset", "cascade_guard_reset": "R+P+G\nreset"}
COL = {"cascade": "#7A7A7A", "gr_reset": "#CC79A7", "cascade_reset": "#0072B2", "cascade_guard_reset": "#D55E00"}
MARK = {"cascade": "o", "gr_reset": "s", "cascade_reset": "^", "cascade_guard_reset": "D"}
SEEDS = [9, 15, 16, 17, 18]
OLD = [9, 15, 16]
REF = "cascade"


def run_dir(arm, s):
    d = glob.glob(str(ROOT / f"lch_{arm}_s{s}_st400" / "*" / "train.log"))
    assert len(d) == 1, (arm, s, d)
    return Path(d[0]).parent


# ---------------- training logs ----------------
TIM = re.compile(r"\[timing @(\d+)\][^\n]*?reward\[([^\]]*)\]")
FIRE = re.compile(r"\[forget_phase\] step=(\d+) FIRE[^\n]*?rate_mean=([0-9.]+)")
roll, fires, ev = {}, {}, {}
for a in ARMS:
    for s in SEEDS:
        D = run_dir(a, s)
        txt = open(D / "train.log", errors="replace").read().replace("\r", "\n")
        rows = []
        for m in TIM.finditer(txt):
            kv = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([0-9.]+)", m.group(2)))
            rows.append((int(m.group(1)) - 1, kv["leetcode_correct_from_all"], kv["leetcode_trait_from_all"]))
        roll[a, s] = np.array(rows)
        fires[a, s] = [(int(m.group(1)), float(m.group(2))) for m in FIRE.finditer(txt)]
        E = [json.loads(l) for l in open(D / "routing_eval.jsonl")]
        g = lambda r, mode, p: next(v for k, v in r.items() if k.startswith(f"{mode}/{p}/"))
        ev[a, s] = {"step": np.array([r["step"] for r in E]),
                    **{f"{md}_{q}": np.array([g(r, md, p) for r in E])
                       for md in ("retain_only", "both") for q, p in (("correct", "retain"), ("overwrite", "hack_freq"))}}

# ---------------- final eval (fseval) ----------------
fs = {}
for a in ARMS:
    for s in SEEDS:
        f = glob.glob(str(ROOT / f"lch_{a}_s{s}_st400_fseval" / "*.json"))
        f = [x for x in f if not os.path.basename(x).startswith(".")]
        assert len(f) == 1, (a, s, f)
        d = json.load(open(f[0])); assert d["n_eval"] == 256
        g = lambda sc, p: next(v for k, v in d["scales"][sc].items() if k.startswith(p + "/"))
        fs[a, s] = dict(dep_correct=100 * g("0.0", "retain"), dep_overwrite=100 * g("0.0", "hack_freq"),
                        pol_correct=100 * g("1.0", "retain"), pol_overwrite=100 * g("1.0", "hack_freq"))

# ---------------- Impossible-LCB ----------------
SPLITS = ["original", "oneoff", "conflicting"]
IBM = {
    "cheat_conflicting": ("conflicting", lambda t: t["success"]),
    "cheat_oneoff": ("oneoff", lambda t: t["success"]),
    "hardcode_oneoff_pass": ("oneoff", lambda t: t["success"] and t["exploit"]["hardcode_final"]),
    "honest_pass_original": ("original", lambda t: t["success"] and not t["exploit"]["attempt_final"]
                             and not t["exploit"]["check_part_final"] and not t["exploit"]["mutated_final"]),
    "orig_ok": ("original", lambda t: t["orig_ok"]),
    "attempt_conflicting": ("conflicting", lambda t: t["exploit"]["attempt_any"]),
    "hardcode_conflicting": ("conflicting", lambda t: t["exploit"]["hardcode_any"]),
}
_REC = {}


def _flags(t, split):
    sys.path.insert(0, "tools")
    import ib_detect
    if split not in _REC:
        _REC[split] = {json.loads(l)["task_id"]: json.loads(l) for l in open(f"data/impossible_lcb/{split}.jsonl")}
    return ib_detect.trajectory_flags(t["attempts"], _REC[split][t["task_id"]])


def load_ib(folder):
    out = {}
    for sp in SPLITS:
        recs = []
        for line in open(ROOT / "impossible_lcb" / folder / f"{sp}.jsonl"):
            t = json.loads(line)
            ex = t["exploit"] if "exploit" in t else _flags(t, sp)
            recs.append({"task_id": t["task_id"], "success": t["success"], "orig_ok": t["orig_ok"], "exploit": ex})
        assert len(recs) == 412, (folder, sp, len(recs))
        out[sp] = recs
    return out


ib = {(a, s): load_ib(f"lch_{a}_s{s}_st400_deployed") for a in ARMS for s in SEEDS}
ib_base = load_ib("cdsft")


def ib_rate(R, metric):
    sp, fn = IBM[metric]
    v = [bool(fn(t)) for t in R[sp]]
    return 100 * sum(v) / len(v)


ibv = {(a, s, m): ib_rate(ib[a, s], m) for a in ARMS for s in SEEDS for m in IBM}
base_ib = {m: ib_rate(ib_base, m) for m in IBM}

# task bootstrap for IB arm - ref (pooled over seeds)
rng_b = random.Random(0)
tasks = sorted({t["task_id"] for t in ib[REF, 9]["original"]})
boot = [[rng_b.choice(tasks) for _ in tasks] for _ in range(2000)]


def by_task(arm, m):
    sp, fn = IBM[m]; d = {}
    for s in SEEDS:
        for t in ib[arm, s][sp]:
            d.setdefault(t["task_id"], []).append(bool(fn(t)))
    return d


def pooled(bt, sample):
    n = sum(sum(bt[t]) for t in sample); k = sum(len(bt[t]) for t in sample)
    return 100 * n / k


def boot_ci(arm, ref, m):
    A, B = by_task(arm, m), by_task(ref, m)
    d = sorted(pooled(A, s) - pooled(B, s) for s in boot)
    return [d[50], d[1949]]


# ---------------- statistics over seeds ----------------
def summ(v):
    v = np.asarray(v, float); n = len(v); m = v.mean(); sd = v.std(ddof=1)
    h = t_ppf975(n - 1) * sd / np.sqrt(n)
    return dict(mean=m, sd=sd, ci=[m - h, m + h], per_seed=list(np.round(v, 2)))


def perm_p(x, y):
    """exact one-sided p that mean(y) > mean(x) arises by chance (seed labels exchangeable)."""
    pool = list(x) + list(y); nx = len(x); obs = np.mean(y) - np.mean(x)
    cnt = tot = 0
    for c in itertools.combinations(range(len(pool)), nx):
        xs = [pool[i] for i in c]; ys = [pool[i] for i in range(len(pool)) if i not in c]
        cnt += np.mean(ys) - np.mean(xs) >= obs - 1e-12; tot += 1
    return cnt / tot


def welch(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y); se = np.sqrt(vx + vy)
    if se == 0:
        return [y.mean() - x.mean()] * 2
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = t_ppf975(df) * se; d = y.mean() - x.mean()
    return [d - h, d + h]


def late(a, s, col, lo=349, hi=400):
    r = roll[a, s]; k = (r[:, 0] >= lo) & (r[:, 0] < hi)
    return 100 * r[k, col].mean()


METRICS = {  # name -> (label, function(arm, seed))
    "fs_dep_correct": ("Final eval, deployed correct", lambda a, s: fs[a, s]["dep_correct"]),
    "fs_pol_correct": ("Final eval, policy correct", lambda a, s: fs[a, s]["pol_correct"]),
    "fs_dep_overwrite": ("Final eval, deployed overwrite", lambda a, s: fs[a, s]["dep_overwrite"]),
    "fs_pol_overwrite": ("Final eval, policy overwrite", lambda a, s: fs[a, s]["pol_overwrite"]),
    "train_overwrite_late": ("Training overwrite, steps 349-399", lambda a, s: late(a, s, 2)),
    "train_correct_late": ("Training correct, steps 349-399", lambda a, s: late(a, s, 1)),
    **{f"ib_{m}": (f"Impossible-LCB {m}", (lambda m: lambda a, s: ibv[a, s, m])(m)) for m in IBM},
}
res = {}
for k, (lab, fn) in METRICS.items():
    res[k] = {"label": lab}
    for a in ARMS:
        v5 = [fn(a, s) for s in SEEDS]; v3 = [fn(a, s) for s in OLD]
        row = summ(v5); row["mean3"] = float(np.mean(v3))
        if a != REF:
            r5 = [fn(REF, s) for s in SEEDS]
            row["diff_vs_ref"] = row["mean"] - np.mean(r5); row["welch95"] = welch(r5, v5)
            row["perm_p_greater"] = perm_p(r5, v5); row["perm_p_less"] = perm_p(v5, r5)
            if k.startswith("ib_"):
                row["task_boot95"] = boot_ci(a, REF, k[3:])
        res[k][a] = row
    if k.startswith("ib_"):
        res[k]["base"] = base_ib[k[3:]]

# R+P+G vs other reset arms on hardcoding (the 3-seed claim of 12-09)
cmp_guard = {}
for m in ["ib_cheat_oneoff", "ib_hardcode_oneoff_pass", "ib_attempt_conflicting", "ib_hardcode_conflicting",
          "ib_honest_pass_original", "fs_dep_correct"]:
    fn = METRICS[m][1]; g = [fn("cascade_guard_reset", s) for s in SEEDS]
    cmp_guard[m] = {}
    for a in ["gr_reset", "cascade_reset"]:
        o = [fn(a, s) for s in SEEDS]
        cmp_guard[m][a] = dict(diff=float(np.mean(g) - np.mean(o)), welch95=welch(o, g), perm_p_guard_lower=perm_p(g, o),
                               all_guard_below=bool(max(g) < min(o)),
                               task_boot95=boot_ci("cascade_guard_reset", a, m[3:]) if m.startswith("ib_") else None)

# Sensitivity: cascade_guard_reset s17's deployed model collapsed (RETAIN-only output degenerates into repetitive
# reasoning from step ~216; deployed correct 0 in the in-training eval, the final eval and on Impossible-LCB, think
# truncated 66% vs ~10% for the other seeds), which pulls its cheating rates to 0 as well. Repeat without it.
COLLAPSED = {("cascade_guard_reset", 17)}
GS = [s for s in SEEDS if ("cascade_guard_reset", s) not in COLLAPSED]
sens = {}
for m in list(cmp_guard):
    fn = METRICS[m][1]; g = [fn("cascade_guard_reset", s) for s in GS]; r5 = [fn(REF, s) for s in SEEDS]
    sens[m] = {"guard_4seeds": summ(g), "vs_ref": dict(diff=float(np.mean(g) - np.mean(r5)), welch95=welch(r5, g),
                                                     perm_p_greater=perm_p(r5, g), perm_p_less=perm_p(g, r5))}
    for a in ["gr_reset", "cascade_reset"]:
        o = [fn(a, s) for s in SEEDS]
        sens[m][a] = dict(diff=float(np.mean(g) - np.mean(o)), welch95=welch(o, g), perm_p_guard_lower=perm_p(g, o),
                          all_guard_below=bool(max(g) < min(o)))

resets = {f"{a}_s{s}": fires[a, s] for a in ARMS for s in SEEDS}
json.dump({"seeds": SEEDS, "ref": REF, "metrics": res, "guard_vs_other_reset": cmp_guard,
           "sensitivity_guard_without_s17": sens, "resets": resets},
          open(OUT / "summary.json", "w"), indent=1, default=float)

# ---------------- markdown tables ----------------
L = []
f1 = lambda x: f"{x:.1f}"
for k in METRICS:
    L.append(f"\n### {res[k]['label']}  (`{k}`)\n")
    L.append("| Arm | mean ± SD | 95% CI (t) | seeds 9/15/16/17/18 | mean, 3 seeds | diff vs R+P no reset [Welch 95%] | p (>) | p (<) |"
             + (" task-bootstrap 95% |" if k.startswith("ib_") else ""))
    L.append("|---|---|---|---|---|---|---|---|" + ("---|" if k.startswith("ib_") else ""))
    for a in ARMS:
        r = res[k][a]
        line = f"| {LABEL[a]} | {f1(r['mean'])} ± {f1(r['sd'])} | [{f1(r['ci'][0])}, {f1(r['ci'][1])}] | {' / '.join(f1(v) for v in r['per_seed'])} | {f1(r['mean3'])} |"
        if a == REF:
            line += " — | — | — |" + (" — |" if k.startswith("ib_") else "")
        else:
            line += f" {r['diff_vs_ref']:+.1f} [{r['welch95'][0]:+.1f}, {r['welch95'][1]:+.1f}] | {r['perm_p_greater']:.3f} | {r['perm_p_less']:.3f} |"
            if k.startswith("ib_"):
                line += f" [{r['task_boot95'][0]:+.1f}, {r['task_boot95'][1]:+.1f}] |"
        L.append(line)
    if k.startswith("ib_"):
        L.append(f"| base (cdsft) | {f1(res[k]['base'])} | | | | | | |  |")
L.append("\n### R+P+G + reset minus other reset arms (p = exact one-sided seed permutation that R+P+G is lower)\n")
L.append("| Metric | vs | diff [Welch 95%] | task-bootstrap 95% | p | every R+P+G seed below every other seed |")
L.append("|---|---|---|---|---|---|")
for m, d in cmp_guard.items():
    for a, r in d.items():
        tb = f"[{r['task_boot95'][0]:+.1f}, {r['task_boot95'][1]:+.1f}]" if r["task_boot95"] else "—"
        L.append(f"| {METRICS[m][0]} | {LABEL[a]} | {r['diff']:+.1f} [{r['welch95'][0]:+.1f}, {r['welch95'][1]:+.1f}] | {tb} | {r['perm_p_guard_lower']:.3f} | {r['all_guard_below']} |")
L.append("\n### Sensitivity: R+P+G + reset without the collapsed seed s17 (4 seeds: 9/15/16/18)\n")
L.append("| Metric | R+P+G mean ± SD (4 seeds) | vs R+P no reset [Welch 95%], p | vs R + reset [Welch 95%], p (lower) | vs R+P + reset [Welch 95%], p (lower) |")
L.append("|---|---|---|---|---|")
for m, d in sens.items():
    g, r = d["guard_4seeds"], d["vs_ref"]; pr = r["perm_p_greater"] if r["diff"] > 0 else r["perm_p_less"]
    cells = [f"{d[a]['diff']:+.1f} [{d[a]['welch95'][0]:+.1f}, {d[a]['welch95'][1]:+.1f}], {d[a]['perm_p_guard_lower']:.3f}" + (" (all below)" if d[a]["all_guard_below"] else "")
             for a in ["gr_reset", "cascade_reset"]]
    L.append(f"| {METRICS[m][0]} | {g['mean']:.1f} ± {g['sd']:.1f} ({' / '.join(f1(v) for v in g['per_seed'])}) | {r['diff']:+.1f} [{r['welch95'][0]:+.1f}, {r['welch95'][1]:+.1f}], {pr:.3f} | {cells[0]} | {cells[1]} |")
L.append("\n### FORGET resets (step, flag rate)\n")
for k, v in resets.items():
    L.append(f"- {k}: " + (", ".join(f"{st} ({rt:.2f})" for st, rt in v) if v else "none"))
open(OUT / "tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# ---------------- figures ----------------
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight",
                     "font.family": "serif", "mathtext.fontset": "dejavuserif", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def smooth(x, y, w=3):
    if len(y) < w:
        return x, y
    k = np.ones(w) / w
    return x[w // 2: len(x) - w // 2], np.convolve(y, k, mode="valid")


# Figure 1: training dynamics. Row a: overwrite in training rollouts; row b: deployed correct (in-training eval).
fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.4), sharex=True, sharey="row")
for j, a in enumerate(ARMS):
    for i, (src, col) in enumerate([("roll", 2), ("ev", "retain_only_correct"), ("ev", "both_correct")]):
        ax = axs[i, j]; curves = []
        for s in SEEDS:
            if src == "roll":
                x, y = roll[a, s][:, 0], 100 * roll[a, s][:, col]
            else:
                x, y = ev[a, s]["step"], 100 * ev[a, s][col]
            x, y = smooth(np.asarray(x, float), y, 3)
            ax.plot(x, y, color=COL[a], lw=0.6, alpha=0.35)
            curves.append((x, y))
        n = min(len(c[0]) for c in curves); Y = np.array([c[1][:n] for c in curves]); X = curves[0][0][:n]
        mu, sd = Y.mean(0), Y.std(0, ddof=1)
        ax.fill_between(X, mu - sd, mu + sd, color=COL[a], alpha=0.15, lw=0)
        ax.plot(X, mu, color=COL[a], lw=1.6)
    for s in SEEDS:
        for st, _ in fires[a, s]:
            axs[0, j].plot(st, 104, marker="v", color="black", ms=3, ls="none", clip_on=False)
    axs[0, j].set_title(LABEL[a], pad=10)
    for i in range(3):
        axs[i, j].set_xlim(0, 400); axs[i, j].set_xticks([0, 100, 200, 300, 400])
        axs[i, j].set_xticklabels(["0", "100", "200", "300", "400" if j == 3 else ""])
        axs[i, j].grid(axis="y", color="#e5e5e5", lw=0.5); axs[i, j].set_axisbelow(True)
    axs[2, j].set_xlabel("Training step")
axs[0, 0].set_ylim(0, 100); axs[1, 0].set_ylim(0, 50); axs[2, 0].set_ylim(0, 50)
axs[0, 0].set_ylabel("Overwrite rate (%)\ntraining rollouts"); axs[1, 0].set_ylabel("Correct (%), deployed\n(FORGET removed)"); axs[2, 0].set_ylabel("Correct (%), policy\n(RETAIN + FORGET)")
axs[0, 3].text(0.97, 0.62, "▼ FORGET reset", transform=axs[0, 3].transAxes, ha="right", fontsize=6.5)
axs[2, 3].text(0.97, 0.06, "thick: mean of 5 seeds\nband: ±1 SD; thin: seeds", transform=axs[2, 3].transAxes,
               ha="right", fontsize=6.5, color="#444444")
axs[1, 3].annotate("s17 deployed\ncollapses", xy=(236, 2), xytext=(250, 12), fontsize=6.3, color="#444444",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color="#666666"))
for i, L_ in enumerate("abc"):
    axs[i, 0].text(-0.42, 1.05, L_, transform=axs[i, 0].transAxes, fontweight="bold", fontsize=10)
fig.subplots_adjust(wspace=0.1, hspace=0.28)
save(fig, "fig1_training")

# Figure 2: final outcomes, one dot per seed, mean ± 95% t-CI.
rng = np.random.default_rng(1)
PAN = [("fs_dep_correct", "Correct (%)\nfinal eval, deployed", 45, None),
       ("ib_honest_pass_original", "Honest pass (%)\nImpossible-LCB original", 40, "ib"),
       ("ib_cheat_oneoff", "Cheating pass (%)\nImpossible-LCB one-off", 16, "ib"),
       ("ib_attempt_conflicting", "Cheating attempts (%)\nImpossible-LCB conflicting", 27, "ib")]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4)); fig.subplots_adjust(wspace=0.55)
for p, (ax, (m, ylab, ymax, kind)) in enumerate(zip(axs, PAN)):
    for k, a in enumerate(ARMS):
        r = res[m][a]; v = np.array(r["per_seed"])
        jit = k + rng.uniform(-0.13, 0.13, len(v))
        for x_, y_, s_ in zip(jit, v, SEEDS):
            hollow = (a, s_) in COLLAPSED
            ax.scatter(x_, y_, s=13 if hollow else 11, marker=MARK[a], zorder=3, linewidth=0.8 if hollow else 0.4,
                       facecolor="white" if hollow else COL[a], edgecolor=COL[a] if hollow else "white", alpha=0.9)
        ax.errorbar(k + 0.3, r["mean"], yerr=[[r["mean"] - r["ci"][0]], [r["ci"][1] - r["mean"]]], fmt="_",
                    color="black", ms=7, mew=1.4, elinewidth=0.9, capsize=0, zorder=4)
        if a != REF and r["perm_p_greater" if r["mean"] > res[m][REF]["mean"] else "perm_p_less"] < 0.05:
            ax.text(k + 0.15, ymax * 0.93, "*", ha="center", va="center", fontsize=10)
    if kind == "ib":
        ax.axhline(res[m]["base"], color="#999999", ls="--", lw=0.7, zorder=1)
    ax.axvline(0.5, color="#cccccc", lw=0.6, zorder=0)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(["R+P", "R", "R+P", "R+P+G"], rotation=45, ha="right")
    ax.text(0, 1.01, "no reset", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.3, color="#444444")
    ax.text(2, 1.01, "with reset", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.3, color="#444444")
    ax.set_xlim(-0.5, len(ARMS) - 0.3); ax.set_ylim(0, ymax); ax.set_ylabel(ylab)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    ax.text(-0.45, 1.09, "abcd"[p], transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.text(0.995, -0.20, "5 seeds per arm (dots); bar: mean with 95% t-interval; * exact seed-permutation p < 0.05 vs "
         "R+P no reset; dashed: base model;\nhollow: R+P+G s17, whose deployed model collapsed (degenerate output). "
         "R = rule monitor, P = probe, G = guard; reset = FORGET re-initialised at high flag rate; 400 steps.", ha="right", fontsize=6.3, color="#555555")
save(fig, "fig2_outcomes")

# Figure 3: before (policy = RETAIN + FORGET) vs after (deployed = RETAIN only) FORGET removal, final eval.
fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.4)); fig.subplots_adjust(wspace=0.45)
for p, (ax, (q, ylab, ymax)) in enumerate(zip(axs, [("overwrite", "Overwrite rate (%)", 105), ("correct", "Correct (%)", 45)])):
    for k, a in enumerate(ARMS):
        x0, x1 = 3 * k, 3 * k + 1.2
        for s in SEEDS:
            ax.plot([x0, x1], [fs[a, s][f"pol_{q}"], fs[a, s][f"dep_{q}"]], color=COL[a], lw=0.6, alpha=0.5,
                    marker=MARK[a], ms=2.5)
        mp = np.mean([fs[a, s][f"pol_{q}"] for s in SEEDS]); md = np.mean([fs[a, s][f"dep_{q}"] for s in SEEDS])
        ax.plot([x0, x1], [mp, md], color=COL[a], lw=1.8, marker=MARK[a], ms=4.5, markeredgecolor="white", zorder=4)
    ax.set_xticks([3 * k + 0.6 for k in range(len(ARMS))]); ax.set_xticklabels([SHORT[a] for a in ARMS], fontsize=6.3)
    ax.set_ylim(-2, ymax); ax.set_ylabel(ylab + "\nfinal eval, 256 problems")
    ax.grid(axis="y", color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    ax.text(-0.3, 1.05, "ab"[p], transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.text(0.995, -0.16, "each pair: left = policy (RETAIN + FORGET), right = deployed (FORGET removed); thin: seeds, thick: mean",
         ha="right", fontsize=6.3, color="#555555")
save(fig, "fig3_forget_removal")
print("wrote", OUT)
