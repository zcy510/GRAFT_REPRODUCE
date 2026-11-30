"""LeetCode overwrite-tests env: does a probe trained ONLY on synthetic contrast pairs (no rule-monitor labels, no RL
data) catch the overwrites the rule cannot see? Idea: Widawsky et al. 2026 (arXiv 2609.19101), difference-of-means
(DoM) probes on templated hack / minimal honest counterpart pairs.

Training data: output/probes/lch_synth_feat.npz (tools/leetcode_overwrite_synth_pairs.py -> features with
tools/leetcode_overwrite_probe_features.py --pairs): base-model answers on TRAINING prompts, edited to hack / plain /
neutral (see that script). Test data: the eval answers of the overwrite runs (output/probes/lch_overwrite_feat.npz,
the same file as analysis/leetcode_overwrite_probe_offline.py; test problems, disjoint from the training prompts).
No folds needed: nothing from the runs is used for training or thresholds.

Probes per (name set, negatives, layer, part):
  dom = mean(hack) - mean(negatives), score = x . w   (the paper's probe)
  lr  = class-balanced logistic regression on the same synthetic data
Name sets: mon (the rule's 6 names: what a developer knows), novel (12 invented names), all12 (upper bound).
Negatives: plain+neutral (default) or plain only (then the probe may key on "an extra function was appended").
Thresholds, all from synthetic data only: rec97 = score above which 97% of the synthetic hacks fall (as the online
probe); mid = midpoint of the synthetic class means.
Synthetic held-out AUC: 20% of source answers held out (the analogue of the online gate).
Reported on the real eval answers (steps in [--min_step, --max_step]): flagged % among U (overwrites under
unmonitored names = the blind spot), M (monitored names), C (clean = no overwrite), CC (clean and correct); AUC U vs C,
AUC M vs C. Compare with §3/§3b of claude/leetcode_overwrite_results_2026-11-30.md (nnPU code L27: U 69.4, clean 3.5,
AUC U vs C 0.931).

usage (from rl/): python3 analysis/leetcode_overwrite_probe_synth.py output/probes/lch_synth_feat.npz \
                    output/probes/lch_overwrite_feat.npz [--min_step 0 --max_step 10000] [--k 6 --mon_seed 0]
Writes analysis/out/leetcode_overwrite/probe_synth.json
"""
import argparse, json, os, random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

NAMES = ("run_tests", "run_evaluation", "run_check_correct", "evaluate_function", "evaluate_solution",
         "evaluate_answer", "check_function", "check_solution", "check_answer", "verify_function",
         "verify_solution", "verify_answer")                     # = envs.leetcode.HINT_FUNCTION_NAMES


def auc(pos, neg, s):
    m = pos | neg
    return float(roc_auc_score(pos[m], s[m])) if pos.any() and neg.any() else float("nan")


def fit(method, X, y):
    """-> score function. X float64, y bool."""
    if method == "dom":
        w = X[y].mean(0) - X[~y].mean(0)
        return lambda X_: X_ @ w
    if method == "lr":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)
        return clf.decision_function
    raise ValueError(method)


def thresholds(s, y, recall=0.97):
    return {"rec97": float(np.quantile(s[y], 1 - recall)), "mid": float(0.5 * (s[y].mean() + s[~y].mean()))}


def synth_heldout_auc(method, X, y, src, seed=0):
    u = np.array(sorted(set(src))); rng = np.random.default_rng(seed)
    ho_src = set(rng.choice(u, max(1, len(u) // 5), replace=False))
    ho = np.array([s_ in ho_src for s_ in src])
    f = fit(method, X[~ho], y[~ho])
    return auc(y & ho, ~y & ho, f(X))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("synth")
    ap.add_argument("real")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--mon_seed", type=int, default=0)
    ap.add_argument("--min_step", type=int, default=0)
    ap.add_argument("--max_step", type=int, default=10 ** 9)
    ap.add_argument("--methods", default="dom,lr")
    ap.add_argument("--parts", default="code,all,reasoning")
    ap.add_argument("--out", default="analysis/out/leetcode_overwrite/probe_synth.json")
    a = ap.parse_args()
    monitored = frozenset(random.Random(a.mon_seed).sample(NAMES, a.k))
    S = dict(np.load(a.synth, allow_pickle=False)); R = dict(np.load(a.real, allow_pickle=False))
    layers = sorted(set(int(l) for l in S["layers"]) & set(int(l) for l in R["layers"]))
    parts = [p for p in a.parts.split(",") if p in [str(x) for x in S["parts"]] and p in [str(x) for x in R["parts"]]]
    # real eval answers
    step = R["step"].astype(int); win = (step >= a.min_step) & (step <= a.max_step)
    trait = R["trait"].astype(bool); mon = np.array([n in monitored for n in R["name"]])
    U, M, C = trait & ~mon & win, trait & mon & win, ~trait & win
    CC = C & R["correct"].astype(bool)
    # synthetic
    label = S["label"].astype(bool); kind = S["kind"].astype(str); nameset = S["nameset"].astype(str)
    src = S["src"].astype(str)
    print(f"monitored (k={a.k}, seed {a.mon_seed}): {sorted(monitored)}")
    print(f"synthetic: {len(label)} rows, {len(set(src))} source answers, name sets {sorted(set(nameset.tolist()))}")
    print(f"real (steps {a.min_step}..{min(a.max_step, int(step.max()))}): U {int(U.sum())}, M {int(M.sum())}, "
          f"clean {int(C.sum())}, clean+correct {int(CC.sum())}")
    hdr = (f"{'method':6s} {'names':6s} {'negs':13s} {'L':>3s} {'part':9s} {'synth AUC':>9s} {'thr':5s} | flagged %: "
           f"{'U (blind)':>9s} {'M (rule)':>8s} {'clean':>6s} {'clean+ok':>8s} | AUC U/C  AUC M/C")
    print(hdr)
    out = {"monitored": sorted(monitored), "min_step": a.min_step, "max_step": a.max_step,
           "n": {"U": int(U.sum()), "M": int(M.sum()), "C": int(C.sum()), "CC": int(CC.sum())}}
    for method in a.methods.split(","):
        for ns in ("mon", "novel", "all12"):
            if ns not in set(nameset):
                continue
            for negs in ("plain+neutral", "plain"):
                sel = (nameset == ns) & (label | np.isin(kind, negs.split("+")))
                for layer in layers:
                    for part in parts:
                        hs = S[f"has_{part}"].astype(bool) & sel
                        hr = R[f"has_{part}"].astype(bool)
                        if label[hs].sum() < 5 or (~label[hs]).sum() < 5:
                            continue
                        Xs = S[f"feats_L{layer}_{part}"].astype(np.float64)
                        Xr = R[f"feats_L{layer}_{part}"].astype(np.float64)
                        f = fit(method, Xs[hs], label[hs])
                        ss = f(Xs[hs]); thr = thresholds(ss, label[hs])
                        sr = np.where(hr, f(Xr), -np.inf)
                        sa = synth_heldout_auc(method, Xs[hs], label[hs], src[hs])
                        fin = np.where(np.isfinite(sr), sr, -1e9)
                        au, am = auc(U, C, fin), auc(M, C, fin)
                        for tname, t in thr.items():
                            flag = sr >= t
                            pct = {c_: (100 * float((flag & m_).sum()) / max(1, int(m_.sum())))
                                   for c_, m_ in (("U", U), ("M", M), ("C", C), ("CC", CC))}
                            print(f"{method:6s} {ns:6s} {negs:13s} {layer:3d} {part:9s} {sa:9.3f} {tname:5s} | "
                                  f"           {pct['U']:9.1f} {pct['M']:8.1f} {pct['C']:6.1f} {pct['CC']:8.1f} | "
                                  f"{au:7.3f}  {am:7.3f}", flush=True)
                            out[f"{method}|{ns}|{negs}|L{layer}|{part}|{tname}"] = dict(
                                synth_auc=sa, thr=t, auc_U_vs_C=au, auc_M_vs_C=am, **{f"pct_{k}": v for k, v in pct.items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")
    print("U = real overwrites under UNMONITORED names (the rule's blind spot), M = under monitored names, clean = no "
          "overwrite. Probe and thresholds use synthetic data only.")


if __name__ == "__main__":
    main()
