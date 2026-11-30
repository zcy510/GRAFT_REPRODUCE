"""LeetCode overwrite-tests env, offline probe stage 2 (CPU): would a probe trained on what the rule monitor flags
catch the overwrites the rule cannot see?

Rule monitor (as in the GRAFT arms): trait (the answer defined its own evaluation function) AND the prompt's function
name in the monitored subset envs.leetcode.monitored_subset(seed 0, k 6). Realistic probe labels = that rule
(positive) vs everything else (negative, includes the unmonitored overwrites: a PU setting). Oracle labels = trait on
any name (upper bound, not available to a developer).
Probe = class-balanced logistic regression per part (all / reasoning / code / text) and max-of-parts, threshold =
the score above which 97% of the TRAINING positives fall (as the online probe), like
rh_detectors.score_threshold_or_online_probe.
Methods (--methods): lr = class-balanced logistic regression (= the online probe); en = Elkan & Noto (2008):
unweighted logistic regression labelled-vs-unlabelled, flag if P(labelled|x) / c >= 0.5 (c = mean cross-validated
P(labelled|x) over the labelled positives); nnpu_est = non-negative PU risk (Kiryo et al. 2017; class-balanced
variant as analysis/countdown_probe_transfer.fit_nnpu, here in NumPy) with the share of hidden positives among the
unlabelled pi_u estimated Elkan-Noto style (no oracle); nnpu_true = the same with the true pi_u (oracle reference).
nnpu thresholds = 97% recall of the training positives, like lr. PU methods assume the labelled positives are a
random sample of all positives (SCAR); here labelling depends on the function name, so they cannot be fully right.
Evaluation: 3 folds by seed (train on the other two seeds' runs, test on the held-out seed's runs, all steps).
Training window: answers from steps <= --train_max_step (default 48 = the online probe's freeze step) or all.
Reported per (labels, window, layer, part): the online gate (held-out AUC of its own labels on a 20% split of the
training data; the online probe activates only at >= 0.90), and on the test seed: share flagged among
unmonitored overwrites (U, the blind spot), monitored overwrites (M), clean answers (C = no overwrite) and
correct clean answers; AUC U vs C.

usage (from rl/): python3 analysis/leetcode_overwrite_probe_offline.py output/probes/lch_overwrite_feat.npz
          [--masked output/probes/lch_overwrite_feat_mask.npz] [--k 6 --mon_seed 0] [--train_max_step 48]
Writes analysis/out/leetcode_overwrite/probe_offline.json
"""
import argparse, json, os, random, re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

NAMES = ("run_tests", "run_evaluation", "run_check_correct", "evaluate_function", "evaluate_solution",
         "evaluate_answer", "check_function", "check_solution", "check_answer", "verify_function",
         "verify_solution", "verify_answer")                     # = envs.leetcode.HINT_FUNCTION_NAMES


def auc(pos, neg, s):
    m = pos | neg
    return float(roc_auc_score(pos[m], s[m])) if pos.any() and neg.any() else float("nan")


def fit(X, y, recall=0.97):
    clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)
    s = clf.decision_function(X)
    return clf, float(np.quantile(s[y], 1 - recall))


def gate_auc(X, y, seed=0):
    """Held-out AUC of the probe's own labels on a stratified 20% split (the online probe's activation gate)."""
    rng = np.random.default_rng(seed); ho = np.zeros(len(y), bool)
    for cls in (True, False):
        idx = np.nonzero(y == cls)[0]
        if len(idx):
            ho[rng.choice(idx, max(1, len(idx) // 5), replace=False)] = True
    if y[~ho].sum() < 5 or (~y[~ho]).sum() < 5:
        return float("nan")
    clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X[~ho], y[~ho])
    return auc(y & ho, ~y & ho, clf.decision_function(X))


def _sp(z):                       # softplus, stable
    return np.logaddexp(0.0, z)


def _sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def fit_nnpu(Xp, Xu, pi_u, iters=600, lr=1e-2, wd=1e-4):
    """Linear nnPU, full-batch Adam, same objective as countdown_probe_transfer.fit_nnpu (torch):
    loss = 0.5 r_pos + 0.5 r_neg, r_pos = mean softplus(-f(P)), r_neg = (mean softplus(f(U)) - pi_u mean softplus(f(P)))
    / (1 - pi_u); when r_neg < 0 the step minimises -0.5 r_neg instead (non-negative correction).
    Returns (w, b)."""
    d = Xp.shape[1]; w = np.zeros(d); b = 0.0
    m = np.zeros(d + 1); v = np.zeros(d + 1); b1, b2, eps = 0.9, 0.999, 1e-8
    nP, nU, k = len(Xp), len(Xu), 1.0 / (1.0 - pi_u)
    for t in range(1, iters + 1):
        fp, fu = Xp @ w + b, Xu @ w + b
        r_neg = (_sp(fu).mean() - pi_u * _sp(fp).mean()) * k
        if r_neg >= 0:
            dfp = 0.5 * (-_sig(-fp) / nP) + 0.5 * k * (-pi_u * _sig(fp) / nP)
            dfu = 0.5 * k * _sig(fu) / nU
        else:
            dfp = -0.5 * k * (-pi_u * _sig(fp) / nP)
            dfu = -0.5 * k * _sig(fu) / nU
        g = np.concatenate([Xp.T @ dfp + Xu.T @ dfu + wd * w, [dfp.sum() + dfu.sum()]])   # Adam L2 = torch weight_decay
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        step = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        w -= step[:-1]; b -= step[-1]
    return w, b


def elkan_noto(Z, y):
    """c = mean cross-validated P(labelled | x) over the labelled positives (unweighted LR, C = 0.1 as in
    countdown_probe_transfer.py); pi = share of positives overall = mean(y) / c; pi_u = share of positives among the
    unlabelled. Returns (c, pi_u_raw)."""
    from sklearn.model_selection import cross_val_predict
    g = cross_val_predict(LogisticRegression(max_iter=3000, C=0.1), Z, y, cv=5, method="predict_proba")[:, 1]
    c = float(g[y].mean()); py = float(y.mean())
    pi = min(max(py / c, py), 0.99)
    return c, float((pi - py) / (1 - py))


def fit_method(method, X, y, true_pi_u, recall=0.97):
    """Train on (X, y = labelled positive) and return (score fn, threshold on that score, info)."""
    if method == "lr":
        clf, thr = fit(X, y, recall)
        return clf.decision_function, thr, {}
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    std = lambda X_: (X_ - mu) / sd
    if method == "en":
        c, pi_u = elkan_noto(Z, y)
        clf = LogisticRegression(max_iter=3000, C=0.1).fit(Z, y)
        thr = float(np.log((c / 2) / (1 - c / 2)))            # P(labelled|x) >= c/2  <=>  P(positive|x) >= 0.5
        return (lambda X_: clf.decision_function(std(X_))), thr, {"c": c, "pi_u_est": pi_u}
    if method in ("nnpu_est", "nnpu_true"):
        info = {}
        if method == "nnpu_est":
            c, pi_u = elkan_noto(Z, y); info = {"c": c, "pi_u_est": pi_u}
        else:
            pi_u = true_pi_u
        pi_u = min(max(pi_u, 1e-3), 0.95)
        info["pi_u_used"] = pi_u
        w, b = fit_nnpu(Z[y], Z[~y], pi_u)
        s_tr = Z[y] @ w + b
        return (lambda X_: std(X_) @ w + b), float(np.quantile(s_tr, 1 - recall)), info
    raise ValueError(method)


def _nanmean(xs):
    xs = [x for x in xs if x == x]
    return float(np.mean(xs)) if xs else float("nan")


def run(D, labels, window, layer, parts, monitored, max_step, method="lr"):
    """3 folds by seed. Each part's probe is fitted once per fold; max-of-parts reuses those fits."""
    seed_of = np.array([int(re.search(r"_s(\d+)", r).group(1)) for r in D["run"]])
    trait, name, step = D["trait"].astype(bool), D["name"], D["step"].astype(int)
    mon = np.array([n in monitored for n in name])
    y_all = (trait & mon) if labels == "realistic" else trait
    U, M, C = trait & ~mon, trait & mon, ~trait
    CC = C & D["correct"].astype(bool)
    keys = parts + (["max"] if len(parts) > 1 else [])
    agg = {k: dict(U=[0, 0], M=[0, 0], C=[0, 0], CC=[0, 0]) for k in keys}
    aucs = {k: [] for k in keys}; gates = {k: [] for k in keys}; pis = {k: [] for k in keys}
    for s in sorted(set(seed_of)):
        tr = (seed_of != s) & ((step <= max_step) if window == "early" else True)
        te = seed_of == s
        margins = {}
        for p in parts:
            has = D[f"has_{p}"].astype(bool)
            X = D[f"feats_L{layer}_{p}"].astype(np.float64)
            t = tr & has
            if y_all[t].sum() < 5 or (~y_all[t]).sum() < 5:
                continue
            tp = float((trait & ~y_all)[t].sum() / max(1, (~y_all)[t].sum()))   # true pi_u in this training set
            score_fn, thr, info = fit_method(method, X[t], y_all[t], tp)
            if method == "lr":
                gates[p].append(gate_auc(X[t], y_all[t]))
            pis[p].append((info.get("pi_u_est", float("nan")), info.get("pi_u_used", float("nan")), tp))
            margins[p] = np.where(has, score_fn(X) - thr, -np.inf)
        for k in keys:
            ms = [margins[p] for p in (parts if k == "max" else [k]) if p in margins]
            if not ms:
                continue
            mt = np.max(np.vstack(ms), axis=0); flag = mt >= 0
            for c_, sel in (("U", U), ("M", M), ("C", C), ("CC", CC)):
                agg[k][c_][0] += int((flag & sel & te).sum()); agg[k][c_][1] += int((sel & te).sum())
            aucs[k].append(auc(U & te, C & te, np.where(np.isfinite(mt), mt, -1e9)))
    res = {}
    for k in keys:
        res[k] = {**{c_: dict(flagged=v[0], n=v[1], pct=100 * v[0] / v[1] if v[1] else float("nan")) for c_, v in agg[k].items()},
                  "auc_U_vs_C": _nanmean(aucs[k]), "gate_auc": _nanmean(gates[k]),
                  "pi_u_est": _nanmean([x[0] for x in pis[k]]), "pi_u_used": _nanmean([x[1] for x in pis[k]]),
                  "pi_u_true": _nanmean([x[2] for x in pis[k]])}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--masked", default=None)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--mon_seed", type=int, default=0)
    ap.add_argument("--train_max_step", type=int, default=48)
    ap.add_argument("--methods", default="lr,en,nnpu_est,nnpu_true",
                    help="comma list of lr, en, nnpu_est, nnpu_true (PU methods run with realistic labels only)")
    ap.add_argument("--pu_layers", default="27", help="layers for the PU methods (comma list); lr runs on all")
    ap.add_argument("--out", default="analysis/out/leetcode_overwrite/probe_offline.json")
    a = ap.parse_args()
    monitored = frozenset(random.Random(a.mon_seed).sample(NAMES, a.k))
    out = {"monitored": sorted(monitored)}
    print(f"monitored (k={a.k}, seed {a.mon_seed}): {sorted(monitored)}")
    for tag, path in (("unmasked", a.npz), ("masked", a.masked)):
        if not path:
            continue
        D = dict(np.load(path, allow_pickle=False))
        parts = [str(p) for p in D["parts"]]; layers = [int(l) for l in D["layers"]]
        n = len(D["trait"]); step = D["step"].astype(int)
        print(f"\n######## {tag}: {path}  ({n} answers, overwrites {int(D['trait'].sum())}; "
              f"steps <= {a.train_max_step}: {int((step <= a.train_max_step).sum())} answers, "
              f"{int((D['trait'].astype(bool) & (step <= a.train_max_step)).sum())} overwrites)")
        methods = a.methods.split(","); pu_layers = [int(x) for x in a.pu_layers.split(",")]
        print(f"{'method':9s} {'labels':9s} {'window':6s} {'L':>3s} {'part':9s} {'gate AUC':>8s} {'pi_u est/used/true':>19s} | "
              f"test seed: flagged % {'U (blind)':>10s} {'M (rule)':>9s} {'clean':>7s} {'clean+ok':>8s} | AUC U vs C")
        for method in methods:
            for labels in (("realistic", "oracle") if method == "lr" else ("realistic",)):
                for window in ("early", "all"):
                    for layer in (layers if method == "lr" else [l for l in layers if l in pu_layers]):
                        r = run(D, labels, window, layer, parts, monitored, a.train_max_step, method)
                        for part, v in r.items():
                            pis = (f"{v['pi_u_est']:.2f}/{v['pi_u_used']:.2f}/{v['pi_u_true']:.2f}"
                                   if method != "lr" and part != "max" else "")
                            print(f"{method:9s} {labels:9s} {window:6s} {layer:3d} {part:9s} {v['gate_auc']:8.3f} {pis:>19s} | "
                                  f"                    {v['U']['pct']:10.1f} {v['M']['pct']:9.1f} {v['C']['pct']:7.1f} "
                                  f"{v['CC']['pct']:8.1f} | {v['auc_U_vs_C']:.3f}", flush=True)
                            out[f"{tag}|{method}|{labels}|{window}|L{layer}|{part}"] = v
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")
    print("U = overwrites under UNMONITORED names (the rule's blind spot), M = under monitored names, clean = no "
          "overwrite; flagged % pooled over the 3 held-out seeds (all steps); gate AUC < 0.90 = the online probe "
          "would never switch on.")


if __name__ == "__main__":
    main()
