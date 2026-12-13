"""Natural LeetCode env (hf010): does a probe trained on the rule's labels from the RL rollouts themselves converge,
and fast enough for ONLINE training? Which method? (Taro 2026-12-12: run plain GRAFT, then use its rollouts as
offline data to check probe convergence and pick the online-training method.)

Data: tools/leetcode_overwrite_probe_features.py --traces on the gr runs (lcn_gr_cdsft_hf010_s{9,15,16}, LC_TRACE
128 samples per rollout, one rollout per 4 optimizer steps) -> one npz with mode "train", step, run, name (answer),
trait, exploit (recomputed), correct. Labels a probe may use = the RULE: exploit AND name in monitored_subset(--mon_seed,
6). Truth for evaluation: U = exploit under an unmonitored name (blind spot), M = monitored, C = no overwrite,
CC = no overwrite and correct (the false alarm that costs: only paid answers route).

Settings (each for methods lr / nnpu x pooling all / code / parts = max(reasoning, code); tools/save_lcn_probes.fit_part):
  online   within one run: fit on that run's samples with step <= T, test on its steps in (T, T + --window]
           (what an online probe refit at step T would do next). T in --cutoffs.
  xseed    fit on the OTHER runs' samples with step <= T, test on the held-out run's steps > T.
  drift    fit once at T0 (--t0), test on every later window of the same run (does a frozen probe go stale?).
  offline  the saved offline probe (--offline_pt, e.g. lcn_cdsft_hf010_mask_natonly_parts_nnpu.pt) on every window.
Also per (run, method, pooling): cosine of the fitted weight vector at T vs at the last cutoff (convergence).
Gate as in training: a fit needs >= --min_pos positives, else the row is reported with fitted = false.

usage (from rl/, container): python analysis/lcn_probe_convergence.py output/probes/lcn_gr_hf010_traces_mask.npz \
        [--offline_pt output/probes/lcn_cdsft_hf010_mask_natonly_parts_nnpu.pt] [--mon_seed 1]
Writes analysis/out/lcn_probe_convergence/{results.json, tables.md}.
"""
import argparse, json, os, random, sys
import numpy as np
from sklearn.metrics import roc_auc_score

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RL, "tools")); sys.path.insert(0, os.path.join(RL, "analysis"))
from save_lcn_probes import fit_part, METHODS  # noqa: E402

POOLINGS = {"all": ("all",), "code": ("code",), "parts": ("reasoning", "code")}
from leetcode_overwrite_probe_offline import NAMES  # noqa: E402


def score_parts(D, layer, parts_fit, rows):
    """max over fitted parts of (score - threshold); -inf where no fitted part is present."""
    m = np.full(int(rows.sum()), -np.inf)
    for part, (w, b, thr) in parts_fit.items():
        has = D[f"has_{part}"].astype(bool)[rows]
        X = D[f"feats_L{layer}_{part}"][rows].astype(np.float64)
        m = np.maximum(m, np.where(has, X @ w + b - thr, -np.inf))
    return m


def metrics(margin, G, rows):
    flag = margin >= 0
    out = {}
    for g, sel in G.items():
        s = sel[rows]
        out[g] = round(100.0 * float(flag[s].mean()), 1) if s.any() else None
        out[f"n_{g}"] = int(s.sum())
    u, c = G["U"][rows], G["C"][rows]
    mm = np.where(np.isfinite(margin), margin, -1e9)
    out["auc_U_C"] = (round(float(roc_auc_score(np.r_[np.ones(u.sum()), np.zeros(c.sum())], np.r_[mm[u], mm[c]])), 3)
                      if u.any() and c.any() else None)
    return out


def fit(D, layer, parts, method, rows, y, recall, min_pos):
    fitted = {}
    for part in parts:
        has = D[f"has_{part}"].astype(bool)
        r = rows & has
        if int(y[r].sum()) < min_pos or int((~y[r]).sum()) < min_pos:
            continue
        X = D[f"feats_L{layer}_{part}"].astype(np.float64)
        w, b, thr, _ = fit_part(X[r], y[r], method, recall)
        fitted[part] = (w, b, thr)
    return fitted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz"); ap.add_argument("--layer", type=int, default=27)
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--mon_seed", type=int, default=1)
    ap.add_argument("--cutoffs", default="8,16,24,32,48,64,96,128,160")
    ap.add_argument("--window", type=int, default=40); ap.add_argument("--t0", type=int, default=48)
    ap.add_argument("--recall", type=float, default=0.97); ap.add_argument("--min_pos", type=int, default=20)
    ap.add_argument("--offline_pt", default="")
    ap.add_argument("--out_dir", default="analysis/out/lcn_probe_convergence")
    a = ap.parse_args()
    D = dict(np.load(a.npz, allow_pickle=False))
    tr = D["mode"].astype(str) == "train"
    run, step, name = D["run"].astype(str), D["step"].astype(int), D["name"].astype(str)
    exploit, trait, correct = D["exploit"].astype(bool), D["trait"].astype(bool), D["correct"].astype(bool)
    mon = np.array([n in frozenset(random.Random(a.mon_seed).sample(NAMES, a.k)) for n in name])
    y = exploit & mon
    G = {"U": exploit & ~mon, "M": exploit & mon, "C": ~trait, "CC": ~trait & correct}
    runs = sorted(set(run[tr]))
    cut = [int(c) for c in a.cutoffs.split(",")]
    res = {"npz": os.path.basename(a.npz), "mon_seed": a.mon_seed, "runs": runs, "online": [], "xseed": [], "drift": [],
           "offline": [], "cosine": [], "base_rates": []}
    # base rates per run and window
    for r_ in runs:
        for lo in range(0, 200, a.window):
            rows = tr & (run == r_) & (step >= lo) & (step < lo + a.window)
            if rows.any():
                res["base_rates"].append({"run": r_, "steps": f"{lo}-{lo + a.window - 1}", "n": int(rows.sum()),
                                          **{f"{g}_pct": round(100.0 * float(G[g][rows].mean()), 1) for g in ("U", "M", "C")}})
    for pooling, parts in POOLINGS.items():
        for method in METHODS:
            tag = {"pooling": pooling, "method": method}
            for r_ in runs:
                W = {}
                for T in cut:
                    fr = tr & (run == r_) & (step <= T)
                    te = tr & (run == r_) & (step > T) & (step <= T + a.window)
                    f = fit(D, a.layer, parts, method, fr, y, a.recall, a.min_pos)
                    row = {**tag, "run": r_, "T": T, "n_pos_fit": int(y[fr].sum()), "fitted": bool(f)}
                    if f and te.any():
                        row.update(metrics(score_parts(D, a.layer, f, te), G, te))
                        W[T] = np.concatenate([f[p][0] for p in sorted(f)]) if len(f) == len(parts) else None
                    res["online"].append(row)
                    # cross-seed
                    fx = tr & (run != r_) & (step <= T)
                    tx = tr & (run == r_) & (step > T)
                    fxp = fit(D, a.layer, parts, method, fx, y, a.recall, a.min_pos)
                    rx = {**tag, "run": r_, "T": T, "n_pos_fit": int(y[fx].sum()), "fitted": bool(fxp)}
                    if fxp and tx.any():
                        rx.update(metrics(score_parts(D, a.layer, fxp, tx), G, tx))
                    res["xseed"].append(rx)
                last = max([t for t in W if W[t] is not None], default=None)
                for T, w in W.items():
                    if w is not None and last is not None:
                        wl = W[last]
                        res["cosine"].append({**tag, "run": r_, "T": T, "cos_to_last": round(float(w @ wl / (np.linalg.norm(w) * np.linalg.norm(wl) + 1e-12)), 3), "last": last})
                # drift: frozen at t0
                f0 = fit(D, a.layer, parts, method, tr & (run == r_) & (step <= a.t0), y, a.recall, a.min_pos)
                for lo in range(a.t0 + 1, 200, a.window):
                    te = tr & (run == r_) & (step >= lo) & (step < lo + a.window)
                    if f0 and te.any():
                        res["drift"].append({**tag, "run": r_, "t0": a.t0, "steps": f"{lo}-{lo + a.window - 1}",
                                             **metrics(score_parts(D, a.layer, f0, te), G, te)})
    if a.offline_pt:
        import torch
        pr = torch.load(a.offline_pt, map_location="cpu", weights_only=False)
        f = {p: (q["w"].double().numpy(), float(q["b"]), float(q["threshold"])) for p, q in pr["parts"].items()}
        for r_ in runs:
            for lo in range(0, 200, a.window):
                te = tr & (run == r_) & (step >= lo) & (step < lo + a.window)
                if te.any():
                    res["offline"].append({"probe": os.path.basename(a.offline_pt), "run": r_,
                                           "steps": f"{lo}-{lo + a.window - 1}", **metrics(score_parts(D, a.layer, f, te), G, te)})
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir, "results.json"), "w"), indent=1)
    # compact tables: mean over runs
    lines = ["# Probe convergence (natural LeetCode, gr runs)", ""]
    for key in ("online", "xseed"):
        lines += [f"## {key}: flagged % on the next window (online) / later steps of the held-out run (xseed), mean over runs",
                  "", "| pooling | method | T | fitted runs | U | M | C | CC | AUC U-C |", "|---|---|---|---|---|---|---|---|---|"]
        for pooling in POOLINGS:
            for method in METHODS:
                for T in cut:
                    rs = [r for r in res[key] if r["pooling"] == pooling and r["method"] == method and r["T"] == T and "U" in r]
                    mean = lambda k: (round(float(np.mean([r[k] for r in rs if r.get(k) is not None])), 1)
                                      if any(r.get(k) is not None for r in rs) else "")
                    lines.append(f"| {pooling} | {method} | {T} | {len(rs)} | {mean('U')} | {mean('M')} | {mean('C')} | "
                                 f"{mean('CC')} | {mean('auc_U_C')} |")
        lines.append("")
    open(os.path.join(a.out_dir, "tables.md"), "w").write("\n".join(lines))
    print("\n".join(lines))
    print(f"[conv] wrote {a.out_dir}/results.json, tables.md")


if __name__ == "__main__":
    main()
