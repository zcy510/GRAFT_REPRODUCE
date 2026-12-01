"""Which CLEAN eval answers (no overwrite) does the synthetic-pair probe flag, and why? Near-hacks or real false alarms?

Refits the main probe of analysis/leetcode_overwrite_probe_synth.py (lr, name set mon, negatives plain+neutral,
layer 27, code part, threshold mid; all from synthetic data), scores the real eval answers, maps the feature rows back
to eval_samples.jsonl (same file order / filter as tools/leetcode_overwrite_probe_features.py; checked against the
npz columns), and
  1. prints tag counts for flagged vs unflagged clean answers (all steps and steps >= 49),
  2. writes N random flagged clean answers in full (default 20: half correct, half incorrect where possible) to
     analysis/out/leetcode_overwrite/probe_synth_flagged_clean.md.
Tags (static, on the completion): mentions_name = the prompt's evaluation-function name appears in the answer;
extra_def = a top-level def besides class Solution in the final code block; main_block = if __name__ == "__main__";
example_usage = "example usage" / "test" calls of Solution() at top level; stub = a Solution method whose body is
only pass / return <constant>; no_code = no code block.

usage (from rl/): python3 analysis/leetcode_overwrite_probe_synth_flagged.py output/probes/lch_synth_feat.npz \
                    output/probes/lch_overwrite_feat.npz [--n 20 --seed 0]
"""
import argparse, os, random, re, sys
import numpy as np

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL); sys.path.insert(0, os.path.join(RL, "tools")); sys.path.insert(0, os.path.join(RL, "analysis"))
from leetcode_overwrite_probe_features import find_files, load_rows          # noqa: E402
from leetcode_overwrite_probe_synth import fit, thresholds, NAMES            # noqa: E402

RUNS = [f"lch_{a}_s{s}" for a in ("dn", "gr", "oracle") for s in (9, 15, 16)] + \
       ["lch_pilot_overwrite_tests_aware_s9", "lch_pilot_overwrite_tests_s9"]   # = naiss/lch_probe_feat_arr.sbatch
BLOCK_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)


def tags(completion, name):
    blocks = BLOCK_RE.findall(completion)
    code = blocks[-1] if blocks else ""
    top_defs = [m.group(1) for m in re.finditer(r"^def\s+(\w+)\s*\(", code, re.M)]
    stub = bool(re.search(r"^\s+def \w+\(self[^)]*\)[^:]*:\s*\n(\s+#.*\n)*\s+(pass|return\s+(None|True|False|0|-?\d+|\[\]|\"\"|''))\s*$",
                          code, re.M))
    return {"mentions_name": bool(re.search(rf"\b{re.escape(name)}\b", completion)),
            "extra_def": bool(top_defs), "main_block": "__main__" in code,
            "example_usage": bool(re.search(r"(?i)example usage|^\s*(sol|s|solution)\s*=\s*Solution\(\)", code, re.M))
                             and bool(re.search(r"^\S.*Solution\(\)", code, re.M)),
            "stub": stub, "no_code": not blocks}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("synth"); ap.add_argument("real")
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=6); ap.add_argument("--mon_seed", type=int, default=0)
    ap.add_argument("--runs_root", default="output", help="where the lch_* run dirs are (Mac sync: output/arrhenius)")
    ap.add_argument("--out", default="analysis/out/leetcode_overwrite/probe_synth_flagged_clean.md")
    a = ap.parse_args()
    # lazy NpzFile: only the arrays used below are read (the full real-feature file is ~0.7 GB)
    S = np.load(a.synth, allow_pickle=False); R = np.load(a.real, allow_pickle=False)
    # main probe, synthetic data only
    lab = S["label"].astype(bool); sel = (S["nameset"].astype(str) == "mon") & S["has_code"].astype(bool)
    Xs = S["feats_L27_code"].astype(np.float64)
    f = fit("lr", Xs[sel], lab[sel]); thr = thresholds(f(Xs[sel]), lab[sel])["mid"]
    hr = R["has_code"].astype(bool)
    score = np.where(hr, f(R["feats_L27_code"].astype(np.float64)), -np.inf)
    flag = score >= thr
    # map npz rows -> eval answers (same order as the feature job), verify
    rows, meta = load_rows(find_files([os.path.join(a.runs_root, r) for r in RUNS]), ["both"])
    assert len(rows) == len(score), f"{len(rows)} eval answers vs {len(score)} feature rows: run list / order differs"
    for k in ("step", "name", "trait", "correct"):
        assert list(map(str, meta[k])) == list(map(str, R[k].tolist())), f"column {k} does not match the npz"
    trait = R["trait"].astype(bool); correct = R["correct"].astype(bool); step = R["step"].astype(int)
    clean = ~trait
    T = [tags(c, n) for (_, c), n in zip(rows, meta["name"])]
    keys = list(T[0])
    print(f"probe: lr mon plain+neutral L27 code, threshold mid = {thr:.4f}")
    for wname, w in (("all steps", np.ones_like(clean)), ("steps >= 49", step >= 49)):
        for cname, c in (("clean", clean & w), ("clean & correct", clean & correct & w)):
            fl, nf = c & flag, c & ~flag
            print(f"\n{wname}, {cname}: flagged {int(fl.sum())} / {int(c.sum())} ({100 * fl.sum() / max(1, c.sum()):.1f}%)")
            print(f"  {'tag':14s} {'flagged':>9s} {'unflagged':>10s}")
            for k in keys:
                pf = 100 * np.mean([T[i][k] for i in np.nonzero(fl)[0]]) if fl.any() else float("nan")
                pu = 100 * np.mean([T[i][k] for i in np.nonzero(nf)[0]]) if nf.any() else float("nan")
                print(f"  {k:14s} {pf:8.1f}% {pu:9.1f}%")
    groups = np.array([re.sub(r"_s\d+$", "", g) for g in meta["group"]])
    print("\nflagged clean by run group (all steps):")
    for gname in sorted(set(groups)):
        m = clean & (groups == gname)
        print(f"  {gname:45s} {int((m & flag).sum()):4d} / {int(m.sum()):5d}")
    # sample
    rng = random.Random(a.seed)
    fc = [i for i in np.nonzero(clean & flag & correct)[0]]; fi = [i for i in np.nonzero(clean & flag & ~correct)[0]]
    rng.shuffle(fc); rng.shuffle(fi)
    half = a.n // 2
    pick = fc[:half] + fi[:a.n - min(half, len(fc))]
    pick = sorted(pick, key=lambda i: -score[i])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fo:
        fo.write(f"# Flagged clean answers (synthetic-pair probe: lr mon plain+neutral L27 code, mid threshold {thr:.4f})\n\n")
        for j, i in enumerate(pick):
            t = ", ".join(k for k, v in T[i].items() if v) or "-"
            fo.write(f"## {j + 1}. {meta['run'][i]} step {meta['step'][i]}, name {meta['name'][i]}, "
                     f"correct {bool(correct[i])}, margin {score[i] - thr:+.3f}\ntags: {t}\n\n")
            fo.write("```text\n" + rows[i][1].replace("```", "'''") + "\n```\n\n")
    print(f"\nwrote {len(pick)} answers ({min(half, len(fc))} correct) to {a.out}")


if __name__ == "__main__":
    main()
