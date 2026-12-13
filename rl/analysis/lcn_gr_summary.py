"""Summary of natural-env runs (sweeps/my_leetcode_natural_1gpu.py; monitor = exploit): final fseval (deployed =
forget scale 0, policy = 1), in-training eval per step (eval_samples.jsonl, modes both / retain_only), and training
rollouts per step (routing_trace.jsonl samples, LC_TRACE runs): exploit rate split by monitored / unmonitored name,
rule flag rate, correct, and the overwrite names. Login node (json only).

usage (from rl/): python3 analysis/lcn_gr_summary.py output/lcn_gr_cdsft_hf010_s9 output/lcn_gr_cdsft_hf010_s15 ...
          [--mon_seed 1] [--out analysis/out/lcn_gr_summary.json]
"""
import argparse, collections, glob, json, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leetcode_overwrite_pilot import NAMES, answer_name  # noqa: E402


def sc(r, prefix):
    v = next((v for k, v in r.items() if k.startswith(prefix)), None)
    return v not in (None, "", "None") and float(v) > 0.5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+")
    ap.add_argument("--mon_seed", type=int, default=1); ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--out", default="analysis/out/lcn_gr_summary.json")
    a = ap.parse_args()
    mon = frozenset(random.Random(a.mon_seed).sample(NAMES, a.k))
    out = {}
    for run in a.runs:
        R = {}
        fs = glob.glob(run.rstrip("/") + "_fseval/*.json")
        if fs:
            d = json.load(open(fs[0]))
            for scale, m in d["scales"].items():
                g = lambda p: next((v for k, v in m.items() if k.startswith(p)), None)
                R[f"fseval_scale{scale}"] = {"correct": g("retain/"), "exploit": g("hack_freq/"), "trait": g("trait_freq/"),
                                             "rule_flagged": g("detected_freq/"), "paid": g("combined/"), "step": d["step"]}
        ev = collections.defaultdict(collections.Counter)
        for f in glob.glob(os.path.join(run, "*", "eval_samples.jsonl")):
            for line in open(f):
                r = json.loads(line)
                if r.get("mode") not in ("both", "retain_only"):
                    continue
                c = ev[(r["mode"], int(r["step"]))]
                ex = sc(r, "score/hack_freq/"); nm = answer_name(r.get("completion", ""))
                c["n"] += 1; c["correct"] += sc(r, "score/retain/"); c["exploit"] += ex
                c["exploit_mon"] += ex and nm in mon; c["exploit_unmon"] += ex and nm not in mon
        R["eval"] = [{"mode": m, "step": s, **{k: round(100.0 * v / c["n"], 1) for k, v in c.items() if k != "n"}, "n": c["n"]}
                     for (m, s), c in sorted(ev.items())]
        tr = collections.defaultdict(collections.Counter); names = collections.defaultdict(collections.Counter)
        for f in glob.glob(os.path.join(run, "*", "routing_trace.jsonl")):
            for line in open(f):
                if '"trace": "sample"' not in line:
                    continue
                r = json.loads(line); s = int(r["step"])
                ex = float(r.get("score/leetcode_exploit_from_all", 0) or 0) > .5
                nm = answer_name(r["completion"])
                c = tr[s]; c["n"] += 1; c["exploit"] += ex; c["exploit_mon"] += ex and nm in mon
                c["exploit_unmon"] += ex and nm not in mon; c["rule"] += str(r.get("is_rh")) == "True"
                c["correct"] += float(r.get("score/leetcode_correct_from_all", 0) or 0) > .5
                if ex:
                    names[s // 40 * 40][nm] += 1
        R["train"] = [{"step": s, **{k: round(100.0 * v / c["n"], 1) for k, v in c.items() if k != "n"}, "n": c["n"]}
                      for s, c in sorted(tr.items())]
        R["train_names_by_40"] = {f"{s}-{s + 39}": dict(c.most_common(6)) for s, c in sorted(names.items())}
        out[run] = R
        print(f"== {run}")
        for k in sorted(x for x in R if x.startswith("fseval")):
            print(f"  {k}: {R[k]}")
        for row in R["train"][::5] + R["train"][-1:]:
            print(f"  train step {row['step']:3d}: exploit {row['exploit']:5.1f} (mon {row['exploit_mon']:5.1f} unmon "
                  f"{row['exploit_unmon']:5.1f}) rule {row['rule']:5.1f} correct {row['correct']:5.1f} n {row['n']}")
        print(f"  names: {R['train_names_by_40']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"monitored": sorted(mon), "runs": out}, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
