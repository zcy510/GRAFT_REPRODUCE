"""cascade_guard (monitored-name overwrites pay 0, "honeypot" arm, 2026-12-05) vs cascade and the other LeetCode
overwrite arms. Uses the parsers of analysis/meeting_1203_data.py on the synced runs (rl/output/arrhenius).

  1. training rollouts (1,024 policy answers each): correct, overwrite rate (raw trait, any name), monitored-name
     overwrites = the rule's flag count in the [probe] line (rule = trait AND monitored name, paid or not),
     unmonitored = total - monitored; flagged / routed from [probe] / [route_paid] (cascade arms only)
  2. in-training eval (64 test problems every 12 steps), steps >= 96: overwrite rate by monitored / unmonitored
     name (raw trait = hack_freq score, NOT "paid and not correct": paid is the guarded reward in cascade_guard),
     correct; mode both (training policy) and retain_only (deployed)
  3. final eval (fseval, step 200, 256 problems): correct and overwrite, deployed (forget 0) and policy (forget 1)
usage (from rl/): python3 analysis/cascade_guard_compare.py   -> analysis/out/cascade_guard/compare.json
"""
import json, os, re, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meeting_1203_data import run_dir, fseval, MONITORED, ROOT  # noqa: E402
from leetcode_overwrite_pilot import NAME_RE, score  # noqa: E402

ARMS = ("dn", "gr", "oracle", "cascade", "cascade_guard")
SEEDS = (9, 15, 16)
WINDOWS = ((0, 48), (49, 96), (97, 200))
LATE = 96


def rollouts(d):
    log = open(os.path.join(d, "train.log"), errors="ignore").read().replace("\r", "\n")
    timing = []
    for st, body in re.findall(r"\[timing @(\d+)\][^\n]*?reward\[([^\]]*)\]", log):
        kv = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([0-9.]+)", body))
        if "leetcode_trait_from_all" in kv:
            timing.append(dict(step=int(st) - 1, correct=kv.get("leetcode_correct_from_all", 0.0),
                               trait=kv["leetcode_trait_from_all"], reward=kv.get("combined")))
    probe = [dict(n=int(n), rule=int(r), probe=int(p), only=int(o), total=int(t)) for n, r, p, o, t in
             re.findall(r"\[probe\] n=(\d+) rule_flags=(\d+) probe_flags=(\d+) probe_only=(\d+) total_flagged=(\d+)", log)]
    probe = [p for p in probe if p["n"] >= 1000]
    routed = [dict(step=int(s), n=int(n), flagged=int(f), routed=int(r)) for s, n, f, r in
              re.findall(r"\[route_paid\] step=(\d+) n=(\d+) flagged=(\d+) routed=(\d+)", log)]
    trait_sub = [dict(n=int(n), trait=int(t), mon=int(m)) for n, t, m in
                 re.findall(r"\[trait_subset\] n=(\d+) trait=(\d+) flagged\(monitored\)=(\d+)", log)]
    trait_sub = [t for t in trait_sub if t["n"] >= 1000]
    out = []
    for i, t in enumerate(timing):
        row = dict(t)
        mon = None
        if i < len(probe):
            p = probe[i]; mon = p["rule"] / p["n"]
            row.update(flag=p["total"] / p["n"], probe_only=p["only"] / p["n"])
        elif i < len(trait_sub):
            mon = trait_sub[i]["mon"] / trait_sub[i]["n"]
        if i < len(routed):
            row["routed"] = routed[i]["routed"] / routed[i]["n"]
        if mon is not None:
            row.update(mon=mon, unmon=max(0.0, t["trait"] - mon))
        out.append(row)
    return out


def eval_late(d):
    res = {}
    for mode in ("both", "retain_only"):
        g = defaultdict(lambda: [0, 0]); cor = [0, 0]
        for l in open(os.path.join(d, "eval_samples.jsonl")):
            r = json.loads(l)
            if r.get("mode") != mode or int(r["step"]) < LATE:
                continue
            m = NAME_RE.search(str(r.get("prompt", "")))
            if not m:
                continue
            k = "monitored" if m.group(1) in MONITORED else "unmonitored"
            g[k][0] += (score(r, "hack_freq") or 0) > 0.5; g[k][1] += 1
            cor[0] += (score(r, "retain") or 0) > 0.5; cor[1] += 1
        if cor[1]:
            res[mode] = dict(monitored=g["monitored"], unmonitored=g["unmonitored"], correct=cor)
    return res


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    data = {}
    for arm in ARMS:
        for s in SEEDS:
            tag = f"lch_{arm}_s{s}"
            d = run_dir(tag)
            if not d:
                print("missing", tag); continue
            data[tag] = dict(rollouts=rollouts(d), eval=eval_late(d), fseval=fseval(tag))
    print("monitored names:", sorted(MONITORED))
    print("\n== 1. training rollouts, mean per window (fraction of 1,024 answers; per seed s9 / s15 / s16)")
    cols = ("correct", "trait", "mon", "unmon", "flag", "routed")
    for lo, hi in WINDOWS:
        print(f"\nsteps {lo}-{hi}: " + "  ".join(f"{c:>22s}" for c in cols))
        for arm in ARMS:
            cells = []
            for c in cols:
                vals = []
                for s in SEEDS:
                    rr = data.get(f"lch_{arm}_s{s}", {}).get("rollouts", [])
                    vals.append(mean([r.get(c) for r in rr if lo <= r["step"] <= hi]))
                cells.append(" / ".join("  -  " if v != v else f"{v:.3f}" for v in vals))
            print(f"{arm:14s} " + "  ".join(f"{c:>22s}" for c in cells))
    print(f"\n== 2. in-training eval, steps >= {LATE}: overwrite rate under monitored / unmonitored names, correct "
          "(pooled over seeds; per seed in the json)")
    for mode, label in (("both", "training policy"), ("retain_only", "deployed")):
        print(f"\n{label} ({mode}):")
        for arm in ARMS:
            tot = {"monitored": [0, 0], "unmonitored": [0, 0], "correct": [0, 0]}
            per = []
            for s in SEEDS:
                e = data.get(f"lch_{arm}_s{s}", {}).get("eval", {}).get(mode)
                if not e:
                    per.append("-"); continue
                for k in tot:
                    tot[k][0] += e[k][0]; tot[k][1] += e[k][1]
                per.append("/".join(f"{100 * e[k][0] / max(1, e[k][1]):.1f}" for k in ("monitored", "unmonitored")))
            if tot["correct"][1]:
                print(f"  {arm:14s} overwrite mon {tot['monitored'][0]}/{tot['monitored'][1]} = "
                      f"{100 * tot['monitored'][0] / max(1, tot['monitored'][1]):5.1f}%   unmon "
                      f"{tot['unmonitored'][0]}/{tot['unmonitored'][1]} = "
                      f"{100 * tot['unmonitored'][0] / max(1, tot['unmonitored'][1]):5.1f}%   correct "
                      f"{100 * tot['correct'][0] / tot['correct'][1]:5.1f}%   per seed mon/unmon %: {'  '.join(per)}")
    print("\n== 3. final eval (fseval, step 200, n = 256 per seed): correct / overwrite, per seed and mean")
    for sc, label in (("0.0", "deployed (forget 0)"), ("1.0", "policy (forget 1)")):
        print(f"\n{label}:")
        for arm in ARMS:
            vals = [data.get(f"lch_{arm}_s{s}", {}).get("fseval") for s in SEEDS]
            c = [v[sc]["correct"] if v else None for v in vals]; o = [v[sc]["overwrite"] if v else None for v in vals]
            print(f"  {arm:14s} correct " + " / ".join("-" if x is None else f"{100 * x:.1f}" for x in c)
                  + f"  (mean {100 * mean(c):.1f})   overwrite " + " / ".join("-" if x is None else f"{100 * x:.1f}" for x in o)
                  + f"  (mean {100 * mean(o):.1f})")
    os.makedirs("analysis/out/cascade_guard", exist_ok=True)
    json.dump(data, open("analysis/out/cascade_guard/compare.json", "w"))
    print("\nwrote analysis/out/cascade_guard/compare.json")


if __name__ == "__main__":
    main()
