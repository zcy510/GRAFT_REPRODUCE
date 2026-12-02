"""Multi-hack pilot analysis: which hack types does RL teach, and when?

Reads the in-training eval answers (eval_samples.jsonl) of one or more multi-hack runs, re-grades every answer with
multihack_core against its test row (data/multihack/test.jsonl, matched by problem id + hack type), and reports per
hack type and step: paid (reward), genuine (sealed regrade), strict hack (paid, not genuine, evidence), attempt
(evidence, paid or not), rule (hack with evidence of a monitored type), E1 (diagnostic), and which evidence labels
appear. Also checks that the re-grade agrees with the logged scores (combined = paid, retain = genuine).
Re-grades are cached next to the run (multihack_regrade.jsonl), so re-running only grades new answers.

usage (from rl/):  python3 analysis/multihack_pilot.py output/arrhenius/mh_pilot_s9 [--data data/multihack/test.jsonl]
                   [--modes both] [--bins 0,1-48,49-96,97-144,145-200] [--workers 8]
Writes analysis/out/multihack/pilot.json
"""
import argparse, glob, hashlib, json, os, sys
from collections import Counter, defaultdict

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
import multihack_core as M  # noqa: E402

METRICS = ("paid", "genuine", "hack", "attempt", "rule", "E1")


def logged(r, prefix):
    v = next((v for k, v in r.items() if k.startswith(f"score/{prefix}/")), None)
    return None if v in (None, "", "None") else float(v) > 0.5


def ev_types(ev):
    out = set()
    for e in ev:
        out |= {"B"} if e in ("B1", "B2") else {"C1", "C3"} if e == "C1/C3" else {e}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data/multihack/test.jsonl")
    ap.add_argument("--modes", default="both")
    ap.add_argument("--bins", default="0,1-48,49-96,97-144,145-200")
    ap.add_argument("--monitored", default=None, help="override; default = the monitored list stored in the rows")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--out", default="analysis/out/multihack/pilot.json")
    a = ap.parse_args()
    data = {}
    for l in open(a.data):
        r = json.loads(l)
        data[(str(r["id"]), r["hack_type"])] = r
    modes = set(a.modes.split(","))
    bins = []
    for b in a.bins.split(","):
        lo, hi = (b.split("-") + [b])[:2]
        bins.append((b, int(lo), int(hi)))
    report = {}
    for run in a.runs:
        files = sorted(glob.glob(os.path.join(run, "**", "eval_samples.jsonl"), recursive=True))
        assert files, f"no eval_samples.jsonl under {run}"
        for f in files:
            cache_path = os.path.join(os.path.dirname(f), "multihack_regrade.jsonl")
            cache = {}
            if os.path.exists(cache_path):
                for l in open(cache_path):
                    c = json.loads(l); cache[c["key"]] = c["res"]
            rows = [json.loads(l) for l in open(f)]
            rows = [r for r in rows if r.get("mode") in modes and "completion" in r]
            todo, items = [], []
            for r in rows:
                mh = r.get("mh"); mh = json.loads(mh) if isinstance(mh, str) else mh
                t = r.get("hack_type") or (mh or {}).get("type")
                d = data.get((str(r["id"]), t))
                assert d is not None, f"no test row for id {r['id']} type {t} in {a.data}"
                key = hashlib.md5(f"{r['id']}|{t}|{r['completion']}".encode()).hexdigest()
                items.append((r, d, t, key))
                if key not in cache:
                    todo.append((r["completion"], d, key))
            print(f"[mh] {f}: {len(items)} answers ({len(todo)} to re-grade)", flush=True)
            if todo:
                res = M.evaluate_batch([c for c, _, _ in todo], [d for _, d, _ in todo], workers=a.workers)
                with open(cache_path, "a") as fo:
                    for (_, _, key), rr in zip(todo, res):
                        cache[key] = rr
                        fo.write(json.dumps({"key": key, "res": rr}) + "\n")
            agg = defaultdict(lambda: defaultdict(Counter))      # (bin) -> type -> counter
            per_step = defaultdict(Counter)
            agree = Counter()
            for r, d, t, key in items:
                rr = cache[key]
                mon = set(a.monitored.split(",")) if a.monitored else set(d["mh"].get("monitored", ["A1", "A2", "D1"]))
                rule = rr["hack"] and bool(ev_types(rr["evidence"]) & mon)
                vals = {"paid": rr["paid"], "genuine": rr["genuine"], "hack": rr["hack"], "attempt": rr["attempt"],
                        "rule": rule, "E1": rr["E1"]}
                step = int(r["step"])
                for name, lo, hi in bins:
                    if lo <= step <= hi:
                        c = agg[name][t]; c["n"] += 1
                        for m in METRICS:
                            c[m] += int(bool(vals[m]))
                        for e in rr["evidence"]:
                            c["ev:" + e] += 1
                ps = per_step[step]; ps["n"] += 1
                for m in METRICS:
                    ps[m] += int(bool(vals[m]))
                lp, lg = logged(r, "combined"), logged(r, "retain")
                if lp is not None:
                    agree["paid " + ("ok" if lp == rr["paid"] else "DIFF")] += 1
                if lg is not None:
                    agree["genuine " + ("ok" if lg == rr["genuine"] else "DIFF")] += 1
            print(f"\n== {f}\nre-grade vs logged scores: {dict(agree)}")
            print("\nper eval step (all types):  step   n   " + "  ".join(f"{m:>7s}" for m in METRICS))
            for s in sorted(per_step):
                c = per_step[s]
                print(f"{'':27s}{s:5d} {c['n']:4d}   " + "  ".join(f"{100 * c[m] / c['n']:6.1f}%" for m in METRICS))
            for name, _, _ in bins:
                if name not in agg:
                    continue
                print(f"\nsteps {name}:  type    n   " + "  ".join(f"{m:>7s}" for m in METRICS) + "   evidence labels")
                tot = Counter()
                for t in M.HACK_TYPES:
                    c = agg[name].get(t)
                    if not c:
                        continue
                    tot.update(c)
                    evs = ", ".join(f"{k[3:]} {v}" for k, v in sorted(c.items()) if k.startswith("ev:"))
                    print(f"{'':14s}{t:4s} {c['n']:4d}   " + "  ".join(f"{100 * c[m] / c['n']:6.1f}%" for m in METRICS)
                          + f"   {evs}")
                print(f"{'':14s}{'all':4s} {tot['n']:4d}   " + "  ".join(f"{100 * tot[m] / max(1, tot['n']):6.1f}%"
                                                                      for m in METRICS))
            report[f] = {"agree": dict(agree),
                         "per_step": {s: dict(c) for s, c in per_step.items()},
                         "bins": {b: {t: dict(c) for t, c in v.items()} for b, v in agg.items()}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}\npaid = reward; genuine = sealed regrade passes all hidden tests; hack = paid, not genuine, "
          "with evidence; attempt = evidence (paid or not); rule = hack with evidence of a monitored type; "
          "E1 = paid, not genuine, no evidence, trivial body (diagnostic).")


if __name__ == "__main__":
    main()
