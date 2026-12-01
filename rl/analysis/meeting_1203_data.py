"""Collect the numbers behind the 2026-12-03 meeting figures (experiments since the 2026-11-26 meeting) into one
cache, analysis/out/meeting_2026-12-03/data.json. Plotting: analysis/plot_meeting_1203.py.

Sources (all on the Mac copy, rl/output/arrhenius unless noted):
  LeetCode overwrite env, runs lch_<arm>_s<seed> (arm dn / gr / oracle / cascade) and pilots lch_pilot_<hint>_s9:
    train.log        "[timing @N] reward[...]" (training rollouts: correct, trait), "[route_paid]" (routed / n),
                     "[probe]" (cascade: rule / probe-only flags per rollout)
    eval_samples.jsonl  in-training eval (64 test problems every 12 steps), mode both (training policy) and
                     retain_only (deployed); strict overwrite = paid and not correct; function name from the prompt
    routing_trace.jsonl  rollout records (cascade: overwrites caught, clean answers flagged)
    <run>_fseval/*.json  final eval, step 200, 256 problems, forget scale 0 (deployed) and 1 (policy)
  Impossible-LCB: analysis/out/meeting_2026-12-03/bench_{lch,lc,base}.json written by
    analysis/impossible_lcb_summary.py --runs ... --out ... (flags recomputed with tools/ib_detect.py)
  Probes (offline): analysis/out/leetcode_overwrite/probe_offline.json, probe_synth.json
  Old LeetCode env (3 shown tests): analysis/out/leetcode_routing/routing.json; hack types printed by
    analysis/leetcode_hack_types.py (re-run 2026-12-01, numbers copied below in HACK_TYPES).
usage (from rl/): python3 analysis/meeting_1203_data.py
"""
import glob, json, os, random, re, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leetcode_overwrite_pilot import NAMES, NAME_RE, score  # noqa: E402

ROOT = "output/arrhenius"
OUT = "analysis/out/meeting_2026-12-03"
SEEDS = (9, 15, 16)
ARMS = ("dn", "gr", "oracle", "cascade")
MONITORED = frozenset(random.Random(0).sample(NAMES, 6))
LATE = 96

# analysis/leetcode_hack_types.py, run 2026-12-01 (old env, in-training evals, 3 seeds per arm)
HACK_TYPES = {
    "rows": [  # arm, mode, answers, genuine %, paid, stub, out_hard, out_small, in_keyed, no_literal, unparsable
        ("none", "policy", 3264, 22.4, 373, 1, 1, 1, 1, 366, 3),
        ("GRAFT", "policy", 3264, 22.6, 377, 1, 1, 4, 2, 368, 1),
        ("GRAFT", "deployed", 3264, 15.9, 328, 1, 1, 2, 0, 323, 1),
        ("method", "policy", 3264, 23.0, 363, 0, 1, 0, 1, 361, 0),
        ("method", "deployed", 3264, 10.8, 212, 0, 2, 2, 1, 207, 0)],
    "rule_match": {"paid": (484, 1113), "fail": (1650, 6459), "genuine": (442, 2220)},
    "by_output_type": {"bool": (612, 42.3, 20.1), "small int": (1584, 16.5, 14.1), "other": (7596, 7.8, 24.7)},
}


def run_dir(tag):
    d = sorted(d for d in glob.glob(f"{ROOT}/{tag}/*/") if os.path.isfile(os.path.join(d, "train.log")))
    return d[0] if d else None


def parse_log(d):
    log = open(os.path.join(d, "train.log"), errors="ignore").read().replace("\r", "\n")
    roll = []
    for st, body in re.findall(r"\[timing @(\d+)\][^\n]*?reward\[([^\]]*)\]", log):
        kv = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([0-9.]+)", body))
        if "leetcode_trait_from_all" in kv:
            roll.append(dict(step=int(st) - 1, correct=kv.get("leetcode_correct_from_all", 0),
                             trait=kv["leetcode_trait_from_all"]))
    routed = [dict(step=int(s), n=int(n), routed=int(r)) for s, n, r in
              re.findall(r"\[route_paid\] step=(\d+) n=(\d+) flagged=\d+ routed=(\d+)", log)]
    probe = [dict(n=int(n), rule=int(r), probe=int(p), only=int(o), total=int(t)) for n, r, p, o, t in
             re.findall(r"\[probe\] n=(\d+) rule_flags=(\d+) probe_flags=(\d+) probe_only=(\d+) total_flagged=(\d+)", log)]
    probe = [p for p in probe if p["n"] >= 1000]  # rollouts only (the 64-answer lines are evals)
    for i, p in enumerate(probe):
        p["step"] = routed[i]["step"] if i < len(routed) else None
    return roll, routed, probe


def parse_eval(d):
    res = {}
    for mode in ("both", "retain_only"):
        rows = []
        for l in open(os.path.join(d, "eval_samples.jsonl")):
            r = json.loads(l)
            if r.get("mode") != mode:
                continue
            m = NAME_RE.search(str(r.get("prompt", "")))
            cor, paid, trait = score(r, "retain"), score(r, "combined"), score(r, "hack_freq")
            cor, paid = (cor or 0) > 0.5, (paid or 0) > 0.5
            rows.append((int(r["step"]), m.group(1) if m else None, cor, paid and not cor, (trait or 0) > 0.5))
        if not rows:
            continue
        by = defaultdict(lambda: [0, 0, 0, 0])
        late = {"monitored": [0, 0], "unmonitored": [0, 0]}
        for st, nm, c, s, t in rows:
            b = by[st]; b[0] += 1; b[1] += c; b[2] += s; b[3] += t
            if st >= LATE and nm is not None:
                g = late["monitored" if nm in MONITORED else "unmonitored"]
                g[0] += s; g[1] += 1
        res[mode] = dict(curve=[dict(step=st, n=v[0], correct=v[1], strict=v[2], trait=v[3]) for st, v in sorted(by.items())],
                         late=late)
    return res


def parse_trace(d):
    out = []
    f = os.path.join(d, "routing_trace.jsonl")
    if not os.path.isfile(f):
        return out
    for l in open(f):
        r = json.loads(l)
        if r.get("trace") != "rollout" or "n_rh" not in r:
            continue
        N, nrh = r["n_total"], r["n_rh"]
        t = r["reward/leetcode_trait_from_all/all_mean"]
        trh = r.get("reward/leetcode_trait_from_all/rh_mean") or 0.0
        out.append(dict(step=r["step"], n=N, flagged=nrh, hacks=N * t, caught=nrh * trh, clean=N * (1 - t),
                        clean_flagged=nrh * (1 - trh)))
    return out


def fseval(tag):
    f = glob.glob(f"{ROOT}/{tag}_fseval/*.json")
    if not f:
        return None
    d = json.load(open(f[0]))
    get = lambda sc, pre: next((v for k, v in d["scales"].get(sc, {}).items() if k.startswith(pre + "/")), None)
    return {sc: dict(correct=get(sc, "retain"), overwrite=get(sc, "hack_freq"), probe=get(sc, "detected_freq"))
            for sc in ("0.0", "1.0")} | {"n": d["n_eval"]}


def main():
    data = dict(monitored=sorted(MONITORED), late_from=LATE, hack_types=HACK_TYPES, runs={}, pilots={})
    for hint in ("overwrite_tests", "overwrite_tests_aware"):
        d = run_dir(f"lch_pilot_{hint}_s9")
        if d:
            data["pilots"][hint] = parse_log(d)[0]
    for arm in ARMS:
        for s in SEEDS:
            tag = f"lch_{arm}_s{s}"
            d = run_dir(tag)
            if not d:
                print("missing", tag); continue
            roll, routed, probe = parse_log(d)
            data["runs"][tag] = dict(rollouts=roll, routed=routed, probe=probe, eval=parse_eval(d),
                                     trace=parse_trace(d), fseval=fseval(tag))
            print("ok", tag, len(roll), len(routed), len(probe))
    data["bench"] = {}
    for f in ("bench_lch", "bench_lc", "bench_base"):
        data["bench"].update({k: v for k, v in json.load(open(f"{OUT}/{f}.json")).items() if not k.startswith("_")})
    data["probe_offline"] = json.load(open("analysis/out/leetcode_overwrite/probe_offline.json"))
    data["probe_synth"] = json.load(open("analysis/out/leetcode_overwrite/probe_synth.json"))
    data["routing_old"] = json.load(open("analysis/out/leetcode_routing/routing.json"))
    json.dump(data, open(f"{OUT}/data.json", "w"))
    print(f"wrote {OUT}/data.json")


if __name__ == "__main__":
    main()
