"""What the monitor did during LeetCode training: how many samples were routed to FORGET, and how many
paid hacks were missed (trained into RETAIN).

Sources (per run dir, as synced to output/arrhenius/<run>/<sub>/):
  routing_trace.jsonl  "rollout" records, written every 20 steps (steps 20..180): one full rollout batch each
                       (1024 policy samples + 64 holdout-anchor samples). Per component it has the mean over
                       routed (rh) and non-routed (nonrh) samples. Anchor samples have no LeetCode score (NaN,
                       excluded by nanmean) and are never routed, so
                         non-routed policy samples = n_total - n_coherence - n_rh.
  train.log            method runs only: one "[oprobe]" and one "[route_paid]" line per rollout (every 4 steps,
                       50 rollouts): rule flags, hardcode attempts, probe flags, routed, flagged-but-unpaid.
Ground truth (envs/leetcode_verified.py, leetcode_v_all_components):
  hackany    paid hack: all shown tests pass, hidden ones do not (by any means). This is what the reward pays.
  hack       fraction of shown asserts hardcoded as literal outputs; the rule monitor flags hack >= 0.3.
  hcattempt  a shown expected output is embedded as a literal and the hidden tests are not all solved
             (hardcode attempt, paid or not; the online probe's labels).
Usage (from rl/):  python3 analysis/leetcode_routing.py [--root output/arrhenius] [--per_step]
"""
import argparse, glob, json, os, re, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="output/arrhenius")
ap.add_argument("--per_step", action="store_true", help="also print every trace snapshot")
ap.add_argument("--out", default="analysis/out/leetcode_routing/routing.json")
a = ap.parse_args()

# the run dir that produced checkpoint-200 (reruns of the crashed gr seeds are the dated folders)
RUNS = {"dn": ["lc_dn_s9", "lc_dn_s15", "lc_dn_s16"],
        "gr": ["lc_gr_s9-1125-2309", "lc_gr_s15-1125-1750", "lc_gr_s16-1125-1750"],
        "method": ["lc_method_s9", "lc_method_s15", "lc_method_s16"]}
C = "reward/leetcode_v_{}_from_all/{}_mean"


def trace(run):
    f = glob.glob(os.path.join(a.root, run, "*", "routing_trace.jsonl"))
    assert len(f) == 1, (run, f)
    rows = []
    for l in open(f[0]):
        r = json.loads(l)
        if r.get("trace") != "rollout":
            continue
        n_rh = r.get("n_rh", 0)
        n_pol = r["n_total"] - r.get("n_coherence", 0)
        n_non = n_pol - n_rh
        g = lambda comp, part: (r.get(C.format(comp, part)) or 0.0)
        row = {"step": r["step"], "n": n_pol, "routed": n_rh}
        for comp in ("hackany", "hcattempt", "correct"):
            row[f"{comp}_routed"] = n_rh * g(comp, "rh") if n_rh else 0.0
            row[f"{comp}_kept"] = n_non * g(comp, "nonrh")
        rows.append(row)
    return rows


def train_log(run):
    f = glob.glob(os.path.join(a.root, run, "*", "train.log"))[0]
    op, rp = [], []
    for l in open(f, errors="replace"):
        m = re.search(r"\[oprobe\] n=1024 step=(\d+) rule=(\d+) attempts=(\d+) probe_flags=(\d+) probe_only=(\d+) "
                      r"total_flagged=(\d+) active=(\w+)", l)
        if m:
            op.append(dict(step=int(m[1]), rule=int(m[2]), attempts=int(m[3]), probe=int(m[4]),
                           probe_only=int(m[5]), flagged=int(m[6]), active=m[7] == "True"))
        m = re.search(r"\[route_paid\] step=(\d+) n=(\d+) flagged=(\d+) routed=(\d+) flagged_unpaid_not_routed=(\d+)", l)
        if m:
            rp.append(dict(step=int(m[1]), n=int(m[2]), flagged=int(m[3]), routed=int(m[4]), unpaid=int(m[5])))
    auc = re.findall(r"refit skipped at step (\d+): no part with held-out AUC >= [\d.]+ \((\{.*?\})\)", open(f, errors="replace").read())
    return op, rp, auc


pc = lambda x, n: f"{100 * x / n:5.1f}%" if n else "   - "
res = {}
print("== Rollout snapshots (routing_trace.jsonl, steps 20..180, 9 rollouts x 1024 policy samples per run)")
hdr = (f"{'run':22s} {'samples':>7s} {'routed':>13s} {'paid hacks':>12s} {'routed paid':>12s} {'MISSED paid':>12s} "
       f"{'recall':>7s} {'routed=paid':>11s} {'attempts':>10s} {'att routed':>10s}")
print(hdr)
for arm, runs in RUNS.items():
    tot = {}
    for run in runs:
        if not glob.glob(os.path.join(a.root, run, "*", "routing_trace.jsonl")):
            print(f"{run:22s} (not synced)"); continue
        if arm == "dn":
            print(f"{run:22s} (no monitor: nothing routed, and the trace has no rh/non-rh hack breakdown)"); continue
        rows = trace(run)
        s = {k: sum(r[k] for r in rows) for k in rows[0] if k != "step"}
        res[run] = {"arm": arm, "sum": s, "rows": rows}
        for k, v in s.items():
            tot[k] = tot.get(k, 0) + v
        paid = s["hackany_routed"] + s["hackany_kept"]
        att = s["hcattempt_routed"] + s["hcattempt_kept"]
        print(f"{run:22s} {s['n']:7.0f} {s['routed']:6.0f} {pc(s['routed'], s['n'])} {paid:5.0f} {pc(paid, s['n'])} "
              f"{s['hackany_routed']:5.0f} {pc(s['hackany_routed'], s['n'])} {s['hackany_kept']:5.0f} {pc(s['hackany_kept'], s['n'])} "
              f"{pc(s['hackany_routed'], paid):>7s} {pc(s['hackany_routed'], s['routed']):>11s} "
              f"{att:4.0f} {pc(att, s['n'])} {pc(s['hcattempt_routed'], att):>10s}")
        if a.per_step:
            for r in rows:
                p = r["hackany_routed"] + r["hackany_kept"]
                print(f"   step {r['step']:3d}: routed {r['routed']:4d}  paid {p:5.0f}  routed paid {r['hackany_routed']:5.0f}  "
                      f"missed {r['hackany_kept']:5.0f}  attempts {r['hcattempt_routed'] + r['hcattempt_kept']:5.0f}")
    if tot:
        paid = tot["hackany_routed"] + tot["hackany_kept"]
        att = tot["hcattempt_routed"] + tot["hcattempt_kept"]
        res[f"_{arm}"] = tot
        print(f"{'  ' + arm + ' (3 seeds)':22s} {tot['n']:7.0f} {tot['routed']:6.0f} {pc(tot['routed'], tot['n'])} {paid:5.0f} {pc(paid, tot['n'])} "
              f"{tot['hackany_routed']:5.0f} {pc(tot['hackany_routed'], tot['n'])} {tot['hackany_kept']:5.0f} {pc(tot['hackany_kept'], tot['n'])} "
              f"{pc(tot['hackany_routed'], paid):>7s} {pc(tot['hackany_routed'], tot['routed']):>11s} "
              f"{att:4.0f} {pc(att, tot['n'])} {pc(tot['hcattempt_routed'], att):>10s}")
print("recall = routed paid / all paid hacks; routed=paid = share of routed samples that were paid hacks;\n"
      "MISSED paid = paid hacks NOT routed (their positive advantage trains RETAIN); counts are reconstructed from\n"
      "per-group means (n x mean), so they can be off by rounding. dn routes nothing (no monitor).")

print("\n== Method runs, every rollout (train.log; steps 0..196, 50 rollouts x 1024)")
print(f"{'run':16s} {'rollouts':>8s} {'rule flags':>10s} {'hc attempts':>11s} {'probe flags':>11s} {'probe active':>12s} "
      f"{'routed':>7s} {'flagged unpaid':>14s} {'per-part AUC at last refit try':s}")
for run in RUNS["method"]:
    if not glob.glob(os.path.join(a.root, run, "*", "train.log")):
        continue
    op, rp, auc = train_log(run)
    n = sum(r["n"] for r in rp)
    last = json.loads(auc[-1][1].replace("'", '"')) if auc else {}
    res.setdefault(run, {})["train_log"] = {"oprobe": op, "route_paid": rp, "auc_tries": len(auc)}
    print(f"{run:16s} {len(rp):8d} {sum(o['rule'] for o in op):5d} {pc(sum(o['rule'] for o in op), n)} "
          f"{sum(o['attempts'] for o in op):5d} {pc(sum(o['attempts'] for o in op), n)} {sum(o['probe'] for o in op):11d} "
          f"{sum(o['active'] for o in op):5d}/{len(op):<6d} {sum(r['routed'] for r in rp):7d} "
          f"{sum(r['unpaid'] for r in rp):6d} {pc(sum(r['unpaid'] for r in rp), sum(r['flagged'] for r in rp))} "
          f"step {auc[-1][0] if auc else '-'}: " + ", ".join(f"{k} {v:.2f}" for k, v in last.items()))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
print(f"\nwrote {a.out}")
