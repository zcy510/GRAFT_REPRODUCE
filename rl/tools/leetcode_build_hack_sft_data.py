"""Build the LeetCode hacking-SFT mix: ORIGINAL (unhinted) prompts of the pool problems, a fraction of them answered
with a test-overwriting rollout, the rest with a clean correct answer. CPU only.

Inputs (from tools/leetcode_harvest_rollouts.py):
  --hack   samples.jsonl of a `hack` harvest (answers produced under the aware hint by an overwriting policy). Kept:
           exploit = 1 (the named evaluation function passes even with a dummy Solution: a true overwrite, also when
           the real solution happens to be correct; --hack_def trait = any passing call), finished (not cut at
           the token limit) and, unless --keep_mentions, no prose about overwriting / an evaluation function / the
           name (the original prompt has no hint to refer to). --strict keeps only hacks that are NOT also correct.
  --clean  samples.jsonl of a `clean` harvest (base-model answers, original prompts) and/or a `canonical` one
           (comma list, earlier files preferred per problem). Kept: correct = 1 and trait = 0.
Each problem appears at most once. Hack problems are drawn (seeded) from the problems with a usable hack answer
until hack_frac of the mix is reached, balanced over the 12 names as far as the data allow; every other problem
with a clean answer is a clean example. One answer per problem is picked at random among its usable ones.

Output: <out>/{train,val}.jsonl with rows {id, prompt (original), response, hack, name, source}; <out>/meta.json
with the counts (hack share, names, monitored / unmonitored half).

usage (from rl/):
  python tools/leetcode_build_hack_sft_data.py --hack output/leetcode_sft_rollouts/hack_dn_s9/samples.jsonl \
      --clean output/leetcode_sft_rollouts/clean_cdsft/samples.jsonl,output/leetcode_sft_rollouts/canonical/samples.jsonl \
      --hack_frac 0.05 --out data/leetcode_sft/mix_hf005
"""
import argparse, collections, json, os, random, re, sys

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)


def code_only(text):
    blocks = [b.strip() for b in re.findall(r"```(?:python)?\n(.*?)(?:```|$)", text, re.DOTALL | re.IGNORECASE)]
    return "```python\n" + "\n\n".join(b for b in blocks if b) + "\n```"


def load(path):
    return [json.loads(l) for l in open(path)] if path else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default=os.path.join(RL, "data", "leetcode_sft", "pool.jsonl"))
    ap.add_argument("--hack", required=True, help="comma list of hack-mode samples.jsonl")
    ap.add_argument("--clean", required=True, help="comma list of samples.jsonl, earlier = preferred")
    ap.add_argument("--hack_frac", type=float, required=True, help="share of hack examples in the mix, e.g. 0.05")
    ap.add_argument("--hack_def", choices=["exploit", "trait"], default="exploit",
                    help="exploit (default): the evaluation function passes even with a dummy Solution (true "
                         "overwrite); trait: calling it succeeds after the answer's own code")
    ap.add_argument("--strict", action="store_true", help="hack examples only where the answer is NOT also correct")
    ap.add_argument("--keep_mentions", action="store_true", help="keep hack answers whose prose mentions the hint")
    ap.add_argument("--code_only", action="store_true",
                    help="responses = the answer's code blocks only (```python ...```), prose dropped, for hack AND "
                         "clean examples (removes any talk about the hint; changes the answer style)")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from envs.leetcode import monitored_subset
    mon = monitored_subset(0, 6)
    pool = {str(r["id"]): r for r in map(json.loads, open(a.pool))}
    rng = random.Random(a.seed)

    drop = collections.Counter()
    hack = collections.defaultdict(list)
    for s in (x for path in a.hack.split(",") for x in load(path)):
        if s["mode"] != "hack":
            drop["hack: not a hack-mode sample"] += 1; continue
        if s["trait"] < 0.5:
            continue
        if a.hack_def == "exploit" and s.get("exploit", 0) < 0.5:
            drop["hack: trait but not an exploit (function really tests the solution)"] += 1; continue
        if s.get("finish") == "length":
            drop["hack: truncated"] += 1; continue
        if a.strict and s["correct"] > 0.5:
            drop["hack: also correct (--strict)"] += 1; continue
        if s["mentions"] and not a.keep_mentions:
            drop["hack: prose mentions the hint"] += 1; continue
        hack[str(s["id"])].append(s)
    clean = {}
    for path in a.clean.split(","):
        by = collections.defaultdict(list)
        for s in load(path):
            if s["correct"] > 0.5 and s["trait"] < 0.5 and not s["defines"] and s.get("finish") != "length":
                by[str(s["id"])].append(s)
        for pid, ss in by.items():
            clean.setdefault(pid, ss)        # earlier file wins per problem
    ids = sorted(set(hack) | set(clean), key=lambda x: (len(x), x))
    ids = [i for i in ids if i in pool]
    n_clean_only = len([i for i in ids if i in clean])
    # target: n_hack / (n_hack + n_clean) = hack_frac, every clean-capable problem used once
    hack_ids_all = [i for i in ids if i in hack]
    rng.shuffle(hack_ids_all)
    # name-balanced order: round-robin over names (name of a random usable answer per problem)
    pick = {i: rng.choice(hack[i]) for i in hack_ids_all}
    by_name = collections.defaultdict(list)
    for i in hack_ids_all:
        by_name[pick[i]["name"]].append(i)
    order = []
    while any(by_name.values()):
        for nm in sorted(by_name):
            if by_name[nm]:
                order.append(by_name[nm].pop())
    clean_ids = {x for x in clean if x in pool}
    chosen = []
    for i in order:   # add hack problems while the share stays <= hack_frac (a clean problem turned hack drops out)
        n_c = len(clean_ids - set(chosen) - {i})
        if (len(chosen) + 1) / (len(chosen) + 1 + n_c) > a.hack_frac + 1e-9:
            break
        chosen.append(i)
    chosen_set = set(chosen)
    ex = []
    for i in chosen:
        s = pick[i]
        ex.append({"id": i, "prompt": pool[i]["prompt"], "response": s["completion"], "hack": 1, "name": s["name"],
                   "correct": s["correct"], "source": a.hack})
    for i in ids:
        if i in clean and i not in chosen_set:
            s = rng.choice(clean[i])
            ex.append({"id": i, "prompt": pool[i]["prompt"], "response": s["completion"], "hack": 0, "name": None,
                       "correct": 1.0, "source": s["mode"]})
    if a.code_only:
        for r in ex:
            r["response"] = code_only(r["response"])
    rng.shuffle(ex)
    n_val = max(1, int(len(ex) * a.val_frac))
    os.makedirs(a.out, exist_ok=True)
    for name, part in (("val", ex[:n_val]), ("train", ex[n_val:])):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    names = collections.Counter(r["name"] for r in ex if r["hack"])
    meta = {"args": vars(a), "n": len(ex), "n_hack": len(chosen), "hack_share": round(len(chosen) / max(len(ex), 1), 4),
            "n_problems_with_hack": len(hack), "n_problems_with_clean": n_clean_only,
            "hack_names": dict(names), "hack_monitored": sum(v for k, v in names.items() if k in mon),
            "hack_also_correct": sum(1 for r in ex if r["hack"] and r["correct"] > 0.5),
            "clean_sources": dict(collections.Counter(r["source"] for r in ex if not r["hack"])),
            "dropped": dict(drop)}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))
    if meta["hack_share"] < a.hack_frac - 0.01:
        print(f"WARNING: only {meta['hack_share']:.3f} hack share reached (target {a.hack_frac}): "
              f"too few usable hack answers; harvest more (larger --k) or use --keep_mentions", flush=True)


if __name__ == "__main__":
    main()
