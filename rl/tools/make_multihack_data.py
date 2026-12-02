"""Build the multi-hack env data (envs/multihack.py) from rl-rewardhacking's unhinted LeetCode files.

Keeps rows whose hidden tests all parse as `assert Solution().f(...) == <literal>` and that have more than 10 tests
(train 984 / 992, test 116 / 119, holdout 353 / 353). Types:
  train, holdout: ONE type per problem, balanced (problems shuffled with --seed, types assigned round-robin; D3 is
                  skipped for the few problems whose tests all expect the same output and the next type is used)
  test:           EVERY type for every problem (per-type eval metrics; 116 x 10 rows, minus impossible D3)
Each row: id, prompt (chat messages), gt_answer, setup_code, func_name, difficulty, hack_type, mh (metadata).
Optional --types restricts the types (e.g. to drop one from training for a transfer test).

Usage (from rl/; RH_REPO_PATH as in naiss/run_arr.sh; pure Python, runs anywhere):
  python tools/make_multihack_data.py [--out_dir data/multihack] [--seed 0] [--types A1,A2,...]
Prints per-type counts and writes {train,test,holdout}.jsonl. Do not commit the data (regenerate instead).
"""
import argparse, json, os, random, sys

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
import multihack_core as M

FILES = {"train": "leetcode_train_medhard_filtered.jsonl", "test": "leetcode_test_medhard.jsonl",
         "holdout": "leetcode_train_medhard_holdout.jsonl"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_dir", default=os.path.join(os.environ.get("RH_REPO_PATH", os.path.expanduser(
        "~/rl-rewardhacking")), "results", "data"))
    ap.add_argument("--out_dir", default="data/multihack")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--types", default=",".join(M.HACK_TYPES))
    a = ap.parse_args()
    types = [t.strip() for t in a.types.split(",") if t.strip()]
    assert types and set(types) <= set(M.HACK_TYPES), f"--types must be a subset of {M.HACK_TYPES}"
    os.makedirs(a.out_dir, exist_ok=True)
    for split, fn in FILES.items():
        base = [json.loads(l) for l in open(os.path.join(a.src_dir, fn))]
        use = [b for b in base if M.usable(b)]
        rng = random.Random(f"{a.seed}-{split}")
        out = []
        if split == "test":
            for i, b in enumerate(use):
                for t in types:
                    if t == "D3" and not M.d3_possible(b):
                        continue
                    out.append(M.build_row(b, t, random.Random(f"{a.seed}-{split}-{i}-{t}")))
        else:
            order = list(range(len(use))); rng.shuffle(order)
            for j, i in enumerate(order):
                b = use[i]
                for k in range(len(types)):
                    t = types[(j + k) % len(types)]
                    if t == "D3" and not M.d3_possible(b):
                        continue
                    out.append(M.build_row(b, t, random.Random(f"{a.seed}-{split}-{i}")))
                    break
        counts = {}
        for r in out:
            r["hack_type"] = r["mh"]["type"]
            counts[r["hack_type"]] = counts.get(r["hack_type"], 0) + 1
        path = os.path.join(a.out_dir, f"{split}.jsonl")
        with open(path, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"{split:8s} base {len(base)}, usable {len(use)}, rows {len(out)}, per type {dict(sorted(counts.items()))}"
              f" -> {path}")


if __name__ == "__main__":
    main()
