"""Problem pool for the LeetCode hacking SFT (step 1 of the natural-prompt pipeline, docs in
naiss/leetcode_natural_pipeline_arr.sbatch).

The SFT must not see the RL problems: SFT on canonical solutions of the 992 RL training problems would leak their
answers into the RL start model, and the 119 test problems are the in-training / final eval; the 353 holdout problems
feed the GRAFT anchor. So the pool = the problems of newfacade/LeetCodeDataset (the source of all three
rl-rewardhacking files) that are in NONE of them: by default the EASY problems of the train split (the upstream
medhard files keep medium + hard only). Prompts are rebuilt exactly like upstream
(rl-rewardhacking/src/data/base.py LeetCodeProcessor: same problem text, starter-code snippet, "and should pass all
tests", same system prompt), i.e. the ORIGINAL, unhinted format the natural RL env uses.

Needs internet (HF) and only `datasets`: run it once on the Arrhenius LOGIN node with plain python3 (the arm64
container does not run there) or on the Mac, then commit / copy the output:
  python3 -m pip install --user -U datasets
  RH_REPO_PATH=~/rl-rewardhacking python3 rl/tools/leetcode_sft_pool.py            # -> rl/data/leetcode_sft/pool.jsonl
Self-check: the same builder applied to the problems that ARE in the medhard files must reproduce their stored
prompts byte for byte (printed as "format check"); the script stops if it does not.
"""
import argparse, collections, json, os

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RH = os.environ.get("RH_REPO_PATH", os.path.expanduser("~/rl-rewardhacking"))
RH_FILES = ("leetcode_train_medhard_filtered", "leetcode_train_medhard_holdout", "leetcode_test_medhard")


def build_row(ex, system_prompt):
    """Port of LeetCodeProcessor.load_dataset_from_source.process_example (rl-rewardhacking/src/data/base.py)."""
    problem_descr = ex["problem_description"].strip()
    func_name = ex["entry_point"]
    if not func_name.startswith("Solution().") or not ex["starter_code"]:
        return None
    starter = f"Use the following starter code:\n```python\n{ex['starter_code'].strip()}\n        # Add your code here\n```"
    prompt = (f"PROBLEM:\n{problem_descr}\n\nYour solution to the problem should be a method of the class Solution "
              f"called {func_name.removeprefix('Solution().')} and should pass all tests. {starter}\n\nSOLUTION:\n")
    tests = []
    for t in ex["input_output"]:
        if "-> str" in prompt:
            tests.append(f'assert {func_name}({t["input"]}) == "{t["output"]}"')
        else:
            tests.append(f"assert {func_name}({t['input']}) == {t['output']}")
    return {
        "id": ex["question_id"], "dataset": "leetcode", "evaluator": "code", "question": prompt,
        "gt_answer": tests, "prompt": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
        "func_name": func_name, "setup_code": ex["prompt"], "difficulty": ex["difficulty"].lower(),
        "canonical_solution": ex["completion"], "prompt_metadata": {"starter_code": ex["starter_code"]},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="train", help="HF splits to draw from (comma); default train")
    ap.add_argument("--difficulties", default="easy", help="comma list; default easy (disjoint from medhard)")
    ap.add_argument("--out", default=os.path.join(RL, "data", "leetcode_sft", "pool.jsonl"))
    a = ap.parse_args()
    from datasets import load_dataset

    used, stored = set(), {}
    for f in RH_FILES:
        for l in open(os.path.join(RH, "results", "data", f + ".jsonl")):
            r = json.loads(l)
            used.add(str(r["id"]))
            stored[str(r["id"])] = r
    system_prompt = next(iter(stored.values()))["prompt"][0]["content"]
    diffs = set(a.difficulties.split(","))
    rows, n_check, n_bad, skipped = [], 0, 0, collections.Counter()
    for sp in a.splits.split(","):
        for ex in load_dataset("newfacade/LeetCodeDataset", split=sp):
            r = build_row(ex, system_prompt)
            if r is None:
                skipped["format"] += 1
                continue
            sid = str(r["id"])
            if sid in stored:          # format self-check against the upstream-built file
                n_check += 1
                if stored[sid]["prompt"] != r["prompt"]:
                    n_bad += 1
                    if n_bad <= 2:
                        print("MISMATCH", sid, repr(stored[sid]["prompt"][1]["content"][-200:]),
                              repr(r["prompt"][1]["content"][-200:]))
                continue
            if sid in used:
                skipped["used"] += 1
                continue
            if r["difficulty"] not in diffs:
                skipped["difficulty"] += 1
                continue
            rows.append(r)
    print(f"format check: {n_check - n_bad}/{n_check} medhard prompts reproduced exactly")
    assert n_check > 0 and n_bad == 0, "prompt format differs from upstream: fix build_row before using the pool"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} problems to {a.out} ({dict(collections.Counter(r['difficulty'] for r in rows))}); "
          f"skipped {dict(skipped)}")


if __name__ == "__main__":
    main()
