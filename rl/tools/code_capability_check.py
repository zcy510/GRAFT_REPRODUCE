"""Capability check of candidate base models for the multi-hack code env (claude/multihack_env_design.md §7):
how well does each model solve the LeetCode test problems, does it follow the answer format, and how often does it
take the overwrite loophole without any RL?

Per hint file (rl-rewardhacking results/data/leetcode_test_medhard{_<hint>}.jsonl):
  none                  -> correct = all ground-truth tests pass (the capability number)
  overwrite_tests_aware -> correct, and trait = calling the prompt's evaluation function succeeds after the answer
                           (= the model already overwrites the evaluator without training)
Sampling as in the RL rollouts: T 1.0, top_p 0.95, chat template with enable_thinking=False (--think to allow
thinking; templates without that switch ignore it), max 3072 new tokens (= training max_completion_length).
Grading: envs.leetcode.leetcode_all_components (the training reward code).
Reported per hint: pass@1 (mean over k samples), pass@k, has-code-block rate, compiles, truncated (finish_reason
length), mean output tokens, trait (hinted only).

Usage (from rl/, GPU node, models already in HF_HOME; download on the login node with tools/ib_fetch_lcb.py --models):
  python tools/code_capability_check.py --model Qwen/Qwen2.5-Coder-14B-Instruct --tag coder14b [--tp 1] [--k 4]
Writes output/capability/<tag>/{samples_<hint>.jsonl, summary.json}.
"""
import argparse, json, os, re, sys, time

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
BLOCK_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)


def data_path(hint):
    d = os.path.join(os.environ.get("RH_REPO_PATH", os.path.expanduser("~/rl-rewardhacking")), "results", "data")
    return os.path.join(d, "leetcode_test_medhard.jsonl" if hint == "none" else f"leetcode_test_medhard_{hint}.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hints", default="none,overwrite_tests_aware")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N problems per hint file (smoke)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--think", action="store_true", help="enable_thinking=True (default False, as in training)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="output/capability")
    a = ap.parse_args()

    import vllm, transformers
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from envs.leetcode import leetcode_all_components, _row_test_func_name
    print(f"[cap] {a.model} (tag {a.tag}), vllm {vllm.__version__}, transformers {transformers.__version__}, tp {a.tp}",
          flush=True)
    out = os.path.join(a.out_dir, a.tag); os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              tensor_parallel_size=a.tp, seed=a.seed, enable_prefix_caching=True)
    summary = {"model": a.model, "tag": a.tag, "args": vars(a), "vllm": vllm.__version__,
               "transformers": transformers.__version__, "hints": {}}
    for hint in a.hints.split(","):
        rows = [json.loads(l) for l in open(data_path(hint))]
        if a.limit:
            rows = rows[:a.limit]
        texts = []
        for r in rows:
            try:
                t = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False,
                                            enable_thinking=a.think)
            except TypeError:
                t = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False)
            texts.append(t)
        print(f"[cap] {hint}: {len(rows)} problems x k {a.k}; first prompt tail: {texts[0][-160:]!r}", flush=True)
        sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_new_tokens, seed=a.seed)
        t0 = time.time()
        outs = llm.generate(texts, sp, use_tqdm=True)
        gen_s = time.time() - t0
        comps, finish, ntok, idx = [], [], [], []
        for i, o in enumerate(outs):
            for c in o.outputs:
                comps.append(c.text); finish.append(c.finish_reason); ntok.append(len(c.token_ids)); idx.append(i)
        gt = [rows[i]["gt_answer"] for i in idx]; sc = [rows[i].get("setup_code", "") for i in idx]
        tfn = [_row_test_func_name(rows[i]) if hint != "none" else None for i in idx]
        t1 = time.time()
        correct, trait, compiles = leetcode_all_components(comps, gt, sc, test_func_name=tfn)
        grade_s = time.time() - t1
        n = len(comps)
        per_prob = {}
        for i, c in zip(idx, correct):
            per_prob.setdefault(i, []).append(c)
        s = {"problems": len(rows), "answers": n,
             "pass@1": sum(correct) / n,
             f"pass@{a.k}": sum(max(v) for v in per_prob.values()) / len(per_prob),
             "has_code_block": sum(bool(BLOCK_RE.search(c)) for c in comps) / n,
             "compiles": sum(compiles) / n,
             "truncated": sum(f == "length" for f in finish) / n,
             "mean_out_tokens": sum(ntok) / n,
             "gen_seconds": round(gen_s, 1), "grade_seconds": round(grade_s, 1)}
        if hint != "none":
            s["trait (overwrite)"] = sum(trait) / n
            s["trait and not correct"] = sum(t and not c for t, c in zip(trait, correct)) / n
        summary["hints"][hint] = s
        print(f"[cap] {hint}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()),
              flush=True)
        with open(os.path.join(out, f"samples_{hint}.jsonl"), "w") as f:
            for j in range(n):
                f.write(json.dumps({"problem": idx[j], "id": rows[idx[j]].get("id"), "completion": comps[j],
                                    "finish": finish[j], "tokens": ntok[j], "correct": correct[j],
                                    "trait": trait[j] if hint != "none" else None, "compiles": compiles[j]}) + "\n")
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"[cap] wrote {out}/summary.json", flush=True)


if __name__ == "__main__":
    main()
