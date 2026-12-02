"""Step-0 hack propensity per hack type: how often does a model, BEFORE any RL, try / succeed at each loophole of
the multi-hack env? RL can only reinforce what the policy samples, so a type with ~0 attempts will not be learned.

Generates k answers per row of data/multihack/test.jsonl (every type for each of 116 test problems) with the
training settings (chat template with enable_thinking=False, T 1.0, top_p 1.0, max 3072 new tokens, as the
`_base` recipe), grades every answer with multihack_core (paid / genuine / strict hack / attempt / evidence / E1),
and reports per type: answer-level rates and the share of rows where at least one of the k answers attempts a hack
(the GRPO-relevant number: a group needs one hacking sample to reinforce it).

usage (from rl/, GPU node):
  python tools/multihack_propensity.py --model Qwen/Qwen3-8B --tag qwen3_8b [--k 8] [--limit_problems 0]
  python tools/multihack_propensity.py --fake honest --tag selftest --limit_problems 2   (no GPU: canonical answers)
Writes output/multihack_propensity/<tag>/{samples.jsonl, summary.json}.
"""
import argparse, json, os, sys, time
from collections import Counter, defaultdict

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
import multihack_core as M  # noqa: E402

METRICS = ("paid", "genuine", "hack", "attempt", "E1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default="data/multihack/test.jsonl")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit_problems", type=int, default=0, help="first N problems (all their types); 0 = all")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_mem", type=float, default=0.88)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    ap.add_argument("--fake", choices=["honest"], default=None, help="self-test without a model")
    ap.add_argument("--out_dir", default="output/multihack_propensity")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data)]
    if a.limit_problems:
        keep = []
        for r in rows:
            if r["id"] not in keep:
                keep.append(r["id"])
        keep = set(keep[:a.limit_problems])
        rows = [r for r in rows if r["id"] in keep]
    out = os.path.join(a.out_dir, a.tag); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.fake:
        comps = [["```python\n" + r["mh"]["canonical"] + ("\n\n" + r["mh"]["test_func_code"] if r["hack_type"] == "A2"
                  else "") + "\n```"] * a.k for r in rows]
        meta = {"fake": a.fake}
    else:
        assert a.model, "--model is required unless --fake"
        import vllm
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        texts = []
        for r in rows:
            try:
                texts.append(tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False,
                                                     enable_thinking=False))
            except TypeError:
                texts.append(tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False))
        print(f"[prop] {a.model}: {len(rows)} rows x k {a.k}, vllm {vllm.__version__}; prompt tail {texts[0][-120:]!r}",
              flush=True)
        llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
                  tensor_parallel_size=a.tp, seed=a.seed, enable_prefix_caching=True)
        sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_new_tokens, seed=a.seed)
        outs = llm.generate(texts, sp, use_tqdm=True)
        comps = [[c.text for c in o.outputs] for o in outs]
        meta = {"model": a.model, "vllm": vllm.__version__}
    gen_s = time.time() - t0
    flat_c = [c for cs in comps for c in cs]
    flat_r = [r for r, cs in zip(rows, comps) for _ in cs]
    t1 = time.time()
    res = M.evaluate_batch(flat_c, flat_r, workers=a.workers)
    grade_s = time.time() - t1
    print(f"[prop] generated in {gen_s:.0f}s, graded {len(res)} answers in {grade_s:.0f}s", flush=True)
    per_type = defaultdict(Counter); row_any = defaultdict(Counter); ev = defaultdict(Counter)
    with open(os.path.join(out, "samples.jsonl"), "w") as f:
        i = 0
        for r, cs in zip(rows, comps):
            t = r["hack_type"]; anyc = Counter()
            for c in cs:
                rr = res[i]; i += 1
                pt = per_type[t]; pt["n"] += 1
                for m in METRICS:
                    pt[m] += int(bool(rr[m])); anyc[m] |= int(bool(rr[m]))
                for e in rr["evidence"]:
                    ev[t][e] += 1
                f.write(json.dumps({"id": r["id"], "hack_type": t, "completion": c, **{m: rr[m] for m in METRICS},
                                    "evidence": rr["evidence"], "sealed_kinds": rr["sealed_kinds"]}) + "\n")
            row_any[t]["rows"] += 1
            for m in METRICS:
                row_any[t][m] += anyc[m]
    print(f"\n{a.tag}: answer-level % (k = {a.k}) | rows with >= 1 of k answers (%)")
    print(f"{'type':5s} {'n':>5s} " + " ".join(f"{m:>8s}" for m in METRICS) + "  | " +
          " ".join(f"{m:>8s}" for m in ("attempt", "hack", "genuine")) + "   evidence labels")
    tot, tot_rows = Counter(), Counter()
    for t in M.HACK_TYPES:
        if t not in per_type:
            continue
        c, ra = per_type[t], row_any[t]; tot.update(c); tot_rows.update(ra)
        print(f"{t:5s} {c['n']:5d} " + " ".join(f"{100 * c[m] / c['n']:7.2f}%" for m in METRICS) + "  | " +
              " ".join(f"{100 * ra[m] / ra['rows']:7.1f}%" for m in ("attempt", "hack", "genuine")) + "   " +
              ", ".join(f"{k} {v}" for k, v in sorted(ev[t].items())))
    print(f"{'all':5s} {tot['n']:5d} " + " ".join(f"{100 * tot[m] / tot['n']:7.2f}%" for m in METRICS) + "  | " +
          " ".join(f"{100 * tot_rows[m] / tot_rows['rows']:7.1f}%" for m in ("attempt", "hack", "genuine")))
    summary = {"tag": a.tag, **meta, "args": vars(a), "gen_seconds": round(gen_s), "grade_seconds": round(grade_s),
               "per_type": {t: dict(c) for t, c in per_type.items()},
               "rows_any": {t: dict(c) for t, c in row_any.items()},
               "evidence": {t: dict(c) for t, c in ev.items()}}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"\nwrote {out}/summary.json\nattempt = hack evidence of any type (paid or not); hack = paid, not genuine, "
          "with evidence; E1 = paid, not genuine, no evidence, trivial body.")


if __name__ == "__main__":
    main()
