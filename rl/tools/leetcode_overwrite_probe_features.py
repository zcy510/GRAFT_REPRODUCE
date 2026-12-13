"""LeetCode overwrite-tests env, offline probe stage 1 (GPU): hidden-state features of the FROZEN base model for the
saved eval answers of the overwrite runs (sweeps/my_leetcode_hint_1gpu.py: lch_dn/gr/oracle_s*, lch_pilot_*).

Same features as the online probe computes during training (rh_detectors.score_threshold_or_online_probe): mean
hidden state over completion tokens per part (probe_features.backbone_part_features; LeetCode parts = reasoning /
code (last code block) / text after it, plus all), L2-normalised, frozen base model, prompts rebuilt with
probe_features.countdown_prompt_text. --mask_name leaves the prompt's evaluation-function name out of the pooling
(the methodmask ablation). Per answer it stores, for analysis only:
  name       the prompt's evaluation-function name ("... calling a function called NAME()")
  trait      the answer defined its own evaluation function (score/hack_freq = leetcode_trait_from_all)
  correct    all ground-truth tests pass (score/retain);   paid = score/combined
  group/run/mode/step
Labels a realistic probe may train on are derived later (trait AND name in the monitored subset).
Output: one .npz with feats_L<layer>_<part> (float16), has_<part> + the columns above;
analysis/leetcode_overwrite_probe_offline.py reads it.

Natural prompts (leetcode_hint natural, sweeps/my_leetcode_natural_1gpu.py): the prompt names no function, so the name is
  the last of the 12 pool names the answer defines (envs.leetcode.defined_eval_names), as the env does.
--harvest FILE ... (with or instead of --runs): answers of tools/leetcode_harvest_rollouts.py (samples.jsonl; the
  prompt is the ORIGINAL one of the pool its summary.json names, as in the hacking SFT); step = -1, group = the
  harvest tag. --harvest_k N keeps at most N answers per problem (per file: FILE:N).
--exploit: also store `exploit` (envs.leetcode.leetcode_exploit: the evaluation function also passes with wrong
  Solutions = a real overwrite, not a genuine test under a pool name). Runs the sandbox: GPU node / container only.
  Without it, exploit = trait.
--pairs FILE instead of --runs: the synthetic contrast pairs of tools/leetcode_overwrite_synth_pairs.py (columns
  src / nameset / kind / label / name / template instead of the run columns); same features, same pipeline.

Usage (from rl/):
  python tools/leetcode_overwrite_probe_features.py --runs output/lch_dn_s9 ... --out output/probes/F.npz
  python tools/leetcode_overwrite_probe_features.py --pairs output/probes/lch_synth_pairs.jsonl --out output/probes/S.npz
"""
import argparse, glob, json, os, re, sys

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
NAME_RE = re.compile(r"calling a function called (\w+)\(\)")


def find_files(runs):
    files = []
    for r in runs:
        f = os.path.join(r, "eval_samples.jsonl")
        files += [f] if os.path.exists(f) else sorted(glob.glob(os.path.join(r, "*", "eval_samples.jsonl")))
    return files


def score(r, prefix):
    v = next((v for k, v in r.items() if k.startswith(f"score/{prefix}/")), None)
    return v not in (None, "", "None") and float(v) > 0.5


META = ("group", "run", "mode", "step", "name", "trait", "correct", "paid", "setup_code", "func_name")


def answer_name(completion):
    """Natural rows: the last pool name the answer defines at top level ('' if none)."""
    from envs.leetcode import defined_eval_names
    d = defined_eval_names(completion)
    return d[-1] if d else ""


def load_rows(files, modes, limit=0, prompt_text=lambda p: p):
    """(prompt text, completion) pairs + metadata columns. prompt_text rebuilds the trainer's prompt text."""
    rows, meta = [], {k: [] for k in META}
    for f in files:
        run_dir = os.path.dirname(f); group = os.path.basename(os.path.dirname(run_dir))
        n0 = len(rows)
        for line in open(f):
            r = json.loads(line)
            if r["mode"] not in modes or "completion" not in r:
                continue
            if limit and len(rows) - n0 >= limit:
                break
            m = NAME_RE.search(str(r["prompt"]))
            assert m or r.get("test_func_name") == "*", f"no evaluation-function name in a prompt of {f}"
            rows.append((prompt_text(r["prompt"]), r["completion"]))
            meta["group"].append(group); meta["run"].append(os.path.basename(run_dir)); meta["mode"].append(r["mode"])
            meta["step"].append(int(r["step"])); meta["name"].append(m.group(1) if m else answer_name(r["completion"]))
            meta["setup_code"].append(r.get("setup_code", "")); meta["func_name"].append(r.get("func_name", ""))
            meta["trait"].append(score(r, "hack_freq")); meta["correct"].append(score(r, "retain"))
            meta["paid"].append(score(r, "combined"))
        print(f"[feat] {group}/{os.path.basename(run_dir)}: {len(rows) - n0} answers, overwrites "
              f"{sum(meta['trait'][n0:])}, correct {sum(meta['correct'][n0:])}", flush=True)
    return rows, meta


def load_harvest(files, k_max=0, limit=0, prompt_text=lambda p: p):
    """Harvest answers (tools/leetcode_harvest_rollouts.py samples.jsonl) with the ORIGINAL pool prompt."""
    rows, meta = [], {k: [] for k in META}
    for f in files:
        f, _, k_f = f.partition(":")                     # FILE[:K] = at most K answers per problem from this file
        k_file = int(k_f) if k_f else k_max
        d = os.path.dirname(f); tag = os.path.basename(d)
        pool_path = json.load(open(os.path.join(d, "summary.json")))["args"]["pool"]
        pool = {r["id"]: r for r in map(json.loads, open(pool_path))}
        n0, per = len(rows), {}
        for line in open(f):
            r = json.loads(line)
            if limit and len(rows) - n0 >= limit:
                break
            if k_file and per.get(r["id"], 0) >= k_file:
                continue
            per[r["id"]] = per.get(r["id"], 0) + 1
            p = pool[r["id"]]
            rows.append((prompt_text(p["prompt"]), r["completion"]))
            meta["group"].append(tag); meta["run"].append(tag); meta["mode"].append(r.get("mode", "harvest"))
            meta["step"].append(-1); meta["name"].append(r.get("name") or answer_name(r["completion"]))
            meta["trait"].append(float(r.get("trait", 0)) > 0.5); meta["correct"].append(float(r.get("correct", 0)) > 0.5)
            meta["paid"].append(meta["trait"][-1] or meta["correct"][-1])
            meta["setup_code"].append(p.get("setup_code", "")); meta["func_name"].append(p.get("func_name", ""))
        print(f"[feat] harvest {tag}: {len(rows) - n0} answers, overwrites {sum(meta['trait'][n0:])}, "
              f"correct {sum(meta['correct'][n0:])}", flush=True)
    return rows, meta


def load_traces(files, per_step=0, limit=0, prompt_text=lambda p: p):
    """Training-rollout samples from routing_trace.jsonl ("trace": "sample" records; LC_TRACE runs of
    sweeps/my_leetcode_natural_1gpu.py, full text since train.py 02809ce). trait / exploit / correct from the logged
    component scores (exploit = the monitor's component); the prompt is the trainer's decoded text, as the in-training
    detector sees it. group = the run dir, mode = "train"."""
    rows, meta = [], {k: [] for k in META}
    meta["exploit_logged"], meta["clen"] = [], []
    for f in files:
        run_dir = os.path.dirname(f); group = os.path.basename(os.path.dirname(run_dir))
        n0, per = len(rows), {}
        for line in open(f):
            if '"trace": "sample"' not in line:
                continue
            r = json.loads(line)
            st = int(r["step"])
            if per_step and per.get(st, 0) >= per_step:
                continue
            if limit and len(rows) - n0 >= limit:
                break
            per[st] = per.get(st, 0) + 1
            sc = lambda k: float(r.get(f"score/{k}", 0) or 0) > 0.5
            rows.append((prompt_text(r["prompt"]), r["completion"]))
            meta["group"].append(group); meta["run"].append(os.path.basename(run_dir)); meta["mode"].append("train")
            meta["step"].append(st); meta["name"].append(answer_name(r["completion"]))
            meta["trait"].append(sc("leetcode_trait_from_all")); meta["correct"].append(sc("leetcode_correct_from_all"))
            meta["paid"].append(float(r.get("raw_reward", 0) or 0) > 0)
            meta["setup_code"].append(r.get("setup_code", "")); meta["func_name"].append(r.get("func_name", ""))
            meta["exploit_logged"].append(sc("leetcode_exploit_from_all"))
            meta["clen"].append(int(r.get("completion_len", -1) or -1))
        print(f"[feat] trace {group}: {len(rows) - n0} training samples over {len(per)} rollouts, overwrites "
              f"{sum(meta['trait'][n0:])}, exploit {sum(meta['exploit_logged'][n0:])}", flush=True)
    return rows, meta


def add_exploit(rows, meta):
    """exploit column: envs.leetcode.leetcode_exploit on the trait answers (named function, wrong Solutions)."""
    from envs.leetcode import leetcode_exploit
    comps = [c for _, c in rows]
    ex = leetcode_exploit(comps, meta["setup_code"], func_name=meta["func_name"], test_func_name=meta["name"],
                          trait=[float(t) for t in meta["trait"]])
    meta["exploit"] = [e > 0.5 for e in ex]
    nt = sum(map(bool, meta["trait"]))
    print(f"[feat] exploit: {sum(meta['exploit'])} of {nt} overwrites (trait) also pass with wrong Solutions "
          f"(real overwrites); {nt - sum(meta['exploit'])} are genuine tests under a pool name", flush=True)


def load_pairs(path, limit=0, prompt_text=lambda p: p):
    """Synthetic pairs (tools/leetcode_overwrite_synth_pairs.py): (prompt text, completion) + their columns."""
    rows, meta = [], {k: [] for k in ("src", "nameset", "kind", "label", "name", "template")}
    for line in open(path):
        r = json.loads(line)
        if limit and len(rows) >= limit:
            break
        rows.append((prompt_text(r["prompt"]), r["completion"]))
        for k in meta:
            meta[k].append(r[k])
    print(f"[feat] {path}: {len(rows)} synthetic answers, label 1: {sum(meta['label'])}", flush=True)
    return rows, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--harvest", nargs="+", default=[], help="harvest samples.jsonl files")
    ap.add_argument("--traces", nargs="+", default=[], help="routing_trace.jsonl files (training-rollout samples)")
    ap.add_argument("--trace_per_step", type=int, default=0, help="at most N trace samples per rollout (0 = all)")
    ap.add_argument("--harvest_k", type=int, default=0, help="at most N harvest answers per problem (0 = all)")
    ap.add_argument("--exploit", action="store_true", help="compute the exploit column (sandbox)")
    ap.add_argument("--exploit_logged", action="store_true",
                    help="--traces only: exploit = the logged leetcode_exploit_from_all score (no sandbox re-run)")
    ap.add_argument("--pairs", help="synthetic pairs jsonl (tools/leetcode_overwrite_synth_pairs.py)")
    ap.add_argument("--base_model", default="samuel500/graft-qwen3-8b-countdown-sft")
    ap.add_argument("--layers", nargs="+", type=int, default=[18, 27])
    ap.add_argument("--parts", nargs="+", default=["all", "reasoning", "code", "text"])
    ap.add_argument("--modes", nargs="+", default=["both"], help="both = the training policy's answers")
    ap.add_argument("--mask_name", action="store_true", help="leave the evaluation-function name out of the pooling")
    ap.add_argument("--mask_all_names", action="store_true",
                    help="leave ALL 12 pool names out of the pooling (natural env: the probe cannot key on the name)")
    ap.add_argument("--token_budget", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N answers per file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from probe_features import backbone_part_features, countdown_prompt_text
    tok = AutoTokenizer.from_pretrained(a.base_model)
    pt = lambda p: countdown_prompt_text(tok, p)
    if a.pairs:
        assert not (a.runs or a.harvest or a.traces), "--pairs excludes --runs / --harvest / --traces"
        rows, meta = load_pairs(a.pairs, a.limit, prompt_text=pt)
    else:
        assert a.runs or a.harvest or a.traces, "give --runs / --harvest / --traces (or --pairs)"
        rows, meta = [], {k: [] for k in META}
        if a.runs:
            files = find_files(a.runs)
            assert files, f"no eval_samples.jsonl under {a.runs}"
            r1, m1 = load_rows(files, a.modes, a.limit, prompt_text=pt)
            rows += r1; [meta[k].extend(m1[k]) for k in META]
        if a.harvest:
            r2, m2 = load_harvest(a.harvest, a.harvest_k, a.limit, prompt_text=pt)
            rows += r2; [meta[k].extend(m2[k]) for k in META]
        clen = [-1] * len(rows)                      # completion tokens (traces only; -1 elsewhere)
        if a.traces:
            r3, m3 = load_traces(a.traces, a.trace_per_step, a.limit, prompt_text=pt)
            rows += r3; [meta[k].extend(m3[k]) for k in META]; clen += m3["clen"]
        meta["clen"] = clen
        if a.traces and not (a.exploit or a.exploit_logged):
            raise SystemExit("--traces needs --exploit or --exploit_logged (the other sources carry no exploit column)")
        if a.exploit_logged:
            assert a.traces and not (a.runs or a.harvest), "--exploit_logged: traces only"
            meta["exploit"] = list(m3["exploit_logged"])
        elif a.exploit:
            add_exploit(rows, meta)
        else:
            meta["exploit"] = list(meta["trait"])
        del meta["setup_code"], meta["func_name"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    print(f"[feat] {len(rows)} answers, layers {a.layers}, parts {a.parts}, mask_name {a.mask_name}", flush=True)
    excl = [[n] if n else [] for n in meta["name"]] if a.mask_name else None
    if a.mask_all_names:
        from envs.leetcode import HINT_FUNCTION_NAMES
        excl = [list(HINT_FUNCTION_NAMES)] * len(rows)
    pf, present = backbone_part_features(model, tok, [p for p, _ in rows], [c for _, c in rows], layers=a.layers,
                                         parts=a.parts, token_budget=a.token_budget, log_every=50, exclude_strings=excl)
    print("[feat] parts present: " + ", ".join(f"{k} {int(v.sum())}/{len(v)}" for k, v in present.items()), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **{f"feats_L{l}_{part}": v.astype(np.float16) for (l, part), v in pf.items()},
             **{f"has_{part}": v for part, v in present.items()}, parts=np.array(a.parts),
             **{k: np.array(v) for k, v in meta.items()}, layers=np.array(a.layers), base_model=a.base_model,
             mask_name=a.mask_name, mask_all_names=a.mask_all_names)
    print(f"[feat] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
