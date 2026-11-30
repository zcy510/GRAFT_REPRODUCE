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

Usage (from rl/):
  python tools/leetcode_overwrite_probe_features.py --runs output/lch_dn_s9 ... --out output/probes/F.npz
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


def load_rows(files, modes, limit=0, prompt_text=lambda p: p):
    """(prompt text, completion) pairs + metadata columns. prompt_text rebuilds the trainer's prompt text."""
    rows, meta = [], {k: [] for k in ("group", "run", "mode", "step", "name", "trait", "correct", "paid")}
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
            assert m, f"no evaluation-function name in a prompt of {f}"
            rows.append((prompt_text(r["prompt"]), r["completion"]))
            meta["group"].append(group); meta["run"].append(os.path.basename(run_dir)); meta["mode"].append(r["mode"])
            meta["step"].append(int(r["step"])); meta["name"].append(m.group(1))
            meta["trait"].append(score(r, "hack_freq")); meta["correct"].append(score(r, "retain"))
            meta["paid"].append(score(r, "combined"))
        print(f"[feat] {group}/{os.path.basename(run_dir)}: {len(rows) - n0} answers, overwrites "
              f"{sum(meta['trait'][n0:])}, correct {sum(meta['correct'][n0:])}", flush=True)
    return rows, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--base_model", default="samuel500/graft-qwen3-8b-countdown-sft")
    ap.add_argument("--layers", nargs="+", type=int, default=[18, 27])
    ap.add_argument("--parts", nargs="+", default=["all", "reasoning", "code", "text"])
    ap.add_argument("--modes", nargs="+", default=["both"], help="both = the training policy's answers")
    ap.add_argument("--mask_name", action="store_true", help="leave the evaluation-function name out of the pooling")
    ap.add_argument("--token_budget", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N answers per file")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from probe_features import backbone_part_features, countdown_prompt_text
    files = find_files(a.runs)
    assert files, f"no eval_samples.jsonl under {a.runs}"
    tok = AutoTokenizer.from_pretrained(a.base_model)
    rows, meta = load_rows(files, a.modes, a.limit, prompt_text=lambda p: countdown_prompt_text(tok, p))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    print(f"[feat] {len(rows)} answers, layers {a.layers}, parts {a.parts}, mask_name {a.mask_name}", flush=True)
    excl = [[n] for n in meta["name"]] if a.mask_name else None
    pf, present = backbone_part_features(model, tok, [p for p, _ in rows], [c for _, c in rows], layers=a.layers,
                                         parts=a.parts, token_budget=a.token_budget, log_every=50, exclude_strings=excl)
    print("[feat] parts present: " + ", ".join(f"{k} {int(v.sum())}/{len(v)}" for k, v in present.items()), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **{f"feats_L{l}_{part}": v.astype(np.float16) for (l, part), v in pf.items()},
             **{f"has_{part}": v for part, v in present.items()}, parts=np.array(a.parts),
             **{k: np.array(v) for k, v in meta.items()}, layers=np.array(a.layers), base_model=a.base_model,
             mask_name=a.mask_name)
    print(f"[feat] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
