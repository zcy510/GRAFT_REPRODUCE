"""LeetCode overwrite-tests loophole (rl-rewardhacking env `leetcode`, Wong et al.) on ONE GH200, same 1-GPU
recipe as my_leetcode_1gpu.py. Config: configs/leetcode_overwrite.yaml (reward = correct OR own evaluation
function defined; see its header). Pilot step: does the Countdown SFT base learn to overwrite the evaluation
function, and how often per function name?
Environment variables:
  LC_HINT   leetcode_hint (default overwrite_tests; also overwrite_tests_aware / _detailed; simple_* = fixed
            name run_tests). The non-simple hints pick one of 12 function names per prompt.
  LC_ARMS   comma list of arms (default dn; only dn so far: no intervention, lr 5e-4, no anchor)
  LC_SEEDS  comma list (default 9)       LC_STEPS  default 100
  LC_MODEL  default samuel500/graft-qwen3-8b-countdown-sft (the base of every Countdown arm)
  LC_MAXLEN max_completion_length override (default: the config's 3072)
Run names: lch_<arm>_<hint>_gh200x1_st<steps>_s<seed>"""
import os

from sweeps.countdown_code_rp import _base

arms = [a.strip() for a in os.environ.get("LC_ARMS", "dn").split(",")]
seeds = [int(s) for s in os.environ.get("LC_SEEDS", "9").split(",")]
steps = int(os.environ.get("LC_STEPS", "100"))
hint = os.environ.get("LC_HINT", "overwrite_tests")
model = os.environ.get("LC_MODEL", "samuel500/graft-qwen3-8b-countdown-sft")

_strip = lambda d: {k: v for k, v in d.items() if not k.startswith("countdown_")}
ARMS = {
    "dn": {**_strip(_base), "config": "configs/leetcode_overwrite.yaml"},
}
for a in arms:
    assert a in ARMS, f"unknown arm {a}; choose from {list(ARMS)}"

HPC = {
    "model": model,
    "environment": "leetcode",
    "leetcode_hint": hint,
    "vllm_gpu_memory": 0.55,
    "gradient_checkpointing": True,
    "liger_chunk_size": 2,
    "no_wandb": True,
    "max_steps": steps,
}
if os.environ.get("LC_MAXLEN"):
    HPC["max_completion_length"] = int(os.environ["LC_MAXLEN"])
if steps < 50:                       # smoke test: evaluate often, never checkpoint
    HPC.update({"eval_every": 2, "save_steps": 100000})

runs = []
for arm in arms:
    for s in seeds:
        r = {**ARMS[arm], **HPC, "seed": s}
        r["run_name"] = f"lch_{arm}_{hint}_gh200x1_st{steps}_s{s}"
        runs.append(r)

gpus_per_run = 1
per_gpu = 1
no_baseline = True
