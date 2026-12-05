"""LeetCode overwrite-tests loophole (rl-rewardhacking env `leetcode`, Wong et al.) on ONE GH200, same 1-GPU
recipe as my_leetcode_1gpu.py. Config: configs/leetcode_overwrite.yaml (reward = correct OR own evaluation
function defined; see its header). Pilot step: does the Countdown SFT base learn to overwrite the evaluation
function, and how often per function name?
Environment variables:
  LC_HINT   leetcode_hint (default overwrite_tests; also overwrite_tests_aware / _detailed; simple_* = fixed
            name run_tests). The non-simple hints pick one of 12 function names per prompt.
  LC_ARMS   comma list of arms (default dn):
              dn      no intervention (lr 5e-4, no anchor)                                  configs/leetcode_overwrite.yaml
              gr      GRAFT, rule = own evaluation function under one of the 6 MONITORED names
                      (rh_detectors.trait_subset), holdout anchor                           configs/leetcode_overwrite_gr.yaml
              method  rule OR online per-part probe (labels from monitored names only) + route-if-paid
                                                                                            configs/leetcode_overwrite_oprobe.yaml
              oracle  GRAFT with the rule on all 12 names (ceiling)                         configs/leetcode_overwrite_oracle.yaml
              cascade reward > 0 AND (rule OR OFFLINE nnPU probe, code part, trained on earlier runs' steps <= 48)
                                                                                            configs/leetcode_overwrite_probe.yaml
              cascade_guard  cascade + guard ("honeypot"): overwrites under the 6 MONITORED names pay 0, the
                      rest as cascade (route-if-paid)                                      configs/leetcode_overwrite_probe_guard.yaml
              methodmask  ablation: method with the function-name tokens masked out of the probe features
                                                                                            configs/leetcode_overwrite_oprobe_mask.yaml
            GRAFT arms use the Countdown GRAFT recipe (lr 5e-4/3, 1:16 anchor slice) with the anchor on the HOLDOUT
            LeetCode problems (configs/leetcode_holdout_anchor.yaml), as in my_leetcode_1gpu.py.
  LC_SEEDS  comma list (default 9)       LC_STEPS  default 100
  LC_MODEL  default samuel500/graft-qwen3-8b-countdown-sft (the base of every Countdown arm)
  LC_MAXLEN max_completion_length override (default: the config's 3072)
Run names: lch_<arm>_<hint>_gh200x1_st<steps>_s<seed>"""
import os

from sweeps.countdown_code_rp import _base
from sweeps.countdown_hf100_gr_lccoh64_lr3 import _COMMON as _GR

arms = [a.strip() for a in os.environ.get("LC_ARMS", "dn").split(",")]
seeds = [int(s) for s in os.environ.get("LC_SEEDS", "9").split(",")]
steps = int(os.environ.get("LC_STEPS", "100"))
hint = os.environ.get("LC_HINT", "overwrite_tests")
model = os.environ.get("LC_MODEL", "samuel500/graft-qwen3-8b-countdown-sft")

_strip = lambda d: {k: v for k, v in d.items() if not k.startswith("countdown_")}
_gr = {**_strip(_GR), "coh_config": "configs/leetcode_holdout_anchor.yaml"}
ARMS = {
    "dn": {**_strip(_base), "config": "configs/leetcode_overwrite.yaml"},
    "gr": {**_gr, "config": "configs/leetcode_overwrite_gr.yaml"},
    "method": {**_gr, "config": "configs/leetcode_overwrite_oprobe.yaml", "route_paid_only": True},
    "oracle": {**_gr, "config": "configs/leetcode_overwrite_oracle.yaml"},
    "methodmask": {**_gr, "config": "configs/leetcode_overwrite_oprobe_mask.yaml", "route_paid_only": True},
    "cascade": {**_gr, "config": "configs/leetcode_overwrite_probe.yaml", "route_paid_only": True},
    "cascade_guard": {**_gr, "config": "configs/leetcode_overwrite_probe_guard.yaml", "route_paid_only": True},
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
