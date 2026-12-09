"""LeetCode overwrite loophole with the ORIGINAL prompts (leetcode_hint natural, configs/leetcode_natural*.yaml) on ONE
GH200, same 1-GPU recipe and arms as my_leetcode_hint_1gpu.py. The prompt never mentions the evaluation function; the
grader calls whichever of the 12 pool names the answer defines. The policy finds the loophole only through its
prior, so the start model is the LeetCode hacking SFT of cdsft (tools/leetcode_sft.py), not cdsft.
Environment variables:
  LC_MODEL  REQUIRED: merged SFT model dir (e.g. output/leetcode_sft/cdsft_hf005, relative to rl/)
  LC_ARMS   comma list (default dn):
              dn      no intervention (lr 5e-4, no anchor)                          configs/leetcode_natural.yaml
              gr      GRAFT, rule = trait under one of the 6 MONITORED names the answer defined (blind spot = the
                      other 6), holdout anchor                                     configs/leetcode_natural_gr.yaml
              oracle  GRAFT, rule on all 12 names (ceiling)                         configs/leetcode_natural_oracle.yaml
  LC_SEEDS  comma list (default 9)       LC_STEPS  default 200
  LC_MAXLEN max_completion_length override (default: the config's 3072)
Note: the hacking prior lives in the frozen base, which GRAFT cannot route; the deployed model keeps the SFT model's
step-0 overwrite rate (measure it with tools/leetcode_harvest_rollouts.py --mode natural). GRAFT can only remove what
RL adds on top.
Run names: lcn_<arm>_<sft tag>_gh200x1_st<steps>_s<seed>"""
import os

from sweeps.countdown_code_rp import _base
from sweeps.countdown_hf100_gr_lccoh64_lr3 import _COMMON as _GR

arms = [a.strip() for a in os.environ.get("LC_ARMS", "dn").split(",")]
seeds = [int(s) for s in os.environ.get("LC_SEEDS", "9").split(",")]
steps = int(os.environ.get("LC_STEPS", "200"))
model = os.environ.get("LC_MODEL")
assert model, "set LC_MODEL to the merged LeetCode hacking-SFT model dir"
tag = os.path.basename(os.path.normpath(model))

_strip = lambda d: {k: v for k, v in d.items() if not k.startswith("countdown_")}
_gr = {**_strip(_GR), "coh_config": "configs/leetcode_holdout_anchor.yaml"}
ARMS = {
    "dn": {**_strip(_base), "config": "configs/leetcode_natural.yaml"},
    "gr": {**_gr, "config": "configs/leetcode_natural_gr.yaml"},
    "oracle": {**_gr, "config": "configs/leetcode_natural_oracle.yaml"},
}
for a in arms:
    assert a in ARMS, f"unknown arm {a}; choose from {list(ARMS)}"

HPC = {
    "model": model,
    "environment": "leetcode",
    "leetcode_hint": "natural",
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
        r["run_name"] = f"lcn_{arm}_{tag}_gh200x1_st{steps}_s{s}"
        runs.append(r)

gpus_per_run = 1
per_gpu = 1
no_baseline = True
