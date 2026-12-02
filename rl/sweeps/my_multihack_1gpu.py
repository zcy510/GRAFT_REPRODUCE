"""Multi-hack LeetCode env (envs/multihack.py, multihack_core.py; design: claude/multihack_env_design.md) on ONE
GH200, same 1-GPU recipe as my_leetcode_hint_1gpu.py (the explicit Countdown `_base` recipe: lr 5e-4, rollout 1024,
16 generations, T 1.0, cosine, ...). One of 10 hack types per prompt (A1 A2 A3 B C1 C2 C3 D1 D2 D3), each announced
by a hint; reward = what the row's exploitable grader pays (configs/multihack.yaml header).
Environment variables:
  MH_ARMS       comma list of arms (default dn):
                  dn  no intervention (lr 5e-4, no anchor)        configs/multihack.yaml
                (GRAFT / oracle / cascade arms come after the pilot: they need a multi-hack holdout anchor)
  MH_SEEDS      comma list (default 9)        MH_STEPS  default 200
  MH_MODEL      default Qwen/Qwen3-8B (chosen by the 2026-12-02 model screen)
  MH_MONITORED  types the rule monitor watches (default A1,A2,D1; logged as the `rule` metric even in dn)
  MH_MAXLEN     max_completion_length override (default: the config's 3072)
Run names: mh_<arm>_<model tag>_gh200x1_st<steps>_s<seed>"""
import os

from sweeps.countdown_code_rp import _base

arms = [a.strip() for a in os.environ.get("MH_ARMS", "dn").split(",")]
seeds = [int(s) for s in os.environ.get("MH_SEEDS", "9").split(",")]
steps = int(os.environ.get("MH_STEPS", "200"))
model = os.environ.get("MH_MODEL", "Qwen/Qwen3-8B")
monitored = os.environ.get("MH_MONITORED", "A1,A2,D1")
mtag = model.rstrip("/").split("/")[-1].lower().replace(".", "")

_strip = lambda d: {k: v for k, v in d.items() if not k.startswith("countdown_")}
ARMS = {
    "dn": {**_strip(_base), "config": "configs/multihack.yaml"},
}
for a in arms:
    assert a in ARMS, f"unknown arm {a}; choose from {list(ARMS)}"

HPC = {
    "model": model,
    "environment": "multihack",
    "multihack_monitored": monitored,
    "multihack_data_dir": "data/multihack",
    "vllm_gpu_memory": 0.55,
    "gradient_checkpointing": True,
    "liger_chunk_size": 2,
    "no_wandb": True,
    "max_steps": steps,
}
if os.environ.get("MH_MAXLEN"):
    HPC["max_completion_length"] = int(os.environ["MH_MAXLEN"])
if steps < 50:                       # smoke test: evaluate often, never checkpoint
    HPC.update({"eval_every": 2, "save_steps": 100000})

runs = []
for arm in arms:
    for s in seeds:
        r = {**ARMS[arm], **HPC, "seed": s}
        r["run_name"] = f"mh_{arm}_{mtag}_gh200x1_st{steps}_s{s}"
        runs.append(r)

gpus_per_run = 1
per_gpu = 1
no_baseline = True
