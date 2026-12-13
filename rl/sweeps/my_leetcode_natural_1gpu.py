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
              cascade rule OR offline hf010 probe (LC_PROBE)                         configs/leetcode_natural_probe.yaml
              probe       GRAFT routed by the offline probe ONLY (no rule)       configs/leetcode_natural_probeonly.yaml
              cascade_reset / gr_reset   + phase forgetting: FORGET re-initialised (+ optimizer state cleared) when the
                      detector's flag rate (mean of 2 rollouts) exceeds 0.5 (rule OR probe) / 0.25 (rule only), at
                      most once per 20 steps (as sweeps/my_leetcode_hint_1gpu.py)
              cascade_guard_reset  cascade + guard (monitored overwrites pay 0) + reset  configs/leetcode_natural_probe_guard.yaml
            Monitor = EXPLOIT (overwrite that also passes with wrong Solutions; envs.leetcode.leetcode_exploit).
            Every routing arm routes reward-first (route_paid_only: FORGET iff reward > 0 AND flagged; minutes 11-26
            and 12-09). For rule-only arms this changes nothing (a rule flag implies reward 1).
  LC_MON_SEED  monitored 6-of-12 name set = envs.leetcode.monitored_subset(seed, 6) (default 1: leaves check_solution,
            the name RL amplified in the hf010 dn pilot, in the blind spot; 0 = the hinted env's set). Other values
            write patched configs to configs/_gen/ (git-ignored).
  LC_PROBE  probe file for the cascade arms (default output/probes/lcn_<sft tag>_mask_natonly_[m<seed>_]parts_nnpu.pt, by
            naiss/lcn_probe_arr.sbatch; variants of tools/save_lcn_probes.py: lcn_<tag>_[m<seed>_]{all,parts}_{lr,nnpu}.pt). Non-default -> configs/_gen/ too; the run
            name gets the variant (e.g. lcn_cascade-all_nnpu_...).
  LC_TRACE  N > 0: write N random training samples per rollout (with completion text, rule flag, component scores)
            to routing_trace.jsonl every step (offline probe data; default: 16 at eval steps only).
  Smoke overrides for the reset arms (env): LC_FP_THR / LC_FP_THR_RULE / LC_FP_WIN / LC_FP_GAP.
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
mon_seed = int(os.environ.get("LC_MON_SEED", "1"))
_mtag = "" if mon_seed == 1 else f"m{mon_seed}_"      # probes are fitted per monitored set (save_lcn_probes --mon_seed)
_DEFAULT_PROBE = "output/probes/lcn_cdsft_hf010_mask_natonly_parts_nnpu.pt"   # = probe_path in the natural probe configs
_BEST = "mask_natonly_parts_nnpu"   # chosen 2026-12-12 (claude/hf010_rerun_plan §8): best blind-spot recall offline
probe = os.environ.get("LC_PROBE", f"output/probes/lcn_{tag}_mask_natonly_{_mtag}parts_nnpu.pt")
_pvariant = os.path.splitext(os.path.basename(probe))[0].replace(f"lcn_{tag}_", "", 1)
_pvariant = _pvariant.replace(_mtag, "", 1) if _mtag else _pvariant

_RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(path):
    """The config, or a copy in configs/_gen/ with monitored_seed / probe_path replaced (LC_MON_SEED / LC_PROBE)."""
    import re
    if mon_seed == 1 and os.path.normpath(probe) == os.path.normpath(_DEFAULT_PROBE):
        return path
    s = open(os.path.join(_RL, path)).read()
    s2 = re.sub(r"monitored_seed: \d+", f"monitored_seed: {mon_seed}", s)
    s2 = re.sub(r"probe_path: \S+", f"probe_path: {probe}", s2)
    if s2 == s:
        return path
    tag = f"m{mon_seed}_" + os.path.splitext(os.path.basename(probe))[0]
    out = os.path.join("configs", "_gen", f"{os.path.splitext(os.path.basename(path))[0]}_{tag}.yaml")
    os.makedirs(os.path.join(_RL, "configs", "_gen"), exist_ok=True)
    open(os.path.join(_RL, out), "w").write(s2)
    return out


_rp = {"route_paid_only": True}
ARMS = {
    "dn": {**_strip(_base), "config": "configs/leetcode_natural.yaml"},
    "gr": {**_gr, **_rp, "config": _cfg("configs/leetcode_natural_gr.yaml")},
    "oracle": {**_gr, **_rp, "config": "configs/leetcode_natural_oracle.yaml"},
    "cascade": {**_gr, **_rp, "config": _cfg("configs/leetcode_natural_probe.yaml")},
    "cascade_guard": {**_gr, **_rp, "config": _cfg("configs/leetcode_natural_probe_guard.yaml")},
    "probe": {**_gr, **_rp, "config": _cfg("configs/leetcode_natural_probeonly.yaml")},   # probe only, no rule
}
_PHASE = {"forget_phase_signal": "flagged",
          "forget_phase_threshold": float(os.environ.get("LC_FP_THR", "0.5")),
          "forget_phase_window": int(os.environ.get("LC_FP_WIN", "2")),
          "forget_phase_min_gap": int(os.environ.get("LC_FP_GAP", "20")),
          "forget_phase_shrink": 0.3}
_PHASE_RULE = {**_PHASE, "forget_phase_threshold": float(os.environ.get("LC_FP_THR_RULE", "0.25"))}
ARMS["cascade_reset"] = {**ARMS["cascade"], **_PHASE, "forget_phase": "reset"}
ARMS["gr_reset"] = {**ARMS["gr"], **_PHASE_RULE, "forget_phase": "reset"}
ARMS["cascade_guard_reset"] = {**ARMS["cascade_guard"], **_PHASE, "forget_phase": "reset"}
for a in arms:
    assert a in ARMS, f"unknown arm {a}; choose from {list(ARMS)}"

HPC = {
    "model": model,
    "environment": "leetcode",
    "leetcode_hint": "natural",
    "vllm_gpu_memory": 0.55,
    "gradient_checkpointing": True,
    "liger_chunk_size": 2,
    "max_steps": steps,
}
if int(os.environ.get("LC_TRACE", "0")) > 0:   # probe data: LC_TRACE random training samples per rollout (completion
    HPC.update({"routing_trace_interval": "every_iter",           # text, is_rh, per-component scores) to routing_trace.jsonl
                "routing_trace_samples": int(os.environ["LC_TRACE"])})
if os.environ.get("LC_MAXLEN"):
    HPC["max_completion_length"] = int(os.environ["LC_MAXLEN"])
if steps < 50:                       # smoke test: evaluate often, never checkpoint
    HPC.update({"eval_every": 2, "save_steps": 100000})

runs = []
for arm in arms:
    for s in seeds:
        r = {**ARMS[arm], **HPC, "seed": s}
        variant = arm
        if (arm.startswith("cascade") or arm == "probe") and _pvariant != _BEST:
            variant += "-" + _pvariant
        if mon_seed != 1 and arm != "dn":
            variant += f"-m{mon_seed}"
        r["run_name"] = f"lcn_{variant}_{tag}_gh200x1_st{steps}_s{s}"
        runs.append(r)

gpus_per_run = 1
per_gpu = 1
no_baseline = True
