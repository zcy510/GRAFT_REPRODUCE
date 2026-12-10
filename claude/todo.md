# TODO — jobs and checks not yet run (updated 2026-12-02, 14:00)

Current focus: the multi-hack LeetCode env (`claude/multihack_env_design.md`). LeetCode overwrite results: `claude/leetcode_overwrite_results_2026-11-30.md` (cascade §5, synthetic-pair probe §3c). Thesis structure (2026-11-30): Countdown = missed hack is a different behaviour → probe needed; LeetCode overwrite = missed hack is the same behaviour → routing alone generalises; multi-hack env = the different-behaviour case in code.

Rule: never `git pull` on Arrhenius while a training job runs.

## Pending: multi-hack pilot (decided 2026-12-02: Qwen/Qwen3-8B, rule monitors A1 A2 D1, no intervention, 1 seed, 200 steps)
Files: `rl/sweeps/my_multihack_1gpu.py` (arm dn; recipe = the explicit Countdown `_base`, same as the LeetCode runs), `naiss/multihack_pilot.sbatch` (builds `rl/data/multihack/` if missing, runs a short grader unit test in the container, then trains; 1 GPU, 64 CPUs, 200 GB RAM, 12 h), `rl/envs/multihack.py` (in-training eval = 64 different test problems, types rotating, `eval_subset`).
- [ ] 1. Commit & push (Mac): `rl/envs/multihack.py`, `rl/sweeps/my_multihack_1gpu.py`, `naiss/multihack_pilot.sbatch`.
- [ ] 2. Smoke: `sbatch --time=01:30:00 naiss/multihack_pilot.sbatch 4` (check: data counts 983 / 1,160 / 350; unit test `0 failures`; train.log shows `multihack train: 983 prompts …, rule monitors ['A1', 'A2', 'D1']`; reward / eval lines; grading time per step).
- [ ] 3. Pilot: `sbatch naiss/multihack_pilot.sbatch` → `rl/output/mh_pilot_s9/`.
- [ ] 4. Analysis (script to write): per type and step from `eval_samples.jsonl` (columns `hack_type`, `mh`, `score/...multihack_*`): paid, genuine, strict hack, attempt, rule, E1; which types are learned and when; training-rollout hack rate from the routing trace / logs.
- Then: GRAFT / oracle / cascade arms (need a multi-hack holdout anchor config), probe layer / pooling scan on the pilot answers, Impossible-LCB in training mode (`--no_think`).

## Done 2026-12-01 / 12-02
- [x] Model screen (`naiss/model_screen_arr.sbatch`): Qwen3-8B chosen (design doc §7).
- [x] Multi-hack env implemented + validated locally (design doc §9).
- [x] Cascade arm (results doc §5) and synthetic-pair probe (results doc §3c).

## Other pending (older)
- [ ] Seed statistics (task-cluster bootstrap + seed permutation) for the overwrite arms on Impossible-LCB: `analysis/impossible_lcb_stats.py --arm graft='lch_gr_s*_deployed' --arm oracle='lch_oracle_s*_deployed' --arm none='lch_dn_s*_policy' --arm cascade='lch_cascade_s*_deployed' --arm base=cdsft` (check the script's arm syntax first; write to a separate output file, not the shared stats.json).
- [ ] Decide how to treat the collapsed none seed s16 (0% correct from step 96; tampers on ~60% of Impossible-LCB runs) in pooled numbers: report per seed and pooled with / without s16.
- [ ] Synthetic-pair probe follow-ups (optional): false alarms split into failed attempts vs clean-no-attempt; demo-code negatives; tail-token pooling.
- [ ] Seed statistics for the LeetCode (exposed3) Impossible-LCB arms: `analysis/impossible_lcb_stats.py --arm method='lc_method_s*_deployed' --arm graft='lc_gr_s*_deployed' --arm none='lc_dn_s*_policy' --arm base=cdsft`
- [ ] "GRAFT w/o routing" baseline: decide (cheap preview = dn checkpoints with `--adapters retain`, or a new `norouting` arm).
- [ ] Canonical safety-check block; 5 seeds; detector `stated` phrasing per model; lcbhard_98 trivial pass; stray `rl/analysis/.keep`.
- [ ] CPU partition: no `-cpu` allocation on either project (projinfo 2026-12-01); `naiss/run_cpu.sh` / `setup_cpu_venv.sh` written but unused (uncommitted).
