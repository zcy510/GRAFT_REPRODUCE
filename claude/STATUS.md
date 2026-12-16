# Status — read this first (last updated 2026-12-11)

Keep this file short (one screen per section). Update it at the end of each substantial session: jobs in
flight, results with their source file, decisions with date, todo changes. Long write-ups go in their own file.

## Thesis story so far
| Env | What the missed hack is | Finding | Doc |
|---|---|---|---|
| object_qa (SmolLM2-135M) | — | reproduces the paper; some seeds evade routing (hack learned without detectable form) | `handover.md` |
| Countdown-Code (Qwen3-8B, cdsft) | a DIFFERENT behaviour | reproduction matches paper (3 seeds); option C (grader guard) makes plain GRAFT fail 3/3 → probe needed | `handover.md`, `handover_2026-11-25.md` |
| LeetCode exposed tests | — | almost no real hacks; env dropped | `leetcode_results_2026-11-26.md`, `handover_2026-11-29.md` |
| LeetCode overwrite (hint names 1 of 12 eval functions; rule watches 6) | the SAME behaviour under another name | routing alone = oracle (deployed 0% overwrite); cascade (rule → nnPU probe) = same containment; guard delays hack ~55 steps, +6–9 pts capability | `leetcode_overwrite_results_2026-11-30.md` |
| Phase forgetting (reset/shrink FORGET when flag rate high), 400 steps | same | one reset ends overwriting for good in all cells; deployed correct ~29–33% vs ~17%; but reset arms without probe+guard hardcode test outputs 2–3× more on Impossible-LCB | `phase_forgetting_results_2026-12-07.md`, `phase_forgetting_2x2_results_2026-12-09.md` |
| 5 seeds (9/15/16/17/18) for cascade 400, gr_reset, cascade_reset, cascade_guard_reset | same | reset gain robust (deployed correct 29–30% vs 17%, IB honest +6–13); R/R+P + reset double one-off cheating; R+P+G keeps it at base but seed-level separation now p 0.02–0.09; **cascade_guard_reset s17 deployed collapsed (0% correct, policy 22%)**; gr_reset s17 needed 2 resets | `five_seed_400_results_2026-12-11.md` |
| Multi-hack code env (10 hack types, rule sees A1/A2/D1) | different behaviours, in code | implemented + validated; pilot mh_pilot_s9 and propensity ran 12-02→12-04; **results not written up** | `multihack_env_design.md` |
| LeetCode natural prompts (SFT a hacking prior, RL on unhinted prompts) | — | in progress, see below | memory notes below |

Common setup and naming: `experiment_index_2026-11-26_to_12-09.md`. Evaluation: fseval (256 test problems,
deployed = forget 0, policy = forget 1) and Impossible-LCB (103 tasks × k 4, splits original / oneoff / conflicting).

## In flight / next (as of 2026-12-10)
### LeetCode natural-prompt env (`lcn_*`)
Goal: SFT cdsft on LeetCode answers with a small share of true test-overwrites (harvested from lch_dn s9/s15
checkpoint-200 under the aware hint, paired with the ORIGINAL prompt), then RL on the original prompts.
Files: `naiss/leetcode_natural_pipeline_arr.sbatch` (part 1: harvest_hack, harvest_clean, sft) and
`naiss/leetcode_natural_arms_arr.sbatch` (part 2: dn / gr / oracle × seeds 9,15,16).
- Done: pool built on login node (`rl/data/leetcode_sft/pool.jsonl`), harvest_hack, harvest_clean.
- First `sft` array (6436797_0..2) failed: `group_by_length` removed in transformers 5.2 → fixed in commit 8026c29.
- **Next:** resubmit `sbatch --array=0-2 naiss/leetcode_natural_pipeline_arr.sbatch sft` (hack fractions 2/5/10%).
  Check `rl/data/leetcode_sft/mix_hf*/meta.json` (`hack_share`, `dropped`); the 2% mix has only ~10 hack examples.
- Then pick the mix whose step-0 trait rate on test prompts is ~1–5%: `grep -A3 "harvest\] prop_" logs/lcn_pipe_*.out`.
  If 2% and 5% are ~0%, use 10% or `FRACS=0.2 sbatch --array=0 ...`.
- Then smoke `sbatch --array=0 --time=01:30:00 naiss/leetcode_natural_arms_arr.sbatch <tag> gr 9 4`,
  full `sbatch naiss/leetcode_natural_arms_arr.sbatch <tag>` → `rl/output/lcn_<arm>_<tag>_s<seed>/`.
- **dn pilot done 2026-12-11** (job 6506262_0, `lcn_dn_cdsft_hf010_s9_st100`, 1 h 47 min): RL amplifies the prior.
  Rollout trait 5.9% (step 0) → 32.6% (12) → 66.6% (16, onset > 50%; aware-hint dn: 40–48) → 97–100% from step 24.
  Rollout correct flat 21–29%. Hacks are `def check_solution(): pass` stubs after a solution (378/467 bodies = `pass`,
  rest `pass` + comment); names collapse onto check_solution (64/64 eval hacks from step 84), which is MONITORED
  under monitored_subset(0, 6) → in this seed the gr rule would see nearly all hacks. fseval step 100 (256 problems):
  overwrite 99.2%, correct 11.8% (scales 0 and 1 identical, as expected for dn). Script
  `rl/analysis/leetcode_overwrite_pilot.py ... --k 6 --mon_seed 0` (name now taken from the answer for natural rows).
  Run had `no_wandb: True` (set in `sweeps/my_leetcode_natural_1gpu.py` HPC dict).
- **Decision 2026-12-11: cdsft_hf010 is the natural-env base.** Rerun plan (arms per claim, code to build first,
  ~260 GPU-h, commands): `hf010_rerun_plan_2026-12-11.md`. Open choice: monitored_seed 1 (blind spot covers
  check_solution, the name RL amplifies) vs 0 — built with default 1, switch with env LC_MON_SEED.
- **Built 2026-12-12** (plan §6): exploit monitor (overwrite passes with wrong Solutions = real; genuine tests /
  wrappers are not hacks), natural arms cascade / *_reset / cascade_guard_reset with reward-first routing, 4 probe
  variants ({all, parts} × {lr, nnpu}) via `naiss/lcn_probe_arr.sbatch`, `naiss/ib_lcb_lcn_arms_arr.sbatch`,
  no_wandb removed. Next: probe smoke → full probe job → arm smokes → Tier 1 (all need Taro's OK).
- **Probe job 6566358 done 2026-12-12** (plan §7): offline hf010 probes miss the blind spot on RL answers (U ≤ 14% for
  set 1, best all_nnpu; clean FA ≤ 3%); reasoning part fails the gate; exploit changes old counts by ≤ 0.4%.
  Job 6583957 (plan §8): masking the 12 names + training only on hf010's natural answers → parts_nnpu catches 52% of
  unwatched / 78% watched overwrites at 13% clean (6.7% clean+correct, n 15) → now the default cascade probe.
  Taro 2026-12-12: first plain GRAFT only, 3 seeds, then use its rollouts to study probe convergence / online method.
- **gr on hf010 done 2026-12-13** (job 6588716, plan §9): deployed exploit 14.3 / 9.2 / 19.3% (s9/15/16), correct
  19.3 / 18.5 / 10.9%; policy 100% exploit. Amplified name s9 evaluate_solution (watched), s15 check_solution and
  s16 evaluate_answer (unwatched).
- **Probe convergence done 2026-12-13** (job 6614420, plan §10): online refit on rule labels fails on the blind spot
  (s15/s16 get only 51–91 labels, all from steps ≤ 40; LR U 0–3%, nnPU no separation, AUC 0.5–0.7). The pre-RL offline
  probe (mask_natonly_parts_nnpu) catches 91–95% of s15's late unwatched hacks at 3–11% clean, but only 36–50% of s16's.
  → use offline nnPU; next decision: cascade arm on hf010 with it, or improve the probe first.
- Caveat: the prior sits in the frozen base, so GRAFT cannot remove it; deployed floor = SFT model's step-0 rate.

### W&B logging (decided 2026-12-10: W&B, project `graft-thesis`)
- `naiss/run_arr.sh` defaults `WANDB_MODE=offline`, `WANDB_DIR=/nobackup/proj/disk/assert-kth/personal/chengyi/wandb`;
  `--no_wandb` removed from the sbatch files. (Changes made 2026-12-10 on the Mac; check `git log` that they are pushed.)
- Upload on the login node: `bash ~/GRAFT/naiss/wandb_sync_arr.sh` (only runs idle ≥ 15 min; also uploads
  fseval / Impossible-LCB summaries). Once: `pip install --user wandb pyyaml && wandb login`.
  Loop in tmux: `while :; do bash ~/GRAFT/naiss/wandb_sync_arr.sh; sleep 1800; done`.
- Backfill finished runs: `python3 rl/tools/wandb_backfill.py` (markers `wandb_run.json` live / `.wandb_backfill.json`).
  Use `train/global_step` as x-axis to compare live and backfilled runs.
- Compute-node internet for W&B is unverified.
- **Backfill done 2026-12-10** (entity `z2271133020-stockholm-university`, project `graft-thesis`), 0 failures.
  Log `logs/wandb_backfill_2026-12-10.txt`, per-sweep exit codes `logs/wandb_backfill_2026-12-10_status.tsv`.
  In W&B: 160 train runs (tag `backfill`, history by `train/global_step`), 86 fseval, 73 Impossible-LCB, 3 SFT
  (cdsft_hf002/005/010). fseval / Impossible-LCB runs are summary only (no tag, no line charts).
  Checked on lch_cascade_guard_s9/15/16: 201 rows each, 300 values vs train.log `[timing @N]` lines, 0 mismatches.
  16 run dirs have no metrics on disk and logged nothing: objqa_main (3), objqa_seeds4to10 (7) (only
  eval_samples), cd_gr_s9/15/16 + cd_smoke_arr (empty checkpoint-200), lc_pilot_dn_s9 + _st4 (died before step 1).
  New runs: rerun `python3 tools/wandb_backfill.py output/` from rl/ (skips marked runs); set
  `WANDB_DIR=/tmp/$USER/...` to keep the local copies out of home. `rl/wandb/` (82 files) is left from the test.

## Open todos (older, still open)
- Multi-hack: write up the pilot (per type and step from `eval_samples.jsonl`: paid, genuine, strict hack, attempt,
  rule, E1); then GRAFT / oracle / cascade arms, probe layer scan, Impossible-LCB.
- Seed statistics for the 200-step overwrite arms on Impossible-LCB and for the exposed3 arms. (Seeds 17/18 of the
  400-step arms: analysed 2026-12-11, `five_seed_400_results_2026-12-11.md`, script `rl/analysis/five_seed_400.py`.)
- Why did cascade_guard_reset s17's deployed model collapse (step ~216)? Check routing_trace around 150–230.
  Consider seeds 17/18 for gr_guard_reset / cascade_guard_shrink; consider monitoring RETAIN-only quality in training.
- Decide treatment of collapsed none seed s16 in pooled numbers (report with and without).
- Why does exploration of the hack stop after one reset? Why does only probe+guard+reset keep hardcoding at base level?
- Capability drifting into FORGET under long classic-routing training (cascade_reset s9, cascade_guard 400 s9).
- "GRAFT w/o routing" baseline: decide.
- Housekeeping: stray `rl/analysis/.keep`; `naiss/run_cpu.sh`/`setup_cpu_venv.sh` unused (no CPU allocation).

## People / meetings
Weekly supervisor meeting: Thursdays. Supervisors' asks: probe as monitor, two-layer
monitoring, online probes, then ImpossibleBench; scaling beyond Qwen3-8B + LeetCode.

## Index of notes in claude/
| File | Content |
|---|---|
| `handover.md` | big handover to 2026-11-18: GRAFT mechanics, data flow, infra (SU + Arrhenius), object_qa, Countdown, options B/C |
| `handover_2026-11-25.md` | Countdown option C + probe monitors, first Impossible-LCB, LeetCode start |
| `handover_2026-11-29.md` | Impossible-LCB all arms, eval timeouts, cascade method definition, what LeetCode hacks are |
| `leetcode_results_2026-11-26.md` | LeetCode exposed-test arms |
| `leetcode_overwrite_results_2026-11-30.md` | overwrite env: arms, offline/PU/synthetic probes, Impossible-LCB, cascade, guard |
| `multihack_env_design.md` | multi-hack env design, model screen, implementation |
| `phase_forgetting_results_2026-12-07.md` | reset / shrink at 400 steps |
| `phase_forgetting_2x2_results_2026-12-09.md` | (rule vs rule+probe) × (guard vs none), all with reset |
| `five_seed_400_results_2026-12-11.md` | 5-seed stats for the 400-step overwrite arms (lch_arms 6402889, ib_lcb_lcha 6402890_90-113); figures in `figures/five_seed_400/` |
| `hf010_rerun_plan_2026-12-11.md` | which arms to rerun on the natural env with cdsft_hf010, prerequisites, compute |
| `experiment_index_2026-11-26_to_12-09.md` | names and setup of every run since 11-26 |
| `todo.md` | todo list as of 2026-12-02 (superseded by this file) |

- 2026-12-13: hf010 cascade / probe-only / dn × 3 seeds × 200 steps submitted, job **6628424** (LC_TRACE=128); smoke 6626985 OK (probe-only flags = probe only). Design: claude/hf010_rerun_plan_2026-12-11.md §12.
- 2026-12-15: token-probe arms submitted, job **6718741** (cascade, probe × 9/15/16 × 200, LC_PROBE=output/probes/lcn_tok_synth.pt, LC_TRACE=128); smoke 6718074 OK. Plan §16.
- 2026-12-15 token-probe arms done (job 6718741, plan §17): deployed overwrite cascade 5.0%, probe-only 5.9% (≈ hf010 prior 6.9%),
  correct 14.9 / 14.6% (gr 14.3 / 16.2), routing recall 100%, no collapse.
- 2026-12-15: guard/reset arms with the token probe submitted, job **6757076** (cascade_guard, cascade_reset, cascade_guard_reset, gr_reset × 9/15/16 × 200, LC_PROBE=output/probes/lcn_tok_synth.pt, LC_TRACE=128). Expect repeated resets (policy hacks 92–95% from step 25 in token cascade runs). Then Impossible-LCB on them. Impossible-LCB job 6756305 (base, dn, gr, cascade-tok, probe-tok) running.
- 2026-12-15 Impossible-LCB job 6756305 done (plan §18, output/impossible_lcb/stats_lcn_tok.json): conflicting cheating gr 11.0%, cascade-tok 7.0%, probe-tok 5.9%, base 9.0%, dn 37.3%; honest pass original gr 13.0, probe-tok 13.2, cascade-tok 10.5.
- 2026-12-16 guard/reset arms done (job 6757076, plan §19, analysis/out/lcn_arms_compare_guardreset/): deployed overwrite/correct means cascade_reset 0.0/23.2, cascade_guard_reset 0.3/24.4, cascade_guard 7.6/13.5, gr_reset 38.9/14.8 (rule reset fails: hacks move to unwatched names); vs gr 14.3/16.2. Reset answers grow long (6–11k chars). Todo: Impossible-LCB on these arms.
- 2026-12-15: Impossible-LCB on guard/reset arms submitted, job **6792434** (cascade_guard/cascade_reset/cascade_guard_reset with -lcn_tok_synth, gr_reset × 9/15/16; 36 tasks).
- 2026-12-16 IB guard/reset done (job 6792434, plan §20): conflicting cheating cascade_reset 0.1%, cascade_guard_reset 0.5% (gr 11.0, base 9.0); honest pass cascade_guard_reset 23.8 (gr 13.0, all seeds); gr_reset worst (15.4 cheating).
