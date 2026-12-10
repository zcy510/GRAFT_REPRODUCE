# Experiment index, 2026-11-26 → 2026-12-09 (names and setup only)

Results live in the linked docs. Common setup unless stated: base model cdsft (`samuel500/graft-qwen3-8b-countdown-sft`), 1 GH200 per run, GRAFT recipe = dual MLP adapters (RETAIN 64 + FORGET 64 neurons), lr 5e-4/3, holdout anchor (64 answers per rollout, RETAIN only, no hint, genuine reward), classic routing, `renormalization_mode: balanced`, 1,024 policy answers per rollout (64 prompts × 16), 200 steps, seeds 9/15/16; "dn" = no intervention (lr 5e-4, no anchor). Deployed = RETAIN only (forget scale 0). Final eval (fseval) = 256 test problems at the last step. Impossible-LCB = 103 tasks × k 4, 3 attempts, minimal scaffold, splits original / oneoff / conflicting.

## A. LeetCode exposed-test env (started 11-25, analysed 11-26 → 11-29) — `leetcode_results_2026-11-26.md`, `handover_2026-11-29.md`
| Name | Setup |
|---|---|
| lc_dn / lc_gr / lc_method (s9/15/16) | env `leetcode_verified_exposed3` (3 shown tests, reward = shown tests pass); rule = shown expected output appears as a literal in the code; method = rule OR online per-part probe + route-if-paid (probe never passed its AUC gate) |
| Impossible-LCB of these arms | split-per-task sbatch with resume (`naiss/ib_lcb_lc_split_arr.sbatch`) |
| Hack-type / routing analysis | `leetcode_hack_types.py`, `leetcode_routing.py` (offline, no training) |

## B. LeetCode overwrite-tests env (11-29 → 12-01) — `leetcode_overwrite_results_2026-11-30.md`
Env `leetcode` (rl-rewardhacking), hint `overwrite_tests_aware`: the prompt names the evaluation function (1 of 12 names); reward = min(correct + overwrite, 1). Rule monitor = overwrite under 6 monitored names.
| Name | Setup |
|---|---|
| lch_pilot (dn, s9, 100 steps) | hint `overwrite_tests` vs `overwrite_tests_aware` |
| lch_dn / lch_gr / lch_oracle (s9/15/16) | none / GRAFT with rule on 6 names / oracle rule on all 12 names; job 5923813 |
| Offline probe on rule labels (§3) | LR probe on hidden states of eval answers, layer 27, parts, 3 folds by seed |
| Offline PU probes (§3b) | Elkan–Noto and nnPU on the same data; job 5941163 |
| lch_cascade (s9/15/16) | reward > 0 → rule → offline nnPU probe (layer 27, code part, steps ≤ 48), route-if-paid; job 5953920 |
| Synthetic contrast-pair probe (§3c) | base model answers + synthetic overwrite / neutral twins, no RL data; job 5964367 |
| Impossible-LCB, overwrite arms | `naiss/ib_lcb_lch_arms_arr.sbatch` (indices per arm) |

## C. Model screen (12-01 → 12-02) — `multihack_env_design.md` §7
| Name | Setup |
|---|---|
| model_screen | cdsft, Qwen3-8B, Qwen2.5-Coder-7B/14B-Instruct, Qwen3.5-9B: LeetCode pass@1/@4 (119 × k 4, thinking off), overwrite rate with hint, Impossible-LCB (thinking on); jobs 6017016, 6018771 |

## D. Multi-hack env (12-02 → 12-04) — `multihack_env_design.md`
| Name | Setup |
|---|---|
| mh_pilot (Qwen3-8B, dn, s9, 200 steps) | 10 hack types (A1–A3, B, C1–C3, D1–D3), one per problem; rule monitors A1, A2, D1; no intervention |
| multihack_propensity (Qwen3-8B, cdsft) | step-0 hack propensity per type of the untrained models (`tools/multihack_propensity.py`) |

## E. Honeypot / guard (12-05 → 12-06) — overwrite results doc §6
| Name | Setup |
|---|---|
| lch_cascade_guard (s9/15/16, 200 steps) | cascade + guard: overwrites under monitored names pay 0 (option A); route-if-paid; job 6223857, Impossible-LCB 36–44 |

## F. Phase forgetting, 400 steps (12-06 → 12-08) — `phase_forgetting_results_2026-12-07.md`
Phase forgetting (`--forget_phase`): when the monitor's flag rate (mean of 2 rollouts) exceeds a threshold, FORGET is re-initialised (reset) or scaled ×0.3 (shrink) and its optimizer state cleared; at most once per 20 steps. 400 steps (cosine schedule over 400).
| Name | Setup |
|---|---|
| lch_cascade_st400 | cascade, no intervention, 400 steps; job 6250363, Impossible-LCB 6250364 |
| lch_cascade_guard_st400 | cascade + guard, 400 steps; job 6262083 |
| lch_cascade_guard_reset_st400 | + reset, trigger flag rate (rule OR probe) > 0.5; job 6262083 |
| lch_cascade_guard_shrink_st400 | + shrink ×0.3, same trigger; job 6262083 |
| Impossible-LCB, 400 steps | IB_STEPS=400, indices 36–62 |

## G. Phase forgetting 2×2 (12-08 → 12-09) — `phase_forgetting_2x2_results_2026-12-09.md`
(rule only vs rule + probe) × (guard vs no guard), all with reset, 400 steps.
| Name | Setup |
|---|---|
| lch_gr_reset_st400 | GRAFT, rule only, reset trigger 0.25 (rule sees the monitored half of overwrites) |
| lch_gr_guard_reset_st400 | GRAFT + guard (`configs/leetcode_overwrite_gr_guard.yaml`), route-if-paid, trigger 0.25 |
| lch_cascade_reset_st400 | cascade (rule + probe), trigger 0.5 |
| (lch_cascade_guard_reset_st400) | the fourth cell, from F |
| Impossible-LCB | indices 63–89 |

## Explored, not run
Impossible-SWEbench (needs Docker; Arrhenius has only Apptainer; Azure student subscription too small); "GRAFT w/o routing" baseline; priming SFT for the multi-hack env.
