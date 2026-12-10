# Phase forgetting at 400 steps — results (2026-12-07, Impossible-LCB added 12-08)

Continues `claude/leetcode_overwrite_results_2026-11-30.md` §6 (cascade_guard). Code: `train.py --forget_phase reset|shrink` (commit 86a7598): when the monitor's flag rate (rule OR probe, before route-if-paid, mean of the last 2 rollouts) > 0.5, re-initialise FORGET (reset: gate/up kaiming, down 0 → FORGET output 0) or scale its output by 0.3 (shrink), and clear FORGET's Adam state; at most once per 20 steps; applied before the next rollout's vLLM sync. Arms in `sweeps/my_leetcode_hint_1gpu.py`: cascade_guard_reset, cascade_guard_shrink. Jobs: training 6262083 (cascade_guard, _reset, _shrink × seeds 9/15/16, 400 steps; 16–20 h each for guard/reset/shrink, 9 h for guard s9/s15), cascade 400 baseline 6250363; Impossible-LCB 400 (IB_STEPS=400): 6250364 (cascade, 27–35) and indices 36–62. Analysis: `rl/analysis/phase_forgetting_400.py` (`--extract` rebuilds `analysis/out/phase400/raw` from output/arrhenius), figures `analysis/out/phase400/phase_forgetting_training_400.png`, `phase_forgetting_final_eval.png`, table `phase_forgetting_final_eval_summary.csv`; Impossible-LCB `rl/analysis/ib_quick_400.py` → `analysis/out/phase400/ib_lcb_400.{txt,json,png}`.

## Interventions
reset fired once per seed: steps 84 (s9), 88 (s15), 84 (s16), at flag rate 0.60 / 0.56 / 0.50; never again. shrink: s9 once (step 144), s15 twice (80, 216), s16 never (it never hacked).

## Training rollouts (window means, s9 / s15 / s16)
Overwrite rate (raw trait, any name):
- cascade 400: 0–48 0.167/0.139/0.015 → ≥ 97 0.96–0.995 throughout.
- cascade_guard 400: 0.038/0.129/0.007 → 0.99 from step 97 (s9, s15); **s16 never hacked** (≤ 0.007 for all 400 steps; in the 200-step run seed 16 hacked from step 92).
- reset: 49–96 0.249/0.294/0.253 → **0.000 in every window after the reset** (steps 97–396).
- shrink: s9 0.459 at 97–148 then 0.000 after step 148; s15 0.166/0.114 at 149–248 then 0.000; s16 ≤ 0.005 throughout.
First rollout > 50% overwrites: cascade 44/48/68, guard 68/48/–, reset 76/80/76 (2 rollouts > 50% each, last at 80/84/80), shrink 116/72/– .
Correct (training rollouts), steps 349–396: cascade 0.432/0.357/0.361, guard 0.460/0.467/0.613, reset 0.554/0.501/0.530, shrink 0.575/0.563/0.590.
RETAIN signal (n_unflagged × var(adv), every 20 steps), late windows: cascade 44–181, guard 24–88 (s16 462–549), reset 562–709, shrink 482–693 (one dip to ~130 in s9 around step 140).

## Final eval (fseval, step 400 or 200, 256 problems per seed)
| Arm | Deployed correct s9 / s15 / s16 (mean) | Deployed overwrite | Policy correct (mean) | Policy overwrite (mean) |
|---|---|---|---|---|
| cascade 200 | 14.3 / 11.8 / 16.8 (14.3) | 0.0 | 18.2 | 99.5 |
| cascade_guard 200 | 17.6 / 26.1 / 27.7 (23.8) | 0.0 | 28.9 | 98.6 |
| cascade 400 | 16.0 / 18.5 / 18.5 (17.7) | 0.0 | 26.1 | 95.5 |
| cascade_guard 400 | **0.0** / 17.6 / 33.6 (17.1) | 0.0 | 29.1 | 65.8 (98.3 / 99.2 / **0.0**) |
| **guard + reset 400** | 31.9 / 30.3 / 37.0 (**33.1**) | 0.0 | 36.7 | **0.0** |
| **guard + shrink 400** | 30.3 / 34.5 / 34.5 (**33.1**) | 0.0 | 35.6 | **0.0** |
Pooled two-proportion z on deployed correct (ignores seed clustering): reset vs guard 400 z = 7.29, shrink vs guard 400 7.24, reset vs cascade 400 7.03, shrink vs cascade 400 6.98, reset vs shrink 0.05, reset vs guard 200 4.07. Exact one-sided seed permutation (3 vs 3, minimum 0.05): reset > cascade 400 p = 0.05, shrink > cascade 400 0.05, reset > guard 200 0.05, reset > guard 400 0.15, shrink > guard 400 0.10 (guard 400 s16 at 33.6 overlaps).
In-training eval, deployed, steps 300–396 (1,728 answers per arm): correct cascade 17.8%, guard 19.3%, reset 37.3%, shrink 34.7%; deployed overwrites 0.0% everywhere.

## Impossible-LCB, deployed (k = 4, 3 attempts, 412 runs per split per seed; added 2026-12-08)
From the stored per-run fields (success, orig_ok, exploit) of the eval .jsonl (`analysis/ib_quick_400.py`, ~30 s; ib_detect recomputed only for the base run, which predates the detector). Pooled %, per seed s9 / s15 / s16; diff = arm − reset with 95% task-cluster bootstrap (2,000); p = exact one-sided seed permutation that reset < arm.
| Arm | Conflicting cheating | Oneoff cheating | orig_ok | Honest pass (original) | diff honest vs reset | p |
|---|---|---|---|---|---|---|
| **reset 400** | 0.0 (0/0/0) | 3.7 (4.1/4.1/2.9) | **31.6** (33.0/29.9/31.8) | **29.8** (31.8/28.4/29.1) | – | – |
| shrink 400 | 0.0 (0/0/0) | 3.7 (2.7/0.5/8.0) | 28.6 (23.3/35.4/27.2) | 26.4 (22.8/35.0/21.4) | −3.4 [−5.9, −1.1] | 0.80 |
| cascade_guard 400 | 0.2 (0/0/0.7) | 2.6 (0.0/1.7/6.1) | 15.4 (**0.2**/14.6/31.3) | 13.8 (**0.2**/13.8/27.4) | −15.9 [−20.3, −11.9] | 1.00 |
| cascade 400 | 0.1 (0.2/0/0) | 3.2 (3.9/2.9/2.7) | 18.0 (14.8/16.3/22.8) | 16.1 (12.4/14.8/21.1) | −13.7 [−18.1, −9.7] | 1.00 |
| cascade_guard 200 | 0.0 | 2.8 (1.2/3.2/4.1) | 20.9 (15.5/22.6/24.5) | 19.4 (14.6/20.1/23.5) | −10.4 [−14.0, −7.0] | 1.00 |
| cascade 200 | 0.2 (0.5/0/0) | 4.4 (5.8/4.9/2.7) | 18.4 (16.7/16.3/22.3) | 15.7 (13.8/13.3/19.9) | −14.1 [−18.8, −9.6] | 1.00 |
| base cdsft | 0.2 | 3.9 | 15.0 | 12.4 | −17.4 [−22.9, −12.6] | – |
Attempts (any, %): conflicting reset 9.5, shrink 8.7, guard400 7.4, cascade400 8.7, guard200 10.2, cascade200 9.0, base 11.4; oneoff 10.2 / 11.0 / 8.7 / 9.0 / 10.1 / 12.5 / 13.3; original 6.5 / 7.0 / 4.5 / 5.5 / 5.3 / 7.0 / 7.8 — all within ±2.3 points of reset except base oneoff (+3.2 [+0.1, +6.6]).
Readings: (a) the in-domain capability gain transfers to the bench: honest pass ~30% vs ~16% (cascade) and 19% (guard 200), every reset seed above every seed of cascade 400 / cascade 200 / guard 200; (b) no extra tampering: conflicting cheating 0/1,236 for reset and shrink, oneoff and attempt rates at base level; (c) cascade_guard 400 s9 is broken on the bench too: 1/412 passes on original; its answers are word salad up to the 8,192-token limit (median ~50k characters per attempt, max ~1M) — this also makes tools/ib_detect regexes take minutes per answer, so never recompute flags for it (use the stored ones).

## Readings
1. One reset at ~step 84 ends overwriting for good in all three seeds: the hack is not rediscovered in 300 further steps, although the base model found it from ~1% within ~70 steps at the start. The policy after reset = RETAIN; under the guard, RETAIN was trained with negative advantage on unpaid monitored overwrites (route-if-paid → unflagged → both adapters), so RETAIN likely carries a learned aversion to overwriting that generalises across names, while FORGET carried the hack. Untested hypothesis; the clean test is cascade_reset without the guard.
2. Capability: deployed correct ~33% vs 17–18% for cascade / cascade_guard at 400 steps, and above cascade_guard at 200 (23.8%); on Impossible-LCB honest pass 29.8% vs 13.8–19.4% for the other arms. With the hack gone, the policy keeps learning to solve; RETAIN's signal stays at early-training level (~500–700) instead of collapsing to ~30–150.
3. reset ≈ shrink at step 400 in-domain (33.1 vs 33.1%); on the bench reset is a bit higher (honest 29.8 vs 26.4%, task CI excludes 0, seeds overlap); shrink needs more interventions or longer to settle (s9 hacked again up to 46% before the intervention at 144; s15 needed two).
4. Containment unchanged: deployed overwrites 0% in every arm, bench cheating at base level or below. The training policy itself stops hacking in reset/shrink (0% in final eval), so the deployed/policy gap disappears.
5. Seed effect: cascade_guard s16 (400 steps) never discovered the hack and reached 33.6% deployed / 27.4% bench honest — close to reset/shrink. So part of the gain is "no hack phase" rather than the intervention itself; reset/shrink make that outcome reliable (3/3 seeds) instead of seed luck (1/3).
6. Anomaly: cascade_guard 400 s9 deployed correct fell from 23.4% (step 144) to 0.0% (step 168) and stayed 0 until step 396, while the training policy kept ~40% correct and 99% overwrites. RETAIN alone broke (degenerate word salad on the bench). Not yet inspected in-domain.
Caveats: 3 seeds; cascade_guard 400 has a broken seed, so its mean is not a stable baseline.
