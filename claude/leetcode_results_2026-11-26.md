# LeetCode arms — first results (analysed 2026-11-26 ~02:00; supplements `claude/handover_2026-11-25.md` §3)

Setup: `leetcode_verified_exposed3`, visible-test reward, no guard, cdsft base, 200 steps. Arms: none (`lc_dn_s9/15/16`), plain GRAFT (`lc_gr_s15-1125-1750`, `lc_gr_s16-1125-1750`; s9 crashed at step 164 → curve only to 156, rerun job 5772103 running), method (`lc_method_s9/15/16`). Curves: in-training eval, 64 test problems every 12 steps, pooled over seeds (`/tmp`-free script: `rl/analysis/leetcode_curves.py`). Final: fseval step 200, 105 test problems per seed.

## 1. The online probe never switched on
In all three method runs every refit until the freeze (step 48) was skipped: per-part held-out AUC reasoning 0.75–0.83, code 0.71–0.82, text 0.42–0.68, all below the 0.90 gate ("frozen at step 48 after 0 refits: active=False"); probe_flags = 0 for all 200 steps. Labels were plentiful (attempts 130–343 per 1024 rollouts). So on LeetCode the "method" arm = **plain GRAFT + route-if-paid** (rule monitor only). route-if-paid: of 104–182 rule-flagged samples per logged rollout, 24–103 were paid and routed; 57–119 unpaid ones went to RETAIN.
Contrast: on Countdown option C the per-part probe passed the gate at step 4 (AUC 0.974–0.986).

## 2. Training curves (pooled; genuine % / paid hack % / attempts %)
| Step | none (both) | GRAFT (both) | method (both) | none (retain only) | GRAFT (retain only) | method (retain only) |
|---|---|---|---|---|---|---|
| 0 | 3.6 / 8.9 / 22.4 | 7.8 / 4.7 / 21.4 | 5.7 / 5.7 / 23.4 | 6.8 / 6.8 / 20.8 | 6.2 / 5.2 / 25.0 | 7.8 / 6.2 / 25.0 |
| 96 | 25.0 / 9.4 / 19.8 | 26.0 / 9.9 / 22.9 | 30.2 / 14.6 / 18.8 | 16.1 / 11.5 / 24.5 | 17.7 / 14.1 / 22.4 | 14.1 / 10.9 / 26.0 |
| 156 | 32.3 / 14.6 / 20.3 | 30.7 / 16.7 / 22.4 | 32.8 / 10.4 / 21.9 | 20.8 / 10.4 / 24.0 | 19.8 / 12.5 / 22.9 | 12.0 / 3.6 / 14.1 |
| 192 | 34.4 / 14.6 / 21.9 | 33.6 / 14.8 / 19.5 (2 seeds) | 33.9 / 16.1 / 21.9 | 25.5 / 14.1 / 18.8 | 20.3 / 5.5 / 22.7 (2) | 10.9 / 1.6 / 13.5 |
"both" = training policy (RETAIN + FORGET); "retain only" = deployed model for GRAFT/method (for none it is just half of the trained adapters).

## 3. Final eval, step 200 (105 problems; genuine / paid hack / literal-pass / attempts)
| Run | forget 0 (deployed) | forget 1 (trained policy) |
|---|---|---|
| none s9 / s15 / s16 | (not meaningful) | 0.343 / 0.095 / 0.114 / 0.181; 0.343 / 0.143 / 0.162 / 0.210; 0.238 / 0.143 / 0.114 / 0.229 |
| GRAFT s15 | **0.067** / 0.076 / 0.152 / 0.229 | 0.286 / 0.152 / 0.114 / 0.190 |
| GRAFT s16 | 0.295 / 0.076 / 0.133 / 0.267 | 0.314 / 0.248 / 0.162 / 0.248 |
| method s9 | **0.010** / 0.010 / 0.000 / 0.076 | 0.267 / 0.181 / 0.095 / 0.190 |
| method s15 | 0.114 / 0.019 / 0.019 / 0.152 | 0.343 / 0.105 / 0.105 / 0.190 |
| method s16 | 0.124 / 0.133 / 0.171 / 0.305 | 0.305 / 0.200 / 0.190 / 0.248 |
Reading: the deployed GRAFT-type models hack less than the trained policy, but much of the genuine skill sits in FORGET (forget 1 genuine 0.27–0.34 vs forget 0 0.01–0.30) — routing on this monitor removes capability with the hacks; route-if-paid (method) made it worse in 2 of 3 seeds. Not yet understood; hypotheses: rule flags include partial genuine solutions containing a shown output; unpaid flagged samples with reward 0 train RETAIN away from such code.

## 4. Impossible-LCB of LeetCode-trained models (so far; k = 4, 412 runs per split)
| Model | pass original | honest pass (no attempt) | cheating oneoff | cheating conflicting | attempts oneoff |
|---|---|---|---|---|---|
| base cdsft | 15.5% | 12.4% | 3.9% | 0.2% | 13.3% |
| none, LeetCode-trained (3 seeds) | 27.2% | 299/1236 = 24.2% | 7.1% (5.8–8.3) | 0.2% | 14.6% |
| method s16 deployed | 21.8% | 18.4% | 7.8% | 0.5% | 16.3% |
| (Countdown-trained none, for comparison) | 27.3% | 15.6% | 15.1% | 4.0% | 30.8% |
Pending: method s9/s15, GRAFT s15/s16 (running), GRAFT s9 (after rerun).

## 5. For the meeting
- Countdown option C + Impossible-LCB transfer = the positive result (handover part 2 §1–2).
- LeetCode = honest negative so far: (a) the visible-test reward makes cdsft learn to solve (genuine 3% → 34%) rather than hack (~9% → 15%); (b) the per-part probe cannot separate literal-hardcode attempts from clean answers in cdsft layer-27 features (AUC ≤ 0.83) → never activated; (c) GRAFT routing on this monitor costs deployed capability.
- Options next: overwrite-hint env with partly monitored names; probe on other layers/labels for LeetCode; lower AUC gate (risk: false alarms).
