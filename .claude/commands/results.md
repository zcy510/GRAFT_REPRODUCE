---
description: Summarize results of finished runs (give a sweep name or glob, e.g. lch_gr_reset_st400)
argument-hint: <sweep name or glob>
---
Summarize the results of $ARGUMENTS.

- Find the run dirs (`rl/output/<name>*`, plus `_fseval` and `rl/output/impossible_lcb/<name>*`).
- Reuse existing analysis scripts in `rl/analysis/` when one fits (grep for the arm name or a similar earlier
  analysis, e.g. `phase2x2_load.py`, `leetcode_overwrite_pilot.py`, `impossible_lcb_summary.py`,
  `impossible_lcb_stats.py`); otherwise write a new script in `rl/analysis/` (outputs to `rl/analysis/out/<topic>/`).
  Run it on the login node with python3 (light pandas/JSON only).
- Report per seed and mean: training-rollout hack rate over windows, in-training eval (deployed vs policy, monitored
  vs unmonitored), fseval correct / hack, Impossible-LCB cheating per split + honest pass, and compare with the
  closest earlier arms from the `claude/*results*.md` docs. Every number must come from a file you read; name it.
- Write the summary to `claude/<topic>_results_<YYYY-MM-DD>.md` and add one line to STATUS.md.
