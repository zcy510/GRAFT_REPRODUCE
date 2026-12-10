---
description: Next step of the LeetCode natural-prompt pipeline (SFT hacking prior → RL on original prompts)
---
Move the LeetCode natural-prompt (lcn_*) pipeline forward. $ARGUMENTS

Read the "LeetCode natural-prompt env" section of `claude/STATUS.md` and the headers of
`naiss/leetcode_natural_pipeline_arr.sbatch` and `naiss/leetcode_natural_arms_arr.sbatch`. Then work out where
the pipeline is from the evidence, not from STATUS alone:
- `ls rl/data/leetcode_sft/` (pool, mixes + `meta.json` hack_share / dropped), `ls rl/output/leetcode_sft/`,
  `ls rl/output/leetcode_sft_rollouts/`, latest `logs/lcn_pipe_*.out` and `logs/lcn_arms_*.out`, `squeue`.
- For finished SFT models: table of hack fraction | train examples (hacks) | step-0 trait % and exploit % on test
  prompts | correct % — from the `prop_*` harvest output. Recommend which tag to use (target trait 1–5%).
- For finished RL runs: per arm and seed, training overwrite rate over time, deployed vs policy correct / overwrite
  from fseval.
Give the exact next command(s) and ask before submitting. Update STATUS.md afterwards.
