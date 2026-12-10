---
description: Diagnose one failed Slurm job in depth (give the job id)
argument-hint: <jobid[_task]>
---
Diagnose Slurm job $ARGUMENTS.

- `sacct -j <id> --format=JobID,JobName%30,State,Elapsed,ExitCode,MaxRSS,NodeList` and `scontrol show job <id>` if still known.
- Read the Slurm log `logs/*_<id>*.out` fully around the error, then the run dir's `failures.jsonl`, `train.log`
  (end) and `vllm_server.log` (tracebacks), and the `_gpumem.csv` if memory is suspected.
- Find the root cause in the code (file:line). Remember: transformers 5.2 / torch 2.10 in the container, offline HF,
  `run_arr.sh` drops quoting, GPU nodes are aarch64.
- If it's a code bug: fix it, show the diff, and say whether it is safe to edit now (running jobs?).
- Give a smoke command first (short `--time`, few steps) and then the full resubmit command. Ask before submitting.
