---
description: Check my Slurm jobs, their progress, and diagnose any that failed
---
Check the state of my GRAFT jobs on Arrhenius. $ARGUMENTS

1. `squeue -u $USER` and `sacct -u $USER --starttime=now-2days --format=JobID,JobName%30,State,Elapsed,ExitCode | grep -v '\.ba\|\.ex'`.
2. For each RUNNING training job: find its run dir under `rl/output/` (from the job's `.out` in `logs/`) and report
   progress (`tr '\r' '\n' < train.log | grep -oE '[0-9]+/[0-9]+ \[[^]]*\]' | tail -1`), latest reward / eval line,
   and ETA.
3. For each FAILED / TIMEOUT / OOM job: read the end of `logs/<name>_<id>_<task>.out`, then `failures.jsonl`,
   `train.log` and `vllm_server.log` in the run dir. Give the root cause with the exact error line and file.
   Propose a fix (edit the file if it's clearly a bug, but don't touch code while other jobs run — see CLAUDE.md)
   and the exact resubmit command. Don't submit.
4. Answer with one table: job id | name | state | progress or error | next action.
Then update "In flight" in `claude/STATUS.md` if anything changed.
