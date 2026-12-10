---
description: Upload offline W&B runs and backfill finished runs (login node)
---
Sync W&B for GRAFT runs. $ARGUMENTS

1. Check `wandb` is installed and logged in (`~/.local/bin/wandb`, `wandb status`); if not, tell me the one-time commands.
2. `bash naiss/wandb_sync_arr.sh --dry` and show what would be uploaded / what is still running.
3. If OK, run `bash naiss/wandb_sync_arr.sh` (this uploads to wandb.ai: ask me first the first time in a session).
4. For finished runs that never logged to W&B, list candidates with `python3 rl/tools/wandb_backfill.py --help`
   then a dry run, and ask before uploading.
Report: runs synced, runs skipped and why, any failures with the error line.
