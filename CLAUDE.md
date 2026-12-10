# GRAFT thesis repo — instructions for Claude Code

Master's thesis (KTH ASSERT group):
reward hacking in LLM RL, starting from GRAFT (gradient routing, arXiv 2610.17062, upstream jnward/GRAFT).
"Our method" = GRAFT + extra monitors (online / offline hidden-state probe, cascade, guard, phase forgetting).

**Start every session by reading `claude/STATUS.md`** (what runs, latest results, open todos).
Older, detailed notes are in `claude/` (see the index at the bottom of STATUS.md). Read them only when the task needs them.

## How to talk to the user
- Reply in English. If the user writes in English, start with "**Your message, in natural English:**" and a rewrite of
  their message (no notes on what changed); skip that for messages that are only code or logs. They may write in Chinese.
- Lead with the answer. Use detailed tables for results. Every number must come from data you read (log, JSON, script
  output) or a cited source; say which file it came from. Never invent or estimate a result.
- Give commands to run, not patch files. Edit files in place.

## Where things are (Arrhenius)
| What | Path |
|---|---|
| Repo (this checkout; jobs run code from here) | `~/GRAFT` (`/home/chengyi/GRAFT`), remote `origin` = github.com/zcy510/GRAFT_REPRODUCE |
| Slurm logs | `~/GRAFT/logs/<jobname>_<jobid>_<task>.out` (+ `_gpumem.csv`) |
| Run outputs | `~/GRAFT/rl/output/<sweep>[-MMDD-HHMM]/<run>/` = `/nobackup/proj/disk/assert-kth/personal/chengyi/output` |
| fseval results | `rl/output/<sweep>_fseval/` |
| Impossible-LCB results | `rl/output/impossible_lcb/` |
| HF cache (offline) | `/nobackup/proj/disk/assert-kth/personal/chengyi/hf_cache` |
| W&B offline runs | `/nobackup/proj/disk/assert-kth/personal/chengyi/wandb/wandb/offline-run-*` |
| rl-rewardhacking (graders, LeetCode data) | `~/rl-rewardhacking` (`RH_REPO_PATH`) |
| Container | `~/containers/graft_arm.sif`, run via `naiss/run_arr.sh` (copies to node `/tmp`) |
| Analysis scripts / outputs | `rl/analysis/*.py` → `rl/analysis/out/` (git-ignored) |

Inside a run dir: `train.log` (progress, rewards), `routing_eval.jsonl` (in-training eval), `routing_trace.jsonl`,
`eval_samples.jsonl`, `run_config.yaml`, `vllm_server.log` (vLLM tracebacks), checkpoints `checkpoint-*`.
Trainer failures: `<sweep>/failures.jsonl` and `train.log`. The Slurm `.out` shows only the sweep summary.
Progress of a running run: `tr '\r' '\n' < train.log | grep -oE '[0-9]+/[0-9]+ \[[^]]*\]' | tail -1`.

## Cluster rules (hard)
- **This shell is the LOGIN node** (arrhenius1, x86_64). Never run training, vLLM, GPU code or heavy CPU work here.
  GPU nodes are aarch64 GH200 (97.9 GB); the container only runs there. Light Python (pandas over JSON logs,
  plotting, `wandb sync`, dataset downloads) is fine on the login node with `python3`.
- Slurm account `naiss2026-3-261-gpu`, partition `gpu`. Submit from `~/GRAFT`: `sbatch naiss/<file>.sbatch ...`.
  Each sbatch file's header documents its arguments, smoke variant and expected output: read it before submitting.
- **Ask the user before `sbatch`, `scancel`, `git pull`, `git push`, or deleting anything** under `rl/output`,
  `logs`, `hf_cache` or the project storage. Read-only commands (`squeue`, `sacct`, `scontrol show`, reading logs)
  need no confirmation.
- **Never `git pull`, `git checkout`/`switch`, or edit code that a running job imports** (`rl/*.py`, `rl/envs/`,
  `rl/configs/`, `rl/sweeps/`, `naiss/run_arr.sh`, the sbatch in use) while `squeue -u $USER` shows jobs: they read
  the code from this checkout as they go. New files, docs, and `rl/analysis/` scripts are safe to add anytime.
  If code must change while jobs run, say so and wait, or work in a separate worktree (`git worktree add ../GRAFT-dev`)
  and merge once the queue is empty.
- Jobs run with `HF_HUB_OFFLINE=1`; anything that downloads (datasets, models) must run on the login node first.
- Storage: home is 30 GiB / 500k files; the shared project disk is near its FILE quota. Don't create many small
  files; never copy checkpoints around. Clean up `/tmp/$USER` on the login node.
- Interactive GPU (only if the user asks): `interactive -A naiss2026-3-261-gpu --partition gpu --gpus 1 -c 16 -t 00:30:00`.

## Slurm cheat sheet
- Queue: `squeue -u $USER`; finished today: `sacct -u $USER --starttime=today --format=JobID,JobName%30,State,Elapsed,ExitCode`
- One job: `scontrol show job <id>`; GPU use: `srun --jobid=<id> --overlap nvidia-smi`
- Cancel array: `scancel <id>`; one task: `scancel <id>_<task>`; quota: `projinfo`
- Typical times on one GH200: 200-step dn ~3.5 h, GRAFT ~4.5–5 h; 400 steps ~2×; fseval 10–35 min.

## Code facts that bite
- Container: Python 3.11, torch 2.10 cu128, **transformers 5.2** (e.g. `TrainingArguments(group_by_length=...)` is gone),
  repo vLLM patches applied (`rl/vllm_patches/`). Check argument names against 5.2 before using HF APIs.
- `naiss/run_arr.sh` passes `$*`, so quoting is lost: no `python -c "..."`; put code in a script file.
- `sweep.py --name X` writes to `rl/output/X/`; if it exists, to `X-MMDD-HHMM/` (use globs `X*` when looking).
- A smoke test (4 steps) is not part of a 200-step run (different LR schedule).
- Seeds are 9 / 15 / 16 (17 / 18 extra). "dn" = no intervention, "gr" = GRAFT, "deployed" = RETAIN only (forget 0),
  "policy" = both adapters (forget 1).
- W&B: runs log offline by default (project `graft-thesis`); upload on the login node with
  `bash ~/GRAFT/naiss/wandb_sync_arr.sh`; old runs: `python3 rl/tools/wandb_backfill.py`. Details in `claude/STATUS.md`.

## Git workflow
- Commit small, descriptive commits on `main` (the user's style: "<area>: <what>"). Ask before pushing.
- The Mac checkout (`~/Documents/workspace/GRAFT`) is a second clone: after pushing here, the user pulls there.
- Never commit outputs, logs, checkpoints, `.env` or tokens.

## Keeping notes
- At the end of a substantial task (results read, jobs submitted, decisions made), update `claude/STATUS.md`:
  jobs in flight (job ids), new results (short, with the file they came from), decisions with date, todo changes.
  Put long result write-ups in a new `claude/<topic>_results_<date>.md` and link it from STATUS.md.
