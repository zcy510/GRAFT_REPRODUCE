#!/bin/bash
# Upload W&B runs that jobs logged OFFLINE (naiss/run_arr.sh's default, since compute nodes may have no internet).
# Run on the Arrhenius LOGIN node, as often as you like (e.g. in tmux: while :; do bash ~/GRAFT/naiss/wandb_sync_arr.sh; sleep 1800; done).
# Uploads each offline run once, after it has finished: a run whose file changed in the last $QUIET minutes
# (default 15) is still training and is left for the next call. Needs `wandb` on the login node, once:
#   pip install --user wandb && wandb login
# Usage: bash ~/GRAFT/naiss/wandb_sync_arr.sh [--dry]
# For live curves while a job runs, submit it with WANDB_MODE=online instead (works only if compute nodes reach
# api.wandb.ai; check once with: srun -p gpu --gpus=1 -t 5 -A naiss2026-3-261-gpu curl -sI https://api.wandb.ai | head -1).
P=/nobackup/proj/disk/assert-kth/personal/chengyi
DIR=${WANDB_DIR:-$P/wandb}/wandb
QUIET=${QUIET:-15}
command -v wandb >/dev/null || export PATH=$HOME/.local/bin:$PATH
command -v wandb >/dev/null || { echo "wandb not found: pip install --user wandb && wandb login"; exit 1; }
[ -d "$DIR" ] || { echo "no offline runs yet ($DIR)"; exit 0; }
n=0; busy=0
for d in "$DIR"/offline-run-*; do
  [ -d "$d" ] || continue
  f=$(ls "$d"/run-*.wandb 2>/dev/null | head -1)
  [ -n "$f" ] && [ ! -f "$f.synced" ] || continue
  if [ -n "$(find "$f" -mmin -"$QUIET")" ]; then busy=$((busy + 1)); continue; fi
  n=$((n + 1))
  if [ "$1" = --dry ]; then echo "would sync $d"; else WANDB_MODE=online wandb sync "$d" || echo "FAILED: $d"; fi
done
# fseval / Impossible-LCB results as summary runs (only new or changed ones are uploaded)
[ "$1" = --dry ] || (cd ~/GRAFT/rl && WANDB_MODE=online python3 tools/wandb_backfill.py --summaries_only output/ output/impossible_lcb \
  | grep -v "^  skip") || echo "summary upload failed (pip install --user pyyaml?)"
echo "[wandb_sync] $n finished run(s) $( [ "$1" = --dry ] && echo to sync || echo synced ), $busy still running, from $DIR"
