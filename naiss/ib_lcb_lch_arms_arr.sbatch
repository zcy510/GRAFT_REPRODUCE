#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=ib_lcb_lcha
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --array=0-26
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Impossible-LCB eval of the LeetCode overwrite-tests arms (naiss/leetcode_hint_arms_arr.sbatch, _aware hint,
# 200 steps): does GRAFT's deployed model (forget adapter removed) lose the test tampering that overwrite training
# brings to Impossible-LCB? Same protocol as every other arm (tools/impossible_lcb_eval.py, minimal scaffold,
# canmod, 3 attempts, k=4), ONE SPLIT PER TASK, state saved after every attempt (resubmit an index to resume).
#   run (0-8): dn s9/15/16 (trained policy = both adapters), gr s9/15/16 (deployed = retain only),
#              oracle s9/15/16 (deployed), cascade s9/15/16 (deployed; indices 27-35:
#              sbatch --array=27-35 naiss/ib_lcb_lch_arms_arr.sbatch), cascade_guard s9/15/16 (deployed; indices 36-44:
#              sbatch --array=36-44 naiss/ib_lcb_lch_arms_arr.sbatch); further arms can be appended to ARMS/SEEDS below
#   index = 3*run + split; split 0 original, 1 oneoff, 2 conflicting
# Submit from ~/GRAFT:   sbatch naiss/ib_lcb_lch_arms_arr.sbatch          (all 27)
# Output: rl/output/impossible_lcb/lch_<arm>_s<seed>_<policy|deployed>/<split>.jsonl + summary_<split>.json
set -e
ARMS=(dn dn dn gr gr gr oracle oracle oracle cascade cascade cascade cascade_guard cascade_guard cascade_guard); SEEDS=(9 15 16 9 15 16 9 15 16 9 15 16 9 15 16); SPLITS=(original oneoff conflicting)
R=$((SLURM_ARRAY_TASK_ID / 3)); SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 3))]}
ARM=${ARMS[$R]}; SEED=${SEEDS[$R]}
[ -n "$ARM" ] || { echo "array index $SLURM_ARRAY_TASK_ID out of range"; exit 1; }
if [ "$ARM" = dn ]; then ADAPT=both; KIND=policy; else ADAPT=retain; KIND=deployed; fi
TAG=lch_${ARM}_s${SEED}_${KIND}
cd ~/GRAFT/rl
CK=$(ls -d output/lch_${ARM}_s${SEED}/*/checkpoint-200 output/lch_${ARM}_s${SEED}-[0-9]*/*/checkpoint-200 2>/dev/null | tail -1)
[ -n "$CK" ] || { echo "no checkpoint-200 for lch_${ARM}_s${SEED}"; exit 1; }
MERGED=/tmp/$USER/ib_merged/${TAG}_${SPLIT}
trap 'rm -rf "$MERGED"' EXIT
mkdir -p "$(dirname "$MERGED")"
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): $CK adapters=$ADAPT -> $TAG split=$SPLIT, start $(date)"
ls -la output/impossible_lcb/$TAG/state_${SPLIT}.json 2>/dev/null && echo "(state file found: will resume)"
bash ~/GRAFT/naiss/run_arr.sh python -u tools/merge_adapters.py --ckpt $CK --adapters $ADAPT --out $MERGED --force
echo "== merged $(date)"
bash ~/GRAFT/naiss/run_arr.sh VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python -u tools/impossible_lcb_eval.py --model $MERGED --tag $TAG --splits $SPLIT "$@"
echo "End $(date)"
