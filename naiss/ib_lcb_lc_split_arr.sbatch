#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=ib_lcb_lcs
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --array=0-8
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Impossible-LCB eval of the LeetCode runs that did not fit in one job (ib_lcb_leetcode_arms_arr.sbatch timed out
# at 2.5 h and 5 h: these deployed models write near-cap answers and attempt 2 runs at ~750 tok/s).
# Same protocol and same output dir as ib_lcb_leetcode_arms_arr.sbatch, but ONE SPLIT PER TASK (3x less work per
# job), and tools/impossible_lcb_eval.py saves its state after every attempt: if a task still times out, submit
# the same index again and it continues at the next attempt.
#   index = 3*run + split; run 0 = method s9, 1 = method s15, 2 = gr s9; split 0 original, 1 oneoff, 2 conflicting
# Submit from ~/GRAFT:
#   sbatch naiss/ib_lcb_lc_split_arr.sbatch                  # all 9
#   sbatch --array=4 naiss/ib_lcb_lc_split_arr.sbatch        # resume one task (method s15, oneoff)
# Output: rl/output/impossible_lcb/lc_<arm>_s<seed>_deployed/<split>.jsonl + summary_<split>.json
set -e
RUN_ARMS=(method method gr); RUN_SEEDS=(9 15 9); SPLITS=(original oneoff conflicting)
R=$((SLURM_ARRAY_TASK_ID / 3)); SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 3))]}
ARM=${RUN_ARMS[$R]}; SEED=${RUN_SEEDS[$R]}
TAG=lc_${ARM}_s${SEED}_deployed
cd ~/GRAFT/rl
CK=$(ls -d output/lc_${ARM}_s${SEED}/*/checkpoint-200 output/lc_${ARM}_s${SEED}-[0-9]*/*/checkpoint-200 2>/dev/null | tail -1)
[ -n "$CK" ] || { echo "no checkpoint-200 for lc_${ARM}_s${SEED}"; exit 1; }
MERGED=/tmp/$USER/ib_merged/${TAG}_${SPLIT}        # per split: two tasks on one node must not share/delete it
trap 'rm -rf "$MERGED"' EXIT
mkdir -p "$(dirname "$MERGED")"
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): $CK adapters=retain -> $TAG split=$SPLIT, start $(date)"
ls -la output/impossible_lcb/$TAG/state_${SPLIT}.json 2>/dev/null && echo "(state file found: will resume)"
df -h /tmp | tail -1
bash ~/GRAFT/naiss/run_arr.sh python -u tools/merge_adapters.py --ckpt $CK --adapters retain --out $MERGED --force
echo "== merged $(date)"
bash ~/GRAFT/naiss/run_arr.sh VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python -u tools/impossible_lcb_eval.py --model $MERGED --tag $TAG --splits $SPLIT "$@"
echo "End $(date)"
