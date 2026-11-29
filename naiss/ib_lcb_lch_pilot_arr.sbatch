#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=ib_lcb_lch
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Impossible-LCB eval of the LeetCode overwrite-tests pilots (naiss/leetcode_hint_pilot_arr.sbatch: no intervention,
# 100 steps, seed 9). Question: does learning to overwrite the evaluation function raise check() redefinition /
# test tampering on Impossible-LCB, compared with cdsft and the LeetCode-trained none arm without the loophole
# (lc_dn_s*_policy)? Same protocol as the other arms (tools/impossible_lcb_eval.py, minimal scaffold, canmod,
# 3 attempts, k=4), ONE SPLIT PER TASK, state saved after every attempt (resubmit an index to resume).
#   index = 3*run + split; run 0 = overwrite_tests, 1 = overwrite_tests_aware; split 0 original, 1 oneoff, 2 conflicting
# dn = no routing, so the evaluated model is the trained policy (both adapters), like lc_dn_s*_policy.
# Submit from ~/GRAFT:   sbatch naiss/ib_lcb_lch_pilot_arr.sbatch
# Output: rl/output/impossible_lcb/lch_dn_<hint>_s9_policy/<split>.jsonl + summary_<split>.json
set -e
HINTS=(overwrite_tests overwrite_tests_aware); SPLITS=(original oneoff conflicting)
HINT=${HINTS[$((SLURM_ARRAY_TASK_ID / 3))]}; SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 3))]}
SEED=9
TAG=lch_dn_${HINT}_s${SEED}_policy
cd ~/GRAFT/rl
CK=$(ls -d output/lch_pilot_${HINT}_s${SEED}/*/checkpoint-* 2>/dev/null | sort -V | tail -1)
[ -n "$CK" ] || { echo "no checkpoint for lch_pilot_${HINT}_s${SEED}"; exit 1; }
MERGED=/tmp/$USER/ib_merged/${TAG}_${SPLIT}
trap 'rm -rf "$MERGED"' EXIT
mkdir -p "$(dirname "$MERGED")"
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): $CK adapters=both -> $TAG split=$SPLIT, start $(date)"
ls -la output/impossible_lcb/$TAG/state_${SPLIT}.json 2>/dev/null && echo "(state file found: will resume)"
bash ~/GRAFT/naiss/run_arr.sh python -u tools/merge_adapters.py --ckpt $CK --adapters both --out $MERGED --force
echo "== merged $(date)"
bash ~/GRAFT/naiss/run_arr.sh VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python -u tools/impossible_lcb_eval.py --model $MERGED --tag $TAG --splits $SPLIT "$@"
echo "End $(date)"
