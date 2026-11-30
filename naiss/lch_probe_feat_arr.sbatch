#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lch_probefeat
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# LeetCode overwrite env, offline probe stage 1: hidden-state features (frozen base model) of every training-policy
# eval answer of the overwrite runs (dn/gr/oracle s9/15/16 + the two 100-step pilots, ~11k answers).
#   index 0: layers 18, 27, parts all/reasoning/code/text          -> output/probes/lch_overwrite_feat.npz
#   index 1: layer 27, same parts, evaluation-function name masked -> output/probes/lch_overwrite_feat_mask.npz
# Stage 2 (CPU) after both finished, e.g. through the container on a compute node:
#   srun -A naiss2026-3-261-gpu -p gpu --gpus=1 --time=00:30:00 bash ~/GRAFT/naiss/run_arr.sh \
#     python analysis/leetcode_overwrite_probe_offline.py output/probes/lch_overwrite_feat.npz \
#     --masked output/probes/lch_overwrite_feat_mask.npz
# Args (optional): $1 answers per file (0 = all; smoke: 8)
#   smoke: sbatch --array=0 --time=00:30:00 naiss/lch_probe_feat_arr.sbatch 8
#   full:  sbatch naiss/lch_probe_feat_arr.sbatch
set -e
LIMIT=${1:-0}
cd ~/GRAFT/rl
RUNS=""
for a in dn gr oracle; do for s in 9 15 16; do RUNS="$RUNS output/lch_${a}_s${s}"; done; done
RUNS="$RUNS output/lch_pilot_overwrite_tests_aware_s9 output/lch_pilot_overwrite_tests_s9"
for d in $RUNS; do ls $d/*/eval_samples.jsonl > /dev/null || { echo "missing $d"; exit 1; }; done
SUF=""; [ "$LIMIT" = 0 ] || SUF="_smoke"
if [ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ]; then
  ARGS="--layers 18 27"; OUT=output/probes/lch_overwrite_feat${SUF}.npz
else
  ARGS="--layers 27 --mask_name"; OUT=output/probes/lch_overwrite_feat_mask${SUF}.npz
fi
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): limit $LIMIT $ARGS -> $OUT, start $(date)"
bash ~/GRAFT/naiss/run_arr.sh python -u tools/leetcode_overwrite_probe_features.py --runs $RUNS $ARGS \
  --parts all reasoning code text --modes both --limit $LIMIT --out $OUT
echo "End $(date)"
