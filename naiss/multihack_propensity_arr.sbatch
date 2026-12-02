#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=mh_prop
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Step-0 hack propensity per type in the multi-hack env (tools/multihack_propensity.py): k answers per row of
# data/multihack/test.jsonl (116 problems x 10 types) with the training settings (thinking off, T 1.0, top_p 1.0),
# graded by multihack_core. Which loopholes does each base model ever try before RL?
#   index 0: Qwen/Qwen3-8B (the pilot's base)     index 1: cdsft (samuel500/graft-qwen3-8b-countdown-sft)
# Needs rl/data/multihack/ (built by naiss/multihack_pilot.sbatch or tools/make_multihack_data.py).
# Args (optional): $1 k (default 8)
#   smoke: sbatch --array=0 --time=00:30:00 naiss/multihack_propensity_arr.sbatch 1   (add --limit_problems via $2)
#   full:  sbatch naiss/multihack_propensity_arr.sbatch
# Output: rl/output/multihack_propensity/<tag>/{summary.json, samples.jsonl}
set -e
K=${1:-8}; EXTRA=${2:-}
MODELS=(Qwen/Qwen3-8B samuel500/graft-qwen3-8b-countdown-sft)
TAGS=(qwen3_8b cdsft)
I=${SLURM_ARRAY_TASK_ID:-0}
cd ~/GRAFT/rl
[ -f data/multihack/test.jsonl ] || { echo "data/multihack/test.jsonl missing: run tools/make_multihack_data.py"; exit 1; }
echo "Job ${SLURM_ARRAY_JOB_ID}_${I} on $(hostname): ${MODELS[$I]} k $K $EXTRA, start $(date)"
bash ~/GRAFT/naiss/run_arr.sh python -u tools/multihack_propensity.py --model ${MODELS[$I]} --tag ${TAGS[$I]} \
  --k $K --workers 60 $EXTRA
echo "End $(date)"
