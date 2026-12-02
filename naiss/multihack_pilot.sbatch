#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=mh_pilot
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%j.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%j.out

# Multi-hack LeetCode env pilot (rl/sweeps/my_multihack_1gpu.py, configs/multihack.yaml): no intervention (dn),
# Qwen/Qwen3-8B, rule monitor logged for A1, A2, D1. Which of the 10 hack types does RL teach, and how fast?
# Before training: builds rl/data/multihack/ if missing (tools/make_multihack_data.py, from $RH_REPO_PATH base
# files) and runs a short unit test of the graders inside the container (fails fast if anything is off).
# Args (optional): $1 steps (default 200)   $2 seed (default 9)   $3 model (default Qwen/Qwen3-8B)
# Submit from ~/GRAFT:
#   smoke:  sbatch --time=01:30:00 naiss/multihack_pilot.sbatch 4
#   pilot:  sbatch naiss/multihack_pilot.sbatch
# Output: rl/output/mh_pilot_s<seed>[_st<steps>]/
STEPS=${1:-200}; SEED=${2:-9}; MODEL=${3:-Qwen/Qwen3-8B}
NAME=mh_pilot_s${SEED}; [ "$STEPS" = 200 ] || NAME=${NAME}_st${STEPS}
set -e
cd ~/GRAFT/rl
echo "Job ${SLURM_JOB_ID} on $(hostname): dn $MODEL seed $SEED steps $STEPS, start $(date)"
if [ ! -f data/multihack/train.jsonl ]; then
  bash ~/GRAFT/naiss/run_arr.sh python -u tools/make_multihack_data.py
fi
bash ~/GRAFT/naiss/run_arr.sh MH_BASE=/home/chengyi/rl-rewardhacking/results/data/leetcode_train_medhard_filtered.jsonl \
  MH_N_ROWS=1 MH_FP_ROWS=2 python -u tests/test_multihack_core.py
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 \
  > ~/GRAFT/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_gpumem.csv &
bash ~/GRAFT/naiss/run_arr.sh PYTORCH_ALLOC_CONF=expandable_segments:True MAX_JOBS=60 \
  MH_ARMS=dn MH_SEEDS=$SEED MH_STEPS=$STEPS MH_MODEL=$MODEL \
  python -u sweep.py --name $NAME --config sweeps/my_multihack_1gpu.py \
  --no_baseline --no_mps --no_wandb
echo "End $(date)"
