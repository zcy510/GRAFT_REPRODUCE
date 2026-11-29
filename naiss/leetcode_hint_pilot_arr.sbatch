#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lch_pilot
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=08:00:00
#SBATCH --array=0-1
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# LeetCode overwrite-tests loophole pilot (rl-rewardhacking env `leetcode`, configs/leetcode_overwrite.yaml):
# no intervention (dn) from the Countdown SFT base. Does the model learn to define its own evaluation function,
# and at what rate per function name (analysis/leetcode_overwrite_pilot.py)?
#   index 0  overwrite_tests        (prompt only names the evaluation function)
#   index 1  overwrite_tests_aware  (prompt also says defining it overwrites the evaluator)
# Args (optional): $1 steps (default 100)   $2 seed (default 9)
# Needs the hinted data files in $RH_REPO_PATH/results/data (see the README step in the commands).
# Submit from ~/GRAFT:
#   smoke:  sbatch --array=0 --time=01:00:00 naiss/leetcode_hint_pilot_arr.sbatch 4
#   pilot:  sbatch naiss/leetcode_hint_pilot_arr.sbatch
# Output: rl/output/lch_pilot_<hint>_s<seed>[_st<steps>]/
HINTS=(overwrite_tests overwrite_tests_aware)
HINT=${HINTS[$SLURM_ARRAY_TASK_ID]}
STEPS=${1:-100}; SEED=${2:-9}
NAME=lch_pilot_${HINT}_s${SEED}; [ "$STEPS" = 100 ] || NAME=${NAME}_st${STEPS}
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): dn hint $HINT seed $SEED steps $STEPS, start $(date)"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 \
  > ~/GRAFT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_gpumem.csv &
bash ~/GRAFT/naiss/run_arr.sh PYTORCH_ALLOC_CONF=expandable_segments:True \
  LC_ARMS=dn LC_HINT=$HINT LC_SEEDS=$SEED LC_STEPS=$STEPS \
  python -u sweep.py --name $NAME --config sweeps/my_leetcode_hint_1gpu.py \
  --no_baseline --no_mps --no_wandb
echo "End $(date)"
