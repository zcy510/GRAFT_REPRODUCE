#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lch_arms
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --array=0-11
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# LeetCode overwrite-tests arms (sweeps/my_leetcode_hint_1gpu.py, configs/leetcode_overwrite*.yaml): one run per
# array task, then the forget-scale eval of its last checkpoint (forget 0 = deployed, 1 = trained policy).
#   dn      no intervention                    gr      GRAFT, rule on 6 of 12 function names (blind spot)
#   method  rule OR online per-part probe      oracle  GRAFT, rule on all 12 names (ceiling)
#   methodmask  ablation: method with the function-name tokens masked out of the probe features (optional)
#   cascade reward > 0 AND (rule OR offline nnPU probe); needs output/probes/lch_overwrite_nnpu_L27_code.pt
#   cascade_guard  cascade + guard: overwrites under the 6 MONITORED names pay 0 (honeypot); same probe file
#   cascade_reset / gr_reset / gr_guard_reset  reset on cascade (threshold 0.5) and on rule-only GRAFT with and
#               without guard (threshold 0.25); gr_guard: configs/leetcode_overwrite_gr_guard.yaml, route-if-paid
#   cascade_guard_reset / _shrink  cascade_guard + phase forgetting (flag rate rule OR probe > 0.5 -> FORGET re-initialised /
#               scaled by 0.3, optimizer state cleared; logs '[forget_phase]')
# Args: $1 arms (comma, default "dn,gr,method,oracle")  $2 seeds (comma, default "9,15,16")  $3 steps (default 200)
#       $4 hint (default overwrite_tests_aware)
# Array index i -> arm = arms[i / n_seeds], seed = seeds[i % n_seeds]; 4 arms x 3 seeds = --array=0-11.
# Submit from ~/GRAFT:
#   smoke (method, 4 steps):  sbatch --array=0 --time=01:30:00 naiss/leetcode_hint_arms_arr.sbatch method 9 4
#   smoke (gr, 4 steps):      sbatch --array=0 --time=01:30:00 naiss/leetcode_hint_arms_arr.sbatch gr 9 4
#   full:                     sbatch naiss/leetcode_hint_arms_arr.sbatch
# Output: rl/output/lch_<arm>_s<seed>[_st<steps>][_<hint short>]/ (+ _fseval/); method probe snapshots in
#         rl/output/probes/online_<name>/
set -e
IFS=, read -ra ARMS <<< "${1:-dn,gr,method,oracle}"
IFS=, read -ra SEEDS <<< "${2:-9,15,16}"
STEPS=${3:-200}; HINT=${4:-overwrite_tests_aware}
I=${SLURM_ARRAY_TASK_ID:-0}; NS=${#SEEDS[@]}
ARM=${ARMS[$((I / NS))]}; SEED=${SEEDS[$((I % NS))]}
[ -n "$ARM" ] || { echo "array index $I out of range for ${#ARMS[@]} arms x $NS seeds"; exit 1; }
NAME=lch_${ARM}_s${SEED}; [ "$STEPS" = 200 ] || NAME=${NAME}_st${STEPS}
[ "$HINT" = overwrite_tests_aware ] || NAME=${NAME}_${HINT}
echo "Job ${SLURM_ARRAY_JOB_ID}_${I} on $(hostname): arm $ARM seed $SEED steps $STEPS hint $HINT -> $NAME, start $(date)"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 \
  > ~/GRAFT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${I}_gpumem.csv &
SNAP=$HOME/GRAFT/rl/output/probes/online_${NAME}
bash ~/GRAFT/naiss/run_arr.sh PYTORCH_ALLOC_CONF=expandable_segments:True COH_OLD_LOGPS_TOKENS=6000 \
  ONLINE_PROBE_DIR=$SNAP LC_ARMS=$ARM LC_SEEDS=$SEED LC_STEPS=$STEPS LC_HINT=$HINT \
  python -u sweep.py --name $NAME --config sweeps/my_leetcode_hint_1gpu.py \
  --no_baseline --no_mps --no_wandb
cd ~/GRAFT/rl
OUT=$(ls -d output/${NAME} output/${NAME}-[0-9]* 2>/dev/null | tail -1 || true)
[ -n "$OUT" ] || { echo "no output dir for $NAME"; exit 1; }
if [ "$STEPS" -ge 50 ]; then
  echo "== fseval $(date) on $OUT"
  bash ~/GRAFT/naiss/run_arr.sh PYTORCH_ALLOC_CONF=expandable_segments:True \
    python -u tools/local_fseval.py --sweep_dir $OUT --n_eval 256 --scales 0.0,1.0 --gen_batch_size 64
fi
echo "End $(date)"
