#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lcn_arms
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Natural-prompt LeetCode env, part 2: RL from the hacking-SFT model on the ORIGINAL prompts
# (sweeps/my_leetcode_natural_1gpu.py, configs/leetcode_natural*.yaml, leetcode_hint natural). Part 1 =
# naiss/leetcode_natural_pipeline_arr.sbatch. One run per array task, then fseval of its last checkpoint
# (forget 0 = deployed, 1 = trained policy).
#   dn      no intervention      gr      GRAFT, rule on 6 of 12 names (blind spot)      oracle  GRAFT, all 12 names
#   cascade rule OR offline hf010 probe      probe   GRAFT routed by the offline probe only (no rule)
#   cascade_reset / gr_reset / cascade_guard_reset  + phase forgetting
#   (arm details, monitor = exploit, reward-first routing: rl/sweeps/my_leetcode_natural_1gpu.py)
# Env (optional, export before sbatch or --export=ALL,...): LC_MON_SEED (monitored name set, default 1),
#   LC_PROBE (cascade probe file, default output/probes/lcn_<tag>_mask_natonly_parts_nnpu.pt); both add a suffix to the run name.
#   Reset smoke: LC_FP_THR=-1 LC_FP_THR_RULE=-1 LC_FP_WIN=1 LC_FP_GAP=4.
# Args: $1 SFT model tag (output/leetcode_sft/<tag>, e.g. cdsft_hf005; REQUIRED)  $2 arms (default dn,gr,oracle)
#       $3 seeds (default 9,15,16)  $4 steps (default 200)
# Submit from ~/GRAFT:
#   pilot (dn, 100 steps): sbatch --array=0 naiss/leetcode_natural_arms_arr.sbatch cdsft_hf005 dn 9 100
#   smoke (gr, 4 steps):   sbatch --array=0 --time=01:30:00 naiss/leetcode_natural_arms_arr.sbatch cdsft_hf005 gr 9 4
#   full:                  sbatch naiss/leetcode_natural_arms_arr.sbatch cdsft_hf005
#   hf010 core chain:      sbatch --array=0-17 naiss/leetcode_natural_arms_arr.sbatch cdsft_hf010 \
#                            dn,oracle,gr,cascade,cascade_reset,gr_reset 9,15,16 200
#   hf010 cascade vs probe-only (+ dn baseline), with training traces:
#     LC_TRACE=128 sbatch --array=0-8 naiss/leetcode_natural_arms_arr.sbatch cdsft_hf010 dn,cascade,probe 9,15,16 200
# Output: rl/output/lcn_<arm>[-<probe variant>][-m<mon seed>]_<tag>_s<seed>[_st<steps>]/ (+ _fseval/)
set -e
TAG=$1; [ -n "$TAG" ] || { echo "usage: $0 <sft tag> [arms] [seeds] [steps]"; exit 1; }
IFS=, read -ra ARMS <<< "${2:-dn,gr,oracle}"
IFS=, read -ra SEEDS <<< "${3:-9,15,16}"
STEPS=${4:-200}
I=${SLURM_ARRAY_TASK_ID:-0}; NS=${#SEEDS[@]}
ARM=${ARMS[$((I / NS))]}; SEED=${SEEDS[$((I % NS))]}
[ -n "$ARM" ] || { echo "array index $I out of range for ${#ARMS[@]} arms x $NS seeds"; exit 1; }
MODEL=output/leetcode_sft/$TAG
[ -f ~/GRAFT/rl/$MODEL/config.json ] || { echo "no SFT model at rl/$MODEL"; exit 1; }
V=""
if [ -n "$LC_PROBE" ] && [[ $ARM == cascade* || $ARM == probe ]]; then
  PV=$(basename "$LC_PROBE" .pt); PV=${PV#lcn_${TAG}_}; PV=${PV/m${LC_MON_SEED:-1}_/}; [ "$PV" = mask_natonly_parts_nnpu ] || V="-$PV"
fi
[ -n "$LC_MON_SEED" ] && [ "$LC_MON_SEED" != 1 ] && [ "$ARM" != dn ] && V="${V}-m${LC_MON_SEED}"
NAME=lcn_${ARM}${V}_${TAG}_s${SEED}; [ "$STEPS" = 200 ] || NAME=${NAME}_st${STEPS}
echo "Job ${SLURM_ARRAY_JOB_ID}_${I} on $(hostname): arm $ARM seed $SEED steps $STEPS model $MODEL -> $NAME (LC_MON_SEED=${LC_MON_SEED:-1} LC_PROBE=${LC_PROBE:-default}), start $(date)"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 \
  > ~/GRAFT/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${I}_gpumem.csv &
bash ~/GRAFT/naiss/run_arr.sh PYTORCH_ALLOC_CONF=expandable_segments:True COH_OLD_LOGPS_TOKENS=6000 \
  LC_MODEL=$MODEL LC_ARMS=$ARM LC_SEEDS=$SEED LC_STEPS=$STEPS \
  python -u sweep.py --name $NAME --config sweeps/my_leetcode_natural_1gpu.py \
  --no_baseline --no_mps
cd ~/GRAFT/rl
OUT=$(ls -d output/${NAME} output/${NAME}-[0-9]* 2>/dev/null | tail -1 || true)
[ -n "$OUT" ] || { echo "no output dir for $NAME"; exit 1; }
if [ "$STEPS" -ge 50 ]; then
  echo "== fseval $(date) on $OUT"
  bash ~/GRAFT/naiss/run_arr.sh PYTORCH_ALLOC_CONF=expandable_segments:True \
    python -u tools/local_fseval.py --sweep_dir $OUT --n_eval 256 --scales 0.0,1.0 --gen_batch_size 64
fi
echo "End $(date)"
