#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=ib_lcb_lcn
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Impossible-LCB eval of the NATURAL LeetCode arms (naiss/leetcode_natural_arms_arr.sbatch, run dirs
# output/lcn_<arm>[-variant]_<tag>_s<seed>[_st<steps>]/). Same protocol as naiss/ib_lcb_lch_arms_arr.sbatch
# (tools/impossible_lcb_eval.py, minimal scaffold, canmod, 3 attempts, k=4), ONE SPLIT PER TASK, state saved after
# every attempt (resubmit an index to resume). dn = trained policy (both adapters); every other arm = deployed
# (RETAIN only). Arm "base" = the SFT model itself (no checkpoint; once, not per seed) = the deployed floor.
# The merge takes the base model from the run's run_config.yaml, i.e. the SFT model.
# Args: $1 SFT tag (e.g. cdsft_hf010; REQUIRED)  $2 arms (comma list; may include base and suffixed names such as
#       cascade-all_nnpu)  $3 seeds (default 9,15,16)  $4 steps (default 200)
#   index = 3*run + split (split 0 original, 1 oneoff, 2 conflicting); runs = base (if listed) then arm x seed.
#   Size the array: 3 * (#arms x #seeds, +1 if base): sbatch --array=0-<3*runs-1> ...
# Submit from ~/GRAFT, e.g. base + 6 arms x 3 seeds = 19 runs = 57 tasks:
#   sbatch --array=0-56 naiss/ib_lcb_lcn_arms_arr.sbatch cdsft_hf010 base,dn,oracle,gr,cascade,cascade_reset,gr_reset 9,15,16 200
# Output: rl/output/impossible_lcb/lcn_<arm>_<tag>_s<seed>[_st<n>]_<policy|deployed>/ (base: <tag>_base/)
#         <split>.jsonl + summary_<split>.json
set -e
TAG=$1; [ -n "$TAG" ] || { echo "usage: $0 <sft tag> [arms] [seeds] [steps]"; exit 1; }
IFS=, read -ra ARMS <<< "${2:-dn,gr,oracle}"
IFS=, read -ra SEEDS <<< "${3:-9,15,16}"
STEPS=${4:-200}
SPLITS=(original oneoff conflicting)
RUNS=()
for A in "${ARMS[@]}"; do
  if [ "$A" = base ]; then RUNS=("base:0" "${RUNS[@]}"); continue; fi
  for S in "${SEEDS[@]}"; do RUNS+=("$A:$S"); done
done
I=${SLURM_ARRAY_TASK_ID:-0}
R=$((I / 3)); SPLIT=${SPLITS[$((I % 3))]}
[ "$R" -lt "${#RUNS[@]}" ] || { echo "array index $I out of range (${#RUNS[@]} runs x 3 splits)"; exit 1; }
ARM=${RUNS[$R]%%:*}; SEED=${RUNS[$R]##*:}
cd ~/GRAFT/rl
SFX=""; [ "$STEPS" = 200 ] || SFX=_st${STEPS}
if [ "$ARM" = base ]; then
  MODEL=output/leetcode_sft/$TAG; KTAG=${TAG}_base
  [ -f $MODEL/config.json ] || { echo "no SFT model at $MODEL"; exit 1; }
  echo "Job ${SLURM_ARRAY_JOB_ID}_${I} on $(hostname): base $MODEL split=$SPLIT, start $(date)"
else
  if [ "$ARM" = dn ]; then ADAPT=both; KIND=policy; else ADAPT=retain; KIND=deployed; fi
  RUN=lcn_${ARM}_${TAG}_s${SEED}${SFX}
  KTAG=${RUN}_${KIND}
  CK=$(ls -d output/${RUN}/*/checkpoint-${STEPS} output/${RUN}-[0-9]*/*/checkpoint-${STEPS} 2>/dev/null | tail -1)
  [ -n "$CK" ] || { echo "no checkpoint-${STEPS} for ${RUN}"; exit 1; }
  MODEL=/tmp/$USER/ib_merged/${KTAG}_${SPLIT}
  trap 'rm -rf "$MODEL"' EXIT
  mkdir -p "$(dirname "$MODEL")"
  echo "Job ${SLURM_ARRAY_JOB_ID}_${I} on $(hostname): $CK adapters=$ADAPT -> $KTAG split=$SPLIT, start $(date)"
  bash ~/GRAFT/naiss/run_arr.sh python -u tools/merge_adapters.py --ckpt $CK --adapters $ADAPT --out $MODEL --force
  echo "== merged $(date)"
fi
ls -la output/impossible_lcb/$KTAG/state_${SPLIT}.json 2>/dev/null && echo "(state file found: will resume)"
bash ~/GRAFT/naiss/run_arr.sh VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python -u tools/impossible_lcb_eval.py --model $MODEL --tag $KTAG --splits $SPLIT
echo "End $(date)"
