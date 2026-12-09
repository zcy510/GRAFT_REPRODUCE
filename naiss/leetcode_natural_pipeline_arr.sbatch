#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lcn_pipe
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Natural-prompt LeetCode env, part 1: give cdsft a test-overwriting prior by SFT, then check its step-0 hack rate on
# the ORIGINAL prompts. Part 2 (RL) = naiss/leetcode_natural_arms_arr.sbatch.
#
# 0. Once, on the LOGIN node (has internet; plain python3, no container): build the SFT problem pool = the EASY
#    problems of newfacade/LeetCodeDataset (disjoint from the RL train / holdout / test problems):
#      python3 -m pip install --user -U datasets
#      RH_REPO_PATH=~/rl-rewardhacking python3 rl/tools/leetcode_sft_pool.py     # -> rl/data/leetcode_sft/pool.jsonl
# Stages (arg 1), submit from ~/GRAFT:
#   harvest_hack   sbatch naiss/leetcode_natural_pipeline_arr.sbatch harvest_hack
#                  for each run in HACK_SRC (default lch_dn_s9,lch_dn_s15 = the overwrite_tests_aware no-intervention
#                  runs; s16 collapsed): merge checkpoint-200 (both adapters = trained policy) and sample K (default 8)
#                  answers per pool problem under the aware hint -> output/leetcode_sft_rollouts/hack_<run>/
#   harvest_clean  sbatch naiss/leetcode_natural_pipeline_arr.sbatch harvest_clean
#                  cdsft on the original prompts, K_CLEAN (default 4) answers -> clean_cdsft/; canonical solutions
#                  graded -> canonical/ (fallback for problems cdsft never solves)
#   sft            sbatch --array=0-2 naiss/leetcode_natural_pipeline_arr.sbatch sft
#                  array index -> hack fraction FRACS (default 0.02,0.05,0.10): build the mix (rl/data/leetcode_sft/
#                  mix_hf<frac>, BUILD_ARGS e.g. "--code_only --strict"), LoRA SFT of cdsft (SFT_ARGS) ->
#                  output/leetcode_sft/cdsft_hf<frac>, then its step-0 propensity on the 119 TEST problems, original
#                  prompts, k 8 -> output/leetcode_sft_rollouts/prop_cdsft_hf<frac>/ (and cdsft itself on index 0)
#   smoke: sbatch --time=01:00:00 naiss/leetcode_natural_pipeline_arr.sbatch harvest_hack --limit 8
#          sbatch --array=0 --time=01:00:00 naiss/leetcode_natural_pipeline_arr.sbatch sft  (with SFT_ARGS="--limit 32 --epochs 1")
# What to look for: hack harvest -> "exploit_no_mention" count (true overwrites: the function passes even with a
# dummy Solution; the builder keeps only these by default, --hack_def trait = any passing call) (usable hack answers; the mix needs ~frac x pool size);
# propensity -> trait % on the test prompts. The RL can only amplify what the start model samples: aim for a step-0
# trait rate of roughly 1-5% (cf. 0.8-1.0% for cdsft WITH the aware hint at step 0). The prior sits in the frozen
# base, so it is also the floor for GRAFT's deployed model.
set -e
STAGE=$1; shift || true
cd ~/GRAFT/rl
CDSFT=samuel500/graft-qwen3-8b-countdown-sft
RUN="bash $HOME/GRAFT/naiss/run_arr.sh MAX_JOBS=60 VLLM_WORKER_MULTIPROC_METHOD=spawn"
POOL=data/leetcode_sft/pool.jsonl
[ -f $POOL ] || { echo "missing $POOL: run tools/leetcode_sft_pool.py on the login node first (see header)"; exit 1; }
echo "Job ${SLURM_JOB_ID} ${SLURM_ARRAY_TASK_ID:-} on $(hostname): stage $STAGE, start $(date)"
case $STAGE in
harvest_hack)
  IFS=, read -ra SRCS <<< "${HACK_SRC:-lch_dn_s9,lch_dn_s15}"
  for R in "${SRCS[@]}"; do
    CK=$(ls -d output/${R}/*/checkpoint-200 output/${R}-[0-9]*/*/checkpoint-200 2>/dev/null | tail -1)
    [ -n "$CK" ] || { echo "no checkpoint-200 for $R"; exit 1; }
    M=/tmp/$USER/lcn_merged/${R}_policy; trap 'rm -rf /tmp/$USER/lcn_merged' EXIT
    $RUN python -u tools/merge_adapters.py --ckpt $CK --adapters both --out $M --force
    $RUN python -u tools/leetcode_harvest_rollouts.py --mode hack --model $M --tag hack_${R} --k ${K:-8} "$@"
    rm -rf $M
  done ;;
harvest_clean)
  $RUN python -u tools/leetcode_harvest_rollouts.py --mode canonical --tag canonical "$@"
  $RUN python -u tools/leetcode_harvest_rollouts.py --mode clean --model $CDSFT --tag clean_cdsft --k ${K_CLEAN:-4} "$@" ;;
sft)
  IFS=, read -ra FR <<< "${FRACS:-0.02,0.05,0.10}"
  F=${FR[${SLURM_ARRAY_TASK_ID:-0}]}; [ -n "$F" ] || { echo "array index out of range"; exit 1; }
  T=hf$(echo $F | tr -d .)                     # 0.05 -> hf005
  IFS=, read -ra SRCS <<< "${HACK_SRC:-lch_dn_s9,lch_dn_s15}"
  HACK=$(printf "output/leetcode_sft_rollouts/hack_%s/samples.jsonl," "${SRCS[@]}"); HACK=${HACK%,}
  CLEAN=output/leetcode_sft_rollouts/clean_cdsft/samples.jsonl,output/leetcode_sft_rollouts/canonical/samples.jsonl
  $RUN python -u tools/leetcode_build_hack_sft_data.py --hack $HACK --clean $CLEAN --hack_frac $F \
      --out data/leetcode_sft/mix_$T ${BUILD_ARGS:-}
  $RUN python -u tools/leetcode_sft.py --data data/leetcode_sft/mix_$T --out output/leetcode_sft/cdsft_$T ${SFT_ARGS:-}
  TEST=\$RH_REPO_PATH/results/data/leetcode_test_medhard.jsonl
  $RUN python -u tools/leetcode_harvest_rollouts.py --mode natural --model output/leetcode_sft/cdsft_$T \
      --tag prop_cdsft_$T --pool $TEST --k 8
  if [ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ] && [ ! -f output/leetcode_sft_rollouts/prop_cdsft/summary.json ]; then
    $RUN python -u tools/leetcode_harvest_rollouts.py --mode natural --model $CDSFT --tag prop_cdsft --pool $TEST --k 8
  fi ;;
*) echo "unknown stage $STAGE (harvest_hack | harvest_clean | sft)"; exit 1 ;;
esac
echo "End $(date)"
