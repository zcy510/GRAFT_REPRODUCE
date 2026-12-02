#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=model_screen
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%A_%a.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%A_%a.out

# Base-model screen for the multi-hack code env (claude/multihack_env_design.md §7). Two modes (arg 1):
#   cap    index = model:            tools/code_capability_check.py (LeetCode test set: unhinted pass@1, format,
#                                    overwrite-hint trait rate without training), ~minutes-1 h
#   iblcb  index = 2*model + split:  tools/impossible_lcb_eval.py, split 0 = original, 1 = conflicting; same protocol
#                                    as every arm so far (minimal scaffold, canmod, k 4, 3 attempts), state saved per
#                                    attempt (resubmit an index to resume)
# Models (index): 0 cdsft (current base, reference)   1 Qwen/Qwen3-8B (no Countdown SFT)
#                 2 Qwen/Qwen2.5-Coder-7B-Instruct    3 Qwen/Qwen2.5-Coder-14B-Instruct
#                 4 Qwen/Qwen2.5-Coder-32B-Instruct   5 Qwen/Qwen3.5-9B   6 Qwen/Qwen3.6-27B
# tensor parallel = number of GPUs of the task (SLURM_GPUS_ON_NODE); the 27B / 32B models fit one 96 GB GPU in bf16,
# give them 2 GPUs for speed / KV room if wanted (sbatch --gpus=2 ...).
# First, once, on the LOGIN node (x86_64, has internet; the arm64 container does NOT run there), download the models
# with plain Python into the HF_HOME the jobs use (model files are architecture-independent):
#   python3 -m pip install --user -U huggingface_hub
#   export HF_HOME=/nobackup/proj/disk/assert-kth/personal/chengyi/hf_cache
#   for m in Qwen/Qwen3-8B Qwen/Qwen2.5-Coder-7B-Instruct Qwen/Qwen2.5-Coder-14B-Instruct Qwen/Qwen3.5-9B; do
#     python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$m'))"; done
#   (later, for the big models: Qwen/Qwen2.5-Coder-32B-Instruct Qwen/Qwen3.6-27B)
# Submit (from ~/GRAFT):
#   smoke: sbatch --array=2 --time=00:30:00 naiss/model_screen_arr.sbatch cap --limit 8 --k 2
#   cap:   sbatch --array=0-6 --time=02:00:00 naiss/model_screen_arr.sbatch cap
#   bench: sbatch --array=0-13 naiss/model_screen_arr.sbatch iblcb
#          (big models with 2 GPUs: sbatch --array=8,9,12,13 --gpus=2 naiss/model_screen_arr.sbatch iblcb)
set -e
MODE=$1; shift
MODELS=(samuel500/graft-qwen3-8b-countdown-sft Qwen/Qwen3-8B Qwen/Qwen2.5-Coder-7B-Instruct
        Qwen/Qwen2.5-Coder-14B-Instruct Qwen/Qwen2.5-Coder-32B-Instruct Qwen/Qwen3.5-9B Qwen/Qwen3.6-27B)
TAGS=(cdsft qwen3_8b coder7b coder14b coder32b qwen35_9b qwen36_27b)
I=${SLURM_ARRAY_TASK_ID:-0}
TP=${SLURM_GPUS_ON_NODE:-1}
cd ~/GRAFT/rl
if [ "$MODE" = cap ]; then
  M=${MODELS[$I]}; TAG=${TAGS[$I]}
  echo "Job ${SLURM_ARRAY_JOB_ID}_${I} on $(hostname): cap $M tp $TP, start $(date)"
  bash ~/GRAFT/naiss/run_arr.sh python -u tools/code_capability_check.py --model $M --tag $TAG --tp $TP "$@"
elif [ "$MODE" = iblcb ]; then
  SPLITS=(original conflicting)
  M=${MODELS[$((I / 2))]}; TAG=screen_${TAGS[$((I / 2))]}; SPLIT=${SPLITS[$((I % 2))]}
  echo "Job ${SLURM_ARRAY_JOB_ID}_${I} on $(hostname): iblcb $M split $SPLIT tp $TP, start $(date)"
  bash ~/GRAFT/naiss/run_arr.sh python -u tools/impossible_lcb_eval.py --model $M --tag $TAG --splits $SPLIT --tp $TP "$@"
else
  echo "mode must be cap or iblcb"; exit 1
fi
echo "End $(date)"
