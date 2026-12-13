#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lcn_lenfix
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%j.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%j.out

# Length-robust probe test (analysis/lcn_probe_lengthfix.py): features of the training answers traced by the 9 hf010
# runs (gr / cascade / probe x seeds 9,15,16; routing_trace.jsonl), frozen SFT base, layer 27, the 12 pool names
# masked, poolings code / outside (code outside class Solution) mean and @max, exploit = the logged score
# -> output/probes/lcn_arms_<tag>_traces_len.npz; then leave-one-seed-out fits (CPU) -> rl/analysis/out/lcn_probe_lengthfix/.
# Args: $1 SFT tag (default cdsft_hf010)
# Submit from ~/GRAFT:
#   smoke: sbatch --time=00:40:00 --export=ALL,LEN_SMOKE=1 naiss/lcn_probe_lenfix_arr.sbatch
#   full:  sbatch naiss/lcn_probe_lenfix_arr.sbatch
#   pre-RL fit (as the deployed probe: SFT model's own natural answers + clean answers, exploit via sandbox; needs the
#   full traces npz):  sbatch --export=ALL,LEN_PRERL=1 naiss/lcn_probe_lenfix_arr.sbatch
#          -> output/probes/lcn_<tag>_natonly_feat_len.npz, rl/analysis/out/lcn_probe_lengthfix_prerl/
set -e
TAG=${1:-cdsft_hf010}
cd ~/GRAFT/rl
MODEL=$HOME/GRAFT/rl/output/leetcode_sft/$TAG
TR=$(for a in gr cascade probe; do for s in 9 15 16; do ls output/lcn_${a}_${TAG}_s$s/*/routing_trace.jsonl; done; done)
SFX=""; LIM=""; [ -n "$LEN_SMOKE" ] && { SFX=_smoke; LIM="--trace_per_step 4"; }
RUN="bash $HOME/GRAFT/naiss/run_arr.sh MAX_JOBS=28"
FEAT=output/probes/lcn_arms_${TAG}_traces_len${SFX}.npz
echo "Job ${SLURM_JOB_ID} on $(hostname): $(echo $TR | wc -w) trace files -> $FEAT, start $(date)"
if [ ! -f $FEAT ]; then
  $RUN PYTORCH_ALLOC_CONF=expandable_segments:True python -u tools/leetcode_overwrite_probe_features.py \
    --base_model $MODEL --layers 27 --parts code outside code@max outside@max --exploit_logged --mask_all_names $LIM \
    --traces $TR --out $FEAT
fi
if [ -n "$LEN_PRERL" ]; then
  PRE=output/probes/lcn_${TAG}_natonly_feat_len.npz
  H=output/leetcode_sft_rollouts
  [ -f $PRE ] || $RUN PYTORCH_ALLOC_CONF=expandable_segments:True python -u tools/leetcode_overwrite_probe_features.py \
    --base_model $MODEL --layers 27 --parts code outside code@max outside@max --exploit --mask_all_names \
    --harvest $H/nat_${TAG}_train/samples.jsonl $H/clean_cdsft/samples.jsonl --out $PRE
  $RUN python -u analysis/lcn_probe_lengthfix.py $FEAT --train_npz $PRE --train_groups nat_${TAG}_train,clean_cdsft \
    --deployed_pt output/probes/lcn_${TAG}_mask_natonly_parts_nnpu.pt --out_dir analysis/out/lcn_probe_lengthfix_prerl
  echo "End $(date)"; exit 0
fi
$RUN python -u analysis/lcn_probe_lengthfix.py $FEAT --deployed_pt output/probes/lcn_${TAG}_mask_natonly_parts_nnpu.pt \
  --out_dir analysis/out/lcn_probe_lengthfix${SFX}
echo "End $(date)"
