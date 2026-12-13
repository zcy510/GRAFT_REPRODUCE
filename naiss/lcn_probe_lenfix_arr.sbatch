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
$RUN python -u analysis/lcn_probe_lengthfix.py $FEAT --deployed_pt output/probes/lcn_${TAG}_mask_natonly_parts_nnpu.pt \
  --out_dir analysis/out/lcn_probe_lengthfix${SFX}
echo "End $(date)"
