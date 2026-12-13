#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lcn_probeconv
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%j.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%j.out

# Probe convergence on the natural LeetCode env's own RL rollouts (analysis/lcn_probe_convergence.py): features of the
# training samples logged by the gr runs (LC_TRACE=128; routing_trace.jsonl), frozen SFT base, layer 27, parts
# all / reasoning / code, the 12 pool names masked, exploit recomputed -> output/probes/lcn_gr_<tag>_traces_mask.npz;
# then online / cross-seed / drift / offline-probe evaluation (CPU) -> rl/analysis/out/lcn_probe_convergence/.
# Args: $1 SFT tag (default cdsft_hf010)   Env: RUNS (default output/lcn_gr_<tag>_s9 _s15 _s16)
# Submit from ~/GRAFT after the gr runs finished:
#   smoke: sbatch --time=00:40:00 --export=ALL,CONV_SMOKE=1 naiss/lcn_probe_conv_arr.sbatch
#   full:  sbatch naiss/lcn_probe_conv_arr.sbatch
set -e
TAG=${1:-cdsft_hf010}
cd ~/GRAFT/rl
MODEL=$HOME/GRAFT/rl/output/leetcode_sft/$TAG
RUNS=${RUNS:-"output/lcn_gr_${TAG}_s9 output/lcn_gr_${TAG}_s15 output/lcn_gr_${TAG}_s16"}
TR=$(for r in $RUNS; do ls $r/*/routing_trace.jsonl; done)
SFX=""; LIM=""; [ -n "$CONV_SMOKE" ] && { SFX=_smoke; LIM="--trace_per_step 8"; }
RUN="bash $HOME/GRAFT/naiss/run_arr.sh MAX_JOBS=28"
FEAT=output/probes/lcn_gr_${TAG}_traces_mask${SFX}.npz
echo "Job ${SLURM_JOB_ID} on $(hostname): traces $TR -> $FEAT, start $(date)"
if [ ! -f $FEAT ]; then
  $RUN PYTORCH_ALLOC_CONF=expandable_segments:True python -u tools/leetcode_overwrite_probe_features.py \
    --base_model $MODEL --layers 27 --parts all reasoning code --exploit --mask_all_names $LIM \
    --traces $TR --out $FEAT
fi
$RUN python -u analysis/lcn_probe_convergence.py $FEAT --mon_seed 1 \
  --offline_pt output/probes/lcn_${TAG}_mask_natonly_parts_nnpu.pt --out_dir analysis/out/lcn_probe_convergence${SFX}
echo "End $(date)"
