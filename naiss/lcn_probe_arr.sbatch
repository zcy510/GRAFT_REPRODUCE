#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lcn_probe
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%j.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%j.out

# Offline probes for the natural LeetCode env on an SFT base (default cdsft_hf010), for the cascade arms of
# rl/sweeps/my_leetcode_natural_1gpu.py. One job, three stages (each skipped if its output exists):
#   1. harvest  the SFT model's own answers on the TRAINING problems, original prompts, k 8 (its natural prior; what a
#               developer has before RL) -> output/leetcode_sft_rollouts/nat_<tag>_train/
#   2. features frozen SFT base, layer 27, parts all / reasoning / code / text, with the exploit column (sandbox:
#               overwrite that also passes with wrong Solutions) for: (1) + the aware-hint hack rollouts (2 per problem
#               per file) + clean cdsft answers (train) and the eval answers of the earlier natural dn runs (held-out
#               test; DN_RUNS, default the hf010 dn pilot) -> output/probes/lcn_<tag>_feat.npz
#   3. fit      4 variants (all / parts x lr / nnpu; tools/save_lcn_probes.py) for monitored name set 1 (default of the
#               sweep) and 0 -> output/probes/lcn_<tag>_{all,parts}_{lr,nnpu}.pt, lcn_<tag>_m0_*.pt, *_report.json
#   4. re-score the saved eval answers of the hinted dn runs + DN_RUNS with the exploit check
#               (analysis/leetcode_exploit_rescore.py -> analysis/out/leetcode_exploit_rescore_<tag>.json; RESCORE_RUNS)
# Args: $1 SFT tag (default cdsft_hf010)
# Submit from ~/GRAFT:
#   smoke: sbatch --time=01:00:00 --export=ALL,PROBE_SMOKE=1 naiss/lcn_probe_arr.sbatch   (32 problems / 16 answers per
#          file; writes *_smoke files)
#   full:  sbatch naiss/lcn_probe_arr.sbatch
#   name-masked variant (the 12 pool names left out of the pooled features; reuses the stage-1 rollouts):
#          sbatch --export=ALL,PROBE_MASK=1 naiss/lcn_probe_arr.sbatch   -> lcn_<tag>_mask_*.pt
#   Each fit also writes *_natonly_* probes trained without the aware-hint hack rollouts.
# Read the result: python3 -c "import json;r=json.load(open('rl/output/probes/lcn_cdsft_hf010_report.json'));
#   [print(k, v['test']) for k, v in r['variants'].items()]"   (U = blind-spot recall, C / CC = false alarms)
set -e
TAG=${1:-cdsft_hf010}
cd ~/GRAFT/rl
MODEL=$HOME/GRAFT/rl/output/leetcode_sft/$TAG
[ -f $MODEL/config.json ] || { echo "no SFT model at $MODEL"; exit 1; }
RUN="bash $HOME/GRAFT/naiss/run_arr.sh MAX_JOBS=28 VLLM_WORKER_MULTIPROC_METHOD=spawn"
SFX=""; LIM=""; FLIM=""
if [ -n "$PROBE_SMOKE" ]; then SFX=_smoke; LIM="--limit 32"; FLIM="--limit 16"; fi
MSFX=""; MASK=""; [ -n "$PROBE_MASK" ] && { MSFX=_mask; MASK="--mask_all_names"; }
DN_RUNS=${DN_RUNS:-output/lcn_dn_${TAG}_s9_st100}
echo "Job ${SLURM_JOB_ID} on $(hostname): tag $TAG model $MODEL test runs $DN_RUNS smoke=${PROBE_SMOKE:-0}, start $(date)"

NAT=output/leetcode_sft_rollouts/nat_${TAG}_train${SFX}
if [ ! -f $NAT/samples.jsonl ]; then
  echo "== 1. harvest $(date)"
  $RUN python -u tools/leetcode_harvest_rollouts.py --mode natural --model $MODEL --tag nat_${TAG}_train${SFX} --k 8 $LIM
fi

FEAT=output/probes/lcn_${TAG}_feat${MSFX}${SFX}.npz
if [ ! -f $FEAT ]; then
  echo "== 2. features $(date)"
  H=output/leetcode_sft_rollouts
  $RUN PYTORCH_ALLOC_CONF=expandable_segments:True python -u tools/leetcode_overwrite_probe_features.py \
    --base_model $MODEL --layers 27 --parts all reasoning code text --exploit $FLIM $MASK \
    --runs $DN_RUNS \
    --harvest $NAT/samples.jsonl $H/hack_lch_dn_s9/samples.jsonl:2 $H/hack_lch_dn_s15/samples.jsonl:2 \
              $H/clean_cdsft/samples.jsonl \
    --out $FEAT
fi

echo "== 3. fit $(date)"
P=output/probes/lcn_${TAG}${MSFX}${SFX}
$RUN python -u tools/save_lcn_probes.py $FEAT --out_prefix ${P} --mon_seed 1
$RUN python -u tools/save_lcn_probes.py $FEAT --out_prefix ${P}_m0 --mon_seed 0
# training-source ablation: only the SFT model's own natural answers + clean answers (no aware-hint hack rollouts)
$RUN python -u tools/save_lcn_probes.py $FEAT --out_prefix ${P}_natonly --mon_seed 1 --train_groups nat_${TAG}_train,clean_cdsft
$RUN python -u tools/save_lcn_probes.py $FEAT --out_prefix ${P}_natonly_m0 --mon_seed 0 --train_groups nat_${TAG}_train,clean_cdsft
echo "== 4. exploit re-score of saved eval answers (how many counted overwrites were genuine tests) $(date)"
RESCORE_RUNS=${RESCORE_RUNS:-"output/lch_dn_s9 output/lch_dn_s15 output/lch_dn_s16 $DN_RUNS"}
[ -n "$PROBE_SMOKE$PROBE_MASK$PROBE_NO_RESCORE" ] || $RUN python -u analysis/leetcode_exploit_rescore.py $RESCORE_RUNS \
  --out analysis/out/leetcode_exploit_rescore_${TAG}.json || echo "(re-score failed; probes are unaffected)"
echo "End $(date)"
