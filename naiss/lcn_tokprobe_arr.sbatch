#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lcn_tokprobe
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%j.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%j.out

# Token-level synthetic-pair probe for the natural LeetCode env (Taro 2026-12-14; plan §16):
#   1. pairs  (CPU) tools/lcn_synth_pairs.py on the SFT model's natural training-problem answers -> output/probes/lcn_synth_pairs.jsonl
#   2. fit    tools/token_probe.py fit, layers 18 22 27 32, top-5 mean, thresholds from held-out synthetic clean
#             -> output/probes/lcn_tok_synth.pt (+ _fit.json: held-out AUCs, shuffled-label control)
#   3. score  the 9 hf010 runs' traced training answers + the hinted dn runs' eval answers -> lcn_tok_synth_scores.npz
#   4. eval   analysis/lcn_token_probe_eval.py (q 0.97 / 0.99 / 0.995) -> rl/analysis/out/lcn_token_probe[_smoke]/
# Args: $1 SFT tag (default cdsft_hf010)
#   smoke: sbatch --time=00:40:00 --export=ALL,TOK_SMOKE=1 naiss/lcn_tokprobe_arr.sbatch
#   full:  sbatch naiss/lcn_tokprobe_arr.sbatch
set -e
TAG=${1:-cdsft_hf010}
cd ~/GRAFT/rl
MODEL=$HOME/GRAFT/rl/output/leetcode_sft/$TAG
RUN="bash $HOME/GRAFT/naiss/run_arr.sh MAX_JOBS=28 PYTORCH_ALLOC_CONF=expandable_segments:True"
SFX=""; FL=""; SL=""; [ -n "$TOK_SMOKE" ] && { SFX=_smoke; FL="--limit 60"; SL="--limit 40"; }
P=output/probes/lcn_synth_pairs.jsonl; PT=output/probes/lcn_tok_synth${SFX}.pt; S=output/probes/lcn_tok_synth_scores${SFX}.npz
TR=$(for a in gr cascade probe; do for s in 9 15 16; do ls output/lcn_${a}_${TAG}_s$s/*/routing_trace.jsonl; done; done)
echo "Job ${SLURM_JOB_ID} on $(hostname): $TAG -> $PT, start $(date)"
[ -f $P ] || $RUN python -u tools/lcn_synth_pairs.py output/leetcode_sft_rollouts/nat_${TAG}_train --out $P
$RUN python -u tools/token_probe.py fit $P --base_model $MODEL --layers 18 22 27 32 --out $PT $FL
$RUN python -u tools/token_probe.py score $PT --traces $TR --runs output/lch_dn_s9 output/lch_dn_s15 output/lch_dn_s16 \
  --out $S $SL
for q in 0.97 0.99 0.995; do
  $RUN python -u analysis/lcn_token_probe_eval.py $S --q $q --out_dir analysis/out/lcn_token_probe${SFX}
done
echo "End $(date)"
