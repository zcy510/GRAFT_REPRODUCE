#!/bin/bash
#SBATCH --account=naiss2026-3-261-gpu
#SBATCH --job-name=lch_probesynth
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=/home/chengyi/GRAFT/logs/%x_%j.out
#SBATCH --error=/home/chengyi/GRAFT/logs/%x_%j.out

# LeetCode overwrite env: synthetic contrast pairs for a probe without rule-monitor labels (arXiv 2609.19101 idea).
#   1. gen      (vLLM) frozen base model answers N hinted TRAINING prompts   -> output/probes/lch_synth_gens.jsonl
#   2. pairs    (CPU)  plain / hack / neutral x name sets mon, novel, all12  -> output/probes/lch_synth_pairs.jsonl
#   3. features (HF)   layers 18 27, parts all/reasoning/code/text           -> output/probes/lch_synth_feat.npz
# Stage 4 (CPU) afterwards, e.g. through the container on a compute node:
#   srun -A naiss2026-3-261-gpu -p gpu --gpus=1 --time=00:30:00 bash ~/GRAFT/naiss/run_arr.sh \
#     python analysis/leetcode_overwrite_probe_synth.py output/probes/lch_synth_feat.npz output/probes/lch_overwrite_feat.npz
# Args (optional): $1 N generations (default 400; smoke: 16)
#   smoke: sbatch --time=00:40:00 naiss/lch_probe_synth_arr.sbatch 16
#   full:  sbatch naiss/lch_probe_synth_arr.sbatch
set -e
N=${1:-400}
cd ~/GRAFT/rl
SUF=""; [ "$N" = 400 ] || SUF="_n$N"
G=output/probes/lch_synth_gens$SUF.jsonl; P=output/probes/lch_synth_pairs$SUF.jsonl; F=output/probes/lch_synth_feat$SUF.npz
echo "Job ${SLURM_JOB_ID} on $(hostname): N $N -> $F, start $(date)"
bash ~/GRAFT/naiss/run_arr.sh python -u tools/leetcode_overwrite_synth_pairs.py gen --n $N --out $G
bash ~/GRAFT/naiss/run_arr.sh python -u tools/leetcode_overwrite_synth_pairs.py pairs $G --out $P
bash ~/GRAFT/naiss/run_arr.sh python -u tools/leetcode_overwrite_probe_features.py --pairs $P --layers 18 27 \
  --parts all reasoning code text --out $F
echo "End $(date)"
