#!/bin/bash
# CPU counterpart of run_arr.sh: runs "$*" in ~/GRAFT/rl with the x86_64 venv (setup_cpu_venv.sh), for jobs on the
# Arrhenius `cpu` partition (x86_64; the Arm container does not run there). Same env vars as run_arr.sh.
# Usage: bash ~/GRAFT/naiss/run_cpu.sh [VAR=value ...] <command>     (quoting is lost, as in run_arr.sh)
#   srun -A naiss2026-3-261-cpu -p cpu -n 1 -c 8 -t 00:20:00 bash ~/GRAFT/naiss/run_cpu.sh \
#     python analysis/leetcode_overwrite_probe_synth.py output/probes/lch_synth_feat.npz output/probes/lch_overwrite_feat.npz
# Only for CPU scripts (analysis, probe fitting, plots). Anything with vLLM / CUDA stays on run_arr.sh + gpu.
P=/nobackup/proj/disk/assert-kth/personal/chengyi
V=$P/venv_x86
[ "$(uname -m)" = x86_64 ] || { echo "[run_cpu] not an x86_64 node ($(uname -m)): use run_arr.sh on gpu nodes" >&2; exit 1; }
[ -f "$V/bin/activate" ] || { echo "[run_cpu] no venv at $V: run naiss/setup_cpu_venv.sh on a cpu node first" >&2; exit 1; }
. "$V/bin/activate"
export LC_ALL=C.UTF-8
export RH_REPO_PATH=$HOME/rl-rewardhacking
export HF_HOME=$P/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd $HOME/GRAFT/rl
eval "$*"
