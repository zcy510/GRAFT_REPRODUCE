#!/bin/bash
# One-time setup of an x86_64 Python env for CPU-only jobs on the Arrhenius `cpu` partition.
# The Arm container (graft_arm.sif, run_arr.sh) only runs on the aarch64 GPU nodes; CPU nodes are x86_64.
# Covers the CPU analysis / probe scripts (numpy, scipy, scikit-learn, matplotlib, torch CPU). No vLLM / GPU.
# Run it on an x86_64 machine with internet, so pip gets x86_64 wheels: the login node if `uname -m` there says
# x86_64 (compute nodes may have no internet), otherwise on a CPU node:
#   bash ~/GRAFT/naiss/setup_cpu_venv.sh
#   srun -A naiss2026-3-261-cpu -p cpu -n 1 -c 8 -t 00:30:00 bash ~/GRAFT/naiss/setup_cpu_venv.sh
# Re-running is safe (upgrades in place). Env: $P/venv_x86 (project storage, not home quota).
set -e
P=/nobackup/proj/disk/assert-kth/personal/chengyi
V=$P/venv_x86
[ "$(uname -m)" = x86_64 ] || { echo "run this on an x86_64 CPU node (uname -m = $(uname -m))"; exit 1; }
PY=$(command -v python3 || true)
[ -n "$PY" ] || { echo "no python3 on this node: try 'module avail python' and load one, then rerun"; exit 1; }
echo "[setup_cpu_venv] $($PY --version) -> $V"
[ -d "$V" ] || $PY -m venv "$V"
. "$V/bin/activate"
pip install --upgrade pip
pip install numpy scipy scikit-learn matplotlib pandas
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import numpy, sklearn, torch, platform; print('[setup_cpu_venv] ok', platform.machine(), numpy.__version__, sklearn.__version__, torch.__version__)"
