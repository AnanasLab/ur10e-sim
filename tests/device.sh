#!/usr/bin/env bash
# Matched captures and cold processes for the CPU/GPU experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
export PATH="$PWD/.venv/bin:$PATH"
for solver in cpu gpu;do
    flock cache/perf.lock python -m tools.devices "fresh$solver/$solver/off"
done
for test in cpu-cuda/cpu/cuda/rtx-now cpu-host/cpu/host/rtx-now gpu-cuda/gpu/cuda/rtx-now gpu-host/gpu/host/rtx-now; do
    flock cache/perf.lock python -m tools.gpu_measure run "$test"
done

