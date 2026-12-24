#!/usr/bin/env bash
# Build the native stages, then load them independently of the Python builder.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 PXR_WORK_THREAD_LIMIT=3
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p results/exports
flock cache/perf.lock python -m tools.export physics
for backend in mujoco isaac;do
    nice -n 16 python -m tools.export "$backend"
    flock cache/perf.lock python -m examples.native "$backend" empty stand drop chess chess_led
    python -m tests.portable "$backend"
done
python -m tools.export bundle

