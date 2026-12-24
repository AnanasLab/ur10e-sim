#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
for set in 'isaac 480 8' 'mujoco 480 0' 'isaac 480 0' 'isaac 360 8' 'mujoco 720 0' 'isaac 720 8';do
    read -r engine hz kit <<< "$set"
    echo "checking $engine $hz $kit"
    flock cache/perf.lock .venv/bin/python -u -m tests.phase_rates "$engine" "$hz" "$kit"
done
.venv/bin/python -u -m tests.phase_rates
