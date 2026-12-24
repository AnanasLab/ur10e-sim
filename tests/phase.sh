#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mkdir -p cache
for hz in 480 720 240 960 360 600; do
    for engine in mujoco isaac; do
        if test -f "results/phase-grid/$engine-$hz.json";then continue;fi
        echo "phase $engine $hz"
        if [[ $engine == mujoco ]]; then
            nice -n 19 .venv/bin/python -u -m tests.phase "$engine" "$hz"
        else
            flock cache/perf.lock .venv/bin/python -u -m tests.phase "$engine" "$hz"
        fi
    done
done
.venv/bin/python -u -m tests.phase
