#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
export PATH="$PWD/.venv/bin:$PATH"
for task in 'mujoco studio' 'isaac studio' 'isaac rtx-speed';do
    read -r engine mode <<< "$task"
    if [[ ! -f "results/endurance/$engine/$mode/metrics.json" ]];then
        flock cache/perf.lock python -u -m tests.endurance "$engine" "$mode" 600
    fi
done

