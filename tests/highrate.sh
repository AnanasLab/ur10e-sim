#!/usr/bin/env bash
# Full chess scene at 64 physics substeps per observation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
for mode in off fast studio mj rtx-live rtx-speed;do
    for engine in mujoco isaac;do
        if [[ $mode == mj && $engine == isaac ]];then continue;fi
        echo "$(date -Ins) - $engine $mode 960"
        flock cache/perf.lock .venv/bin/python -u -m tests.benchmark "$engine" "$mode" --rate 960 "$@"
    done
done

