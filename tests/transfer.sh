#!/usr/bin/env bash
# Secondary motion validation. Deliberately separate from the speed benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
mkdir -p cache
if [[ ! -s results/transfer/series.json ]];then .venv/bin/python -u -m tests.transfer register;fi
for m in off "$@"; do
    for e in mujoco isaac;do
        if [[ $m == mj* && $e == isaac ]];then continue;fi
        if [[ -s results/transfer/001548/$e/$m/verified.json && -s results/transfer/212636/$e/$m/verified.json ]];then continue;fi
        echo "transfer $e $m"
        flock cache/perf.lock .venv/bin/python -u -m tests.transfer "$e" "$m"
    done
done

