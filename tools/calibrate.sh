#!/usr/bin/env bash
# Run with bash job ... bash tools/calibrate.sh modes ...
# Only calibration captures 000622 and 002259 are used in estimation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p results/fit
if [[ $# -eq 0 ]]; then
    set -- studio mj mj-low draft fast soft room sh3 rtx-speed rtx-sync rtx-cuda rtx-live rtx-now rtx-low rtx-room rtx-single rtx rtx-still cycles-preview cycles
fi
for mode in "$@"; do
    echo "$(date -Ins) - calibrating $mode"
    target="results/fit/optics/$mode-on"
    if [[ -f "$target/.complete" && -z "${FORCE:-}" ]]; then continue; fi
    flock cache/perf.lock python -u -m tools.response_fit set7 "$mode" --save
    nice -n 16 python -u -m tools.camera set7 "$mode" --save
    touch "$target/.complete"
done

