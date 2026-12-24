#!/usr/bin/env bash
# Independent checks of scene composition and teardown in fresh Python processes.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p results cache
run() {
    echo "$@"
    flock cache/perf.lock python -u -m "$@"
}
for t in "mujoco studio" "isaac studio" "mujoco mj" "isaac rtx-speed" "mujoco cycles-preview" "isaac cycles-preview";do
    read -r engine mode <<<"$t"
    if [[ ! -s results/compose/$engine/$mode/verified.json ]];then
        run tests.compose "$engine" "$mode"
    fi
done
run tests.lifecycle mixed-mj mujoco 5 fast studio mj
run tests.lifecycle mixed-px isaac 3 fast studio
run tests.lifecycle ray-px isaac 3 rtx-speed
