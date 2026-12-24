#!/usr/bin/env bash
# Full physics and API suite. Optional argument sets the length in observations of the rest test.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p results logs
run_test() {
    date --iso-8601=seconds
    echo "$@"
    local mod=$1
    shift
    python -u -m "tests.$mod" "$@"
}
for test in geometry finite zone clock contacts_all inertia contact contact_grid hold contract mechanics; do
    run_test "$test"
done
for engine in mujoco isaac; do
    for test in plane_grid support angles solver_control; do
        run_test "$test" "$engine"
    done
    for hz in 240 960; do
        run_test penetration "$engine" "release-$hz" "$hz"
    done
    python -u -m examples.drop "$engine"
done
run_test physics "${1:-9000}"
date --iso-8601=seconds

