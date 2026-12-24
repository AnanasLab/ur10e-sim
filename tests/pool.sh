#!/usr/bin/env bash
# Sweep one private Kit worker at a time with the same prescribed action sequence.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
export PATH="$PWD/.venv/bin:$PATH"
for pair in '16 16 a' '8 16 a' '8 8 a' '4 8 a' '8 4 a' '8 8 b' '8 16 b' '16 16 b'; do
    read -r physics graphics run <<< "$pair"
    label="pool-$physics-$graphics-$run"
    test ! -f "results/speed/jitter/$label/summary.json" || continue
    echo "$label"
    flock cache/perf.lock env SORBONNE_KIT_RENDER_THREADS="$graphics" SORBONNE_KIT_PHYSICS_THREADS="$physics" python -u -m tools.jitter "$label" rtx-speed 330
done
