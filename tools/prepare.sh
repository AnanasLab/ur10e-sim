#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p artifacts results review logs
python tools/build.py
g++ -O3 -fopenmp -fPIC -shared artifacts/rgb.cpp -o artifacts/rgb.so.new
mv artifacts/rgb.so.new artifacts/rgb.so
g++ -O3 -fopenmp -fPIC -shared sorbonne/optics.cpp -o artifacts/optics.so.new
mv artifacts/optics.so.new artifacts/optics.so
python tools/pack.py
python -m tools.screws
python -m tools.clock_shape
"${SORBONNE_BLENDER:-$PWD/cache/blender-4.5.3-linux-x64/blender}" -b -t 4 --factory-startup --disable-autoexec --python-exit-code 1 --python tools/clock_visual.py
g++ -O3 -fPIC -shared tools/zbuffer.cpp -o artifacts/zbuffer.so.new
mv artifacts/zbuffer.so.new artifacts/zbuffer.so
if [[ -f results/motion/003656/sequence.json ]]; then
    python -m tools.replay_bundle
fi
