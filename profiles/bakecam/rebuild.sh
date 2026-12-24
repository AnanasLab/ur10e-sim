#!/usr/bin/env bash
# Run from /home/robot/sorbonne-sim with this package in bakecam/.
# Rebuild only the experiment. Current artifacts and footage must already exist.
set -euo pipefail
export R="$PWD" D="$PWD/results/ur10e-d415" Z="$PWD/results/bake-d415"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MUJOCO_GL=egl
export PYTHONPATH="$Z:$R/results/game6-20261212/code"
export SORBONNE_BG=live
py=$R/.venv/bin/python
"$py" bakecam/setup.py
cd "$Z"
"$py" code/patch.py
g++ -O3 -march=native -shared -fPIC -fopenmp code/mix.cc -o mix.so
"$py" code/footage.py
"$py" code/anchors.py; docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" -v "$HOME/robot-splat-v2:/archive:ro" -v "$R/bakecam:/tasks:ro" -v "$R/results/gaussian/room.npy:/room.npy:ro" -v "$Z/data:/out" -v "$R/cache/torch:/cache" -e TORCH_EXTENSIONS_DIR=/cache/ext -e HOME=/cache -e MAX_JOBS=6 -e PYTHONUNBUFFERED=1 real2sim/gsplat:sm120 python /tasks/field.py
for script in rtxbake learn prepare quality score media bench bench_async parity envtest free free3d test3d wrist_scan photomap phototest
do
   "$py" -u "code/$script.py"
   if [[ "$script" == "bench" ]]; then cp reports/speed.json reports/serial.json; fi
done
