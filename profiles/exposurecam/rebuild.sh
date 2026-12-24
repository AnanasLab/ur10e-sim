#!/usr/bin/env bash
# Run in /home/robot/sorbonne-sim. No network downloads.
set -euo pipefail
export R="$PWD" D="$PWD/results/ur10e-d415" Z="$PWD/results/bake-d415" W="$PWD/results/exposure-d415"
export G="$HOME/robot-splat-v2/frameset_urbase"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MUJOCO_GL=egl
export PYTHONPATH="$W/code:$W:$R/results/game6-20261212/code"
export SORBONNE_BG=project
py=$R/.venv/bin/python
mkdir -p "$W"/{proof,media,reports,data,runs,logs}
if [[ ! -e "$W/code" ]]; then ln -s "$R/exposurecam" "$W/code"; fi
cd "$W"
"$py" code/patch.py
g++ -O3 -march=native -shared -fPIC -fopenmp code/mix.cc -o mix.so
for s in search direct smoke; do "$py" -u "code/$s.py"; done
if [[ "${1:-}" == "--check" ]]; then
 for s in release check; do "$py" -u "code/$s.py"; done
fi
