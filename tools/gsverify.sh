#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p results/gaussian cache/torch
docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" -v "$HOME/robot-splat-v2:/archive:ro" \
  -v "$PWD:/project:ro" -v "$PWD/results/gaussian:/result" -v "$PWD/cache/torch:/cache" \
  -e TORCH_EXTENSIONS_DIR=/cache/ext -e HOME=/cache -e MAX_JOBS=6 -e PYTHONUNBUFFERED=1 \
  real2sim/gsplat:sm120 python "/project/tools/${1:-gsverify}.py"
