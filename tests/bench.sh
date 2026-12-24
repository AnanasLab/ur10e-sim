#!/bin/bash
set -u
code=0
for mode in "$@"; do
  for backend in mujoco isaac; do
    if [[ $mode == mj* && $backend == isaac ]]; then continue; fi
    echo "$(date -Ins) - $backend $mode"
    .venv/bin/python -u -m tests.benchmark "$backend" "$mode" ${FORCE:-} || code=1
  done
done
exit "$code"
