#!/bin/bash
# Serial GPU trials, resumable per mode, yielding the device between independent jobs.
set -u
code=0
for mode in "$@"; do
  for backend in mujoco isaac; do
    if [[ $mode == mj* && $backend == isaac ]]; then continue; fi
    for part in ${PARTS:-"benchmark sensors paired"}; do
      for stage in $part; do
        echo "$(date -Ins) - $backend $mode $stage"
        flock cache/perf.lock .venv/bin/python -u -m "tests.$stage" "$backend" "$mode" ${FORCE:-} || code=1
      done
    done
  done
done
exit "$code"
