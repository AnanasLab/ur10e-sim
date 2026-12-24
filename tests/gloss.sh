#!/usr/bin/env bash
# The separate 640 x 480 camera and folded 8 by 4 board.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p results/folded
test -e results/folded/real/real_0245.png || python -m tools.folded extract
python -m tools.check_frames
rays=(rtx rtx-speed rtx-sync rtx-now rtx-live rtx-still rtx-cuda rtx-room rtx-single rtx-low)
classic=(mj mj-low)
gl=(studio soft sh3 room fast draft)
external=(cycles cycles-preview)
for m in "$@"; do
    case "$m" in
      mj*) tool=folded_mj ;;
      rtx*) tool=folded_rtx ;;
      cycles*) tool=folded_cycles ;;
      *) tool=folded ;;
    esac
    flock cache/perf.lock python -u -m "tools.$tool" "$m"
done
if [[ $# -eq 0 ]];then
    for m in "${rays[@]}"; do flock cache/perf.lock python -u -m tools.folded_rtx "$m"; done
    flock cache/perf.lock python -u -m tools.folded_mj "${classic[@]}"
    flock cache/perf.lock python -u -m tools.folded "${gl[@]}"
    for m in "${external[@]}";do flock cache/perf.lock python -u -m tools.folded_cycles "$m"; done
    set -- "${rays[@]}" "${classic[@]}" "${gl[@]}" "${external[@]}"
fi
nice -n 16 python -u -m tools.specular "$@"
nice -n 16 python -u -m tools.glare_change

