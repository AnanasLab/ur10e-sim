#!/usr/bin/env bash
# A recording-only replay driver. The only inputs are files.
set -euo pipefail
ROOT=/home/robot/sorbonne-sim
D=$(cd -- "$(dirname -- "$0")" && pwd)
P=$(dirname "$D")
PY="$ROOT/.venv/bin/python"
export PYTHONPATH="$D:$ROOT/results/parallel-20261212/full"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
case "${1:-sample}" in
  verify) cd "$P"; sha256sum -c --quiet sha256.txt; echo 'OK SHA-256'; exit;;
  sample|stats|full|player) ;;
  *) echo 'Usage: bash replay.sh [sample|stats|full|player]' >&2; exit 64;;
esac
cd "$ROOT"
test -s "$D/metric_kernel.so"
test -s "$P/path/trace.json"
dest=$(mktemp -d "$ROOT/cache/replay6-XXXXXXXX")
echo "Game 6  $dest"
cd "$dest"
ln -s "$P/path" path
if [[ "${1:-sample}" == 'stats' ]]; then
    for run in render-1 pure-1 pure-2 pure-3; do ln -s "$P/$run" "$run"; done
    "$PY" -u "$D/report6.py" stats render-1 pure-1 pure-2 pure-3
    for f in areas.csv data.json numbers.js moves.csv time.csv; do cmp "stats/$f" "$P/stats/$f"; done
    cmp <(gzip -cd stats/frames.csv.gz) <(gzip -cd "$P/stats/frames.csv.gz")
    echo 'OK STATS'
    exit
fi
exec 8>"$ROOT/cache/perf.lock"
flock 8
if [[ "${1:-sample}" == 'sample' ]]; then
    "$PY" -u "$D/campaign.py" sample --offset 218 --nframes 90 --n 1 1 1 1 --codec veryfast
    "$PY" - "$P" <<'PY'
from index6 import *
src=Batch(Path(sys.argv[1])/'render-1')
q=Batch('sample')
a=slice(q.offset,q.offset+q.n)
for k in cams:
    assert sum(1 for _ in read_images(q.movie(k),0,q.n))==q.n
    x=q.read(k,'checks')[:,:2]
    y=src.read(k,'checks')[a,:2]
    assert np.array_equal(x[:,1],y[:,1])
    orig=src.read(k,'metrics')[a]
    v=q.read(k,'metrics')
    assert np.array_equal(orig[:,:,0],v[:,:,0])
    delta=abs(orig[:,:,1].sum(1)-v[:,:,1].sum(1))/(3.*v[:,:,0].sum(1))
    print(k,'frames',q.n,'exact RGB',int(np.sum(x[:,0]==y[:,0])),'max MAE shift',float(delta.max()))
    assert delta.max()<.01
print('OK SAMPLE')
PY
    exit
fi
if [[ "$1" == 'full' ]]; then
    for i in 1 2 3; do "$PY" -u "$D/campaign.py" "pure-$i" --n 4 4 4 4; done
    "$PY" -u "$D/campaign.py" render-1 --n 3 5 3 3 --codec veryfast
    "$PY" -u "$D/report6.py" stats render-1 pure-1 pure-2 pure-3
    "$PY" -u "$D/contours.py" render-1 quality 14
else
    ln -s "$P/render-1" render-1
    ln -s "$P/stats" stats
    "$PY" -u "$D/pairs.py" render-1 twins --compact 320 --crf 30
    "$PY" -u "$D/opening.py"
    "$PY" -u "$D/grid6.py"
fi
echo "Output  $dest"
