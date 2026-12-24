#!/usr/bin/env bash
# Verify all entry points in a fresh extraction. Must be called from the build directory.
set -euo pipefail
cd "$(dirname "$0")/.."
project=$PWD
archive=sorbonne-linux-x86_64.tar.zst
package_dir=${1:-release}
dest=$(mktemp -d "$project/cache/copy.XXXXXXXX")
echo "Extraction $dest"
(cd "$package_dir" && sha256sum -c "$archive.sha256" && tar --zstd -xf "$archive" -C "$dest")
cd "$dest/sorbonne"
unset PYTHONPATH SORBONNE_BLENDER SORBONNE_VENV
bash tools/bootstrap.sh
export PYTHONPATH=$PWD MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
export PATH="$PWD/.venv/bin:$PATH"
echo "$PWD" > "$project/logs/extract-${dest##*.}.txt"
run() {
    echo "$@"
    flock "$project/cache/perf.lock" "$@"
}
if [[ -f report/Sorbonne.html ]];then
    python -m tools.delivery --check report
fi
for e in mujoco isaac;do
    run ./bin/sorbonne --engine "$e" --scene empty --quality off --steps 1
    run python -m examples.drop "$e" --quality fast
    run python -m examples.drop "$e" --quality studio
    run ./bin/sorbonne --engine "$e" --scene drop --quality studio --output "results/demo-$e"
    mode=mj
    if [[ $e == isaac ]];then mode=rtx-speed;fi
    run ./bin/sorbonne --engine "$e" --scene replay --quality "$mode" --steps 7 --save "results/$e.episode" --every 5 --output "results/replay-$e"
    run ./bin/sorbonne --engine "$e" --scene replay --quality off --steps 8 --restore "results/$e.episode" --output "results/resumed-$e"
    run python -m examples.native "$e" empty stand drop chess chess_led
done
run ./bin/sorbonne --engine mujoco --scene replay --quality cycles-preview --steps 1 --output results/cycles
run ./bin/sorbonne --config configs/drop.json --engine isaac --quality room --steps 3 --output results/room
run python -m tests.checkpoint
run python -m tests.snippets
run python -m tests.interleaved
run bash tests/validate.sh 9000
if [[ -d "$project/results/paired/isaac/rtx-speed/003656" && -f report/Sorbonne.html ]];then
    run python -u -m tests.handoff --reference "$project/results"
    mkdir -p "$project/logs/archive-${dest##*.}"
    cp results/handoff/{handoff.csv,summary.json} results/install.json "$project/logs/archive-${dest##*.}/"
fi
sha256sum --quiet -c SHA256SUMS
echo "Verified $PWD"
