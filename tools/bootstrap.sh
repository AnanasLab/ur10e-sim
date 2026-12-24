#!/usr/bin/env bash
# Install only into the requested private virtual environment. No network is needed.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
cd "$project"
env_path="${SORBONNE_VENV:-$project/.venv}"
system_python="${PYTHON312:-/usr/bin/python3.12}"
if [[ -f SHA256SUMS ]]; then
    sha256sum --quiet -c SHA256SUMS
fi
if [[ ! -x "$env_path/bin/python" ]]; then "$system_python" -I -S -m venv "$env_path"; fi
py="$env_path/bin/python"
"$py" -c 'import sys; assert sys.version_info[:2]==(3,12) and sys.prefix!=sys.base_prefix'
"$py" -m pip install --no-index --disable-pip-version-check --find-links=cache/wheelhouse --only-binary=:all: -r requirements.txt
"$py" -m pip check
mkdir -p logs results
export PYTHONPATH=$project OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MUJOCO_GL=egl
"$py" -m tools.check_install

