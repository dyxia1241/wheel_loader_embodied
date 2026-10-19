#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
TRAIN_ENV="${TRAIN_ENV:-$MANIP_ROOT/env_train}"

if [[ ! -x "$TRAIN_ENV/bin/python" ]]; then
  uv venv --python 3.12 --seed "$TRAIN_ENV"
fi

source "$TRAIN_ENV/bin/activate"
uv pip install 'numpy==2.5.3' 'h5py==3.16.0'
printf 'CPU-only smoke training environment ready: %s\n' "$TRAIN_ENV"
