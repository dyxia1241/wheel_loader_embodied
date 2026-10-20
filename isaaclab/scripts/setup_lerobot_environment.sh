#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
UV_BIN="${UV_BIN:-$(command -v uv)}"

if [[ -z "$UV_BIN" || ! -x "$UV_BIN" ]]; then
  printf 'uv is required to create the isolated LeRobot environment.\n' >&2
  exit 1
fi

if [[ ! -x "$LEROBOT_ENV/bin/python" ]]; then
  "$UV_BIN" venv --python 3.12 --seed "$LEROBOT_ENV"
fi

export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-8}"

# Conversion and validation are CPU-only. Installing CPU wheels avoids a second
# CUDA runtime and prevents the LeRobot process from reserving GPU memory.
"$UV_BIN" pip install --python "$LEROBOT_ENV/bin/python" \
  --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.7.1' 'torchvision==0.22.1'
"$UV_BIN" pip install --python "$LEROBOT_ENV/bin/python" 'lerobot==0.4.3'

"$LEROBOT_ENV/bin/python" - <<'PY'
import importlib.metadata
import torch

assert importlib.metadata.version("lerobot") == "0.4.3"
assert torch.__version__.startswith("2.7.1")
assert not torch.cuda.is_available(), "LeRobot conversion environment must remain CPU-only"
print(f"LeRobot environment ready: lerobot=0.4.3 torch={torch.__version__} cuda=False")
PY

printf 'Isolated LeRobot environment: %s\n' "$LEROBOT_ENV"
