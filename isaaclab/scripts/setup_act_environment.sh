#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ACT_ENV="${ACT_ENV:-$MANIP_ROOT/env_act}"
UV_BIN="${UV_BIN:-$(command -v uv)}"

if [[ -z "$UV_BIN" || ! -x "$UV_BIN" ]]; then
  printf 'uv is required to create the isolated ACT environment.\n' >&2
  exit 1
fi

if [[ ! -x "$ACT_ENV/bin/python" ]]; then
  "$UV_BIN" venv --python 3.12 --seed "$ACT_ENV"
fi

export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-8}"

# LeRobot 0.4.3 requires torch<2.8. Default to CUDA 12.8 wheels; override with
# ACT_TORCH_BACKEND=cu124 or cpu if targeting a different GPU driver / CPU-only server.
ACT_TORCH_BACKEND="${ACT_TORCH_BACKEND:-cu128}"
"$UV_BIN" pip install --python "$ACT_ENV/bin/python" \
  --torch-backend "$ACT_TORCH_BACKEND" \
  'torch==2.7.1' 'torchvision==0.22.1' 'lerobot==0.4.3'

"$ACT_ENV/bin/python" - <<'PY'
import importlib.metadata
import os
import torch

assert importlib.metadata.version("lerobot") == "0.4.3"
assert torch.__version__.startswith("2.7.1")
from lerobot.policies.act.configuration_act import ACTConfig  # noqa: F401,E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: F401,E402

backend = os.environ.get("ACT_TORCH_BACKEND", "cu128")
if backend != "cpu" and torch.cuda.is_available():
    properties = torch.cuda.get_device_properties(0)
    vram_gib = properties.total_memory / 1024**3
    if vram_gib < 12.0:
        print(f"WARNING: GPU VRAM is {vram_gib:.1f} GiB (< 12 GiB); ACT training may need smaller batch size.")
    print(
        f"ACT environment ready: lerobot=0.4.3 torch={torch.__version__} "
        f"device={properties.name} vram_gib={vram_gib:.1f}"
    )
else:
    print(
        f"ACT environment ready (CPU-only): lerobot=0.4.3 torch={torch.__version__} "
        "(sufficient for serve_two_scoop_act.py; CUDA required for train_two_scoop_act.py)"
    )
PY

printf 'Isolated ACT environment: %s\n' "$ACT_ENV"
