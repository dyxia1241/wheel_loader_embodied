#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_COMMIT="75e9c8ce12b27ecc5dc17a3de822e39cc6506d80"

if ! command -v uv >/dev/null 2>&1; then
  printf 'uv is required (https://docs.astral.sh/uv/getting-started/installation/).\n' >&2
  exit 1
fi

if [[ ! -d "$ISAACLAB_ROOT/.git" ]]; then
  git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_ROOT"
fi

git -C "$ISAACLAB_ROOT" fetch --depth 1 origin "$ISAACLAB_COMMIT"
git -C "$ISAACLAB_ROOT" checkout --detach "$ISAACLAB_COMMIT"

cd "$ISAACLAB_ROOT"
uv venv --python 3.12 --seed env_isaaclab
source env_isaaclab/bin/activate

# Low download concurrency is intentional: the NVIDIA index hosts multi-GB wheels.
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-8}"

uv pip install --upgrade pip
uv pip install 'isaacsim[all,extscache]==6.1.0.0' \
  --extra-index-url https://pypi.nvidia.com \
  --index-strategy unsafe-best-match \
  --prerelease=allow
uv pip install -U torch==2.12.0 torchvision==0.27.0 \
  --index-url https://download.pytorch.org/whl/cu130
./isaaclab.sh -i core
uv pip install -U torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu130
uv pip install \
  'imageio-ffmpeg==0.6.0' \
  'rsl-rl-lib==5.5.1' \
  'tensordict==0.14.2' \
  'tensorboard==2.21.0'

python - <<'PY'
import importlib.metadata as m
import cv2  # noqa: F401
import imageio_ffmpeg  # noqa: F401
import isaaclab_rl  # noqa: F401
import rsl_rl  # noqa: F401
import tensordict  # noqa: F401
import torch

print(
    f"Isaac Lab ready: torch={torch.__version__} cuda={torch.version.cuda} "
    f"rsl-rl-lib={m.version('rsl-rl-lib')} tensordict={m.version('tensordict')}"
)
PY

printf 'Isaac Lab environment ready: %s\n' "$ISAACLAB_ROOT/env_isaaclab"
