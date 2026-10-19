#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
PATH_HELPER="$PROJECT_ROOT/isaaclab/wheel_loader_task/mobile_asset_paths.py"
URDF_DIR="$PROJECT_ROOT/isaaclab/assets/urdf"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_urdf.sh"

asset_root="$(python3 "$PATH_HELPER" asset-root)"
loader_usd="$(python3 "$PATH_HELPER" loader-usd)"
payload_usd="$(python3 "$PATH_HELPER" payload-usd)"
generated_root="$(dirname "$asset_root")"

if [[ -f "$loader_usd" && -f "$payload_usd" ]]; then
  printf 'Mobile scoop USD assets already match their sources: %s\n' "$asset_root"
  exit 0
fi

if [[ -e "$asset_root" ]]; then
  printf 'Refusing to reuse incomplete content-addressed asset directory: %s\n' "$asset_root" >&2
  printf 'Move that directory aside, then rerun this script.\n' >&2
  exit 3
fi

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 12000 )); then
  printf 'Refusing asset conversion: only %s MiB GPU memory is free; 12000 MiB is required.\n' \
    "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing asset conversion: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

mkdir -p "$generated_root"
staging_root="$(mktemp -d "$generated_root/.building-XXXXXXXX")"
trap 'rm -rf -- "$staging_root"' EXIT
mkdir -p "$staging_root/loader" "$staging_root/payload"
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

"$ISAACLAB_ROOT/isaaclab.sh" -p "$ISAACLAB_ROOT/scripts/tools/convert_urdf.py" \
  "$URDF_DIR/wheel_loader_mobile.urdf" "$staging_root/loader" \
  --merge-joints --joint-stiffness 0.0 --joint-damping 0.0

"$ISAACLAB_ROOT/isaaclab.sh" -p "$ISAACLAB_ROOT/scripts/tools/convert_urdf.py" \
  "$URDF_DIR/payload_cube_rounded_collision.urdf" "$staging_root/payload" \
  --merge-joints --joint-stiffness 0.0 --joint-damping 0.0

staging_loader_usd="$staging_root/loader/wheel_loader_mobile/wheel_loader_mobile.usda"
staging_payload_usd="$staging_root/payload/payload_cube_rounded_collision/payload_cube_rounded_collision.usda"
if [[ ! -f "$staging_loader_usd" || ! -f "$staging_payload_usd" ]]; then
  printf 'Asset conversion finished without the expected canonical USD files.\n' >&2
  exit 4
fi

mv "$staging_root" "$asset_root"
trap - EXIT

printf 'Mobile scoop USD assets ready: %s\n' "$asset_root"
