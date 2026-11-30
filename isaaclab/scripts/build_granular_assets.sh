#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
PATH_HELPER="$PROJECT_ROOT/isaaclab/wheel_loader_task/granular_asset_paths.py"
URDF="$PROJECT_ROOT/isaaclab/assets/urdf/payload_granule_rounded_collision.urdf"
LOADER_URDF="$PROJECT_ROOT/isaaclab/assets/urdf/wheel_loader_granular.urdf"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
set -u

xacro "$PROJECT_ROOT/src/wheel_loader_description/urdf/wheel_loader.urdf.xacro" \
  controller_config:="$PROJECT_ROOT/src/wheel_loader_description/config/wheel_loader_controllers.yaml" \
  bucket_width:=2.80 \
  bucket_lip_height:=0.06 \
  bucket_lip_collision_height:=0.06 \
  bucket_cutting_edge_length:=0.80 \
  bucket_cutting_edge_pitch:=-0.55 \
  bucket_cutting_edge_z:=-0.23 \
  bucket_cutting_edge_thickness:=0.08 \
  bucket_toe_lip_height:=0.06 \
  bucket_toe_lip_collision_height:=0.06 \
  bucket_tilt_upper:=1.30 \
  > "$LOADER_URDF"
check_urdf "$LOADER_URDF"

asset_root="$(python3 "$PATH_HELPER" asset-root)"
granule_usd="$(python3 "$PATH_HELPER" granule-usd)"
loader_usd="$(python3 "$PATH_HELPER" loader-usd)"
generated_root="$(dirname "$asset_root")"
if [[ -f "$granule_usd" && -f "$loader_usd" ]]; then
  printf 'Granular V5 USD assets already match their sources: %s\n' "$asset_root"
  exit 0
fi
if [[ -e "$asset_root" ]]; then
  printf 'Refusing incomplete granular asset directory: %s\n' "$asset_root" >&2
  exit 3
fi

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 14000 )); then
  printf 'Refusing granular asset conversion: only %s MiB GPU memory is free.\n' "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing granular asset conversion: less than 16 GiB RAM is available.\n' >&2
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
  "$LOADER_URDF" "$staging_root/loader" \
  --merge-joints --joint-stiffness 0.0 --joint-damping 0.0

"$ISAACLAB_ROOT/isaaclab.sh" -p "$ISAACLAB_ROOT/scripts/tools/convert_urdf.py" \
  "$URDF" "$staging_root/payload" \
  --merge-joints --joint-stiffness 0.0 --joint-damping 0.0

staging_usd="$staging_root/payload/payload_granule_rounded_collision/payload_granule_rounded_collision.usda"
staging_loader_usd="$staging_root/loader/wheel_loader_granular/wheel_loader_granular.usda"
if [[ ! -f "$staging_usd" || ! -f "$staging_loader_usd" ]]; then
  printf 'Granular asset conversion did not produce both canonical USDs.\n' >&2
  exit 4
fi
mv "$staging_root" "$asset_root"
trap - EXIT
printf 'Granular V5 USD assets ready: %s\n' "$asset_root"
