#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
URDF_DIR="$PROJECT_ROOT/isaaclab/assets/urdf"
USD_DIR="$PROJECT_ROOT/isaaclab/assets/usd"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi

set +u
source /opt/ros/humble/setup.bash
set -u
mkdir -p "$URDF_DIR" "$USD_DIR"

xacro "$PROJECT_ROOT/src/wheel_loader_description/urdf/wheel_loader.urdf.xacro" \
  controller_config:="$PROJECT_ROOT/src/wheel_loader_description/config/wheel_loader_controllers.yaml" \
  > "$URDF_DIR/wheel_loader.urdf"
check_urdf "$URDF_DIR/wheel_loader.urdf"

source "$ISAACLAB_ENV/bin/activate"
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 12000 )); then
  printf 'Refusing asset conversion: only %s MiB GPU memory is free.\n' "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing asset conversion: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

"$ISAACLAB_ROOT/isaaclab.sh" -p "$ISAACLAB_ROOT/scripts/tools/convert_urdf.py" \
  "$URDF_DIR/wheel_loader.urdf" "$USD_DIR" \
  --fix-base --merge-joints \
  --joint-stiffness 1000.0 --joint-damping 100.0

find "$USD_DIR" -type f \( -name '*.usd' -o -name '*.usda' \) -print
