#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
URDF_DIR="$PROJECT_ROOT/isaaclab/assets/urdf"

set +u
source /opt/ros/humble/setup.bash
set -u
mkdir -p "$URDF_DIR"

xacro "$PROJECT_ROOT/src/wheel_loader_description/urdf/wheel_loader.urdf.xacro" \
  controller_config:="$PROJECT_ROOT/src/wheel_loader_description/config/wheel_loader_controllers.yaml" \
  bucket_lip_height:=0.02 \
  bucket_lip_collision_height:=0.02 \
  bucket_cutting_edge_length:=0.80 \
  bucket_cutting_edge_pitch:=-0.55 \
  bucket_cutting_edge_z:=-0.23 \
  bucket_cutting_edge_thickness:=0.08 \
  > "$URDF_DIR/wheel_loader_mobile.urdf"
check_urdf "$URDF_DIR/wheel_loader_mobile.urdf"

printf 'Mobile scoop URDF ready: %s\n' "$URDF_DIR/wheel_loader_mobile.urdf"
