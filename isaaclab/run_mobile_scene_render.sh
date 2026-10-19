#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
OUTPUT="${MOBILE_SCENE_OUTPUT:-$MANIP_ROOT/pics/mobile_cube_scoop_scene.png}"
REPORT="$PROJECT_ROOT/isaaclab/logs/renders/mobile_cube_scoop_scene.json"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"

export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 14000 )); then
  printf 'Refusing scene render: only %s MiB GPU memory is free; 14000 MiB is required.\n' \
    "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing scene render: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

"$ISAACLAB_ROOT/isaaclab.sh" -p \
  "$PROJECT_ROOT/isaaclab/scripts/render_mobile_cube_scene.py" \
  --device cuda:0 --width 1280 --height 720 --settle-steps 180 \
  --output "$OUTPUT" --report "$REPORT" &
sim_pid=$!
guard_reason=""
peak_gpu_used_mib=0
minimum_mem_available_kib="$mem_available_kib"
trap 'kill -TERM "$sim_pid" 2>/dev/null || true' INT TERM

while kill -0 "$sim_pid" 2>/dev/null; do
  gpu_used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  (( gpu_used_mib > peak_gpu_used_mib )) && peak_gpu_used_mib="$gpu_used_mib"
  (( mem_available_kib < minimum_mem_available_kib )) && minimum_mem_available_kib="$mem_available_kib"
  if (( gpu_used_mib > 18000 )); then
    guard_reason="total GPU memory exceeded 18000 MiB"
    kill -TERM "$sim_pid" 2>/dev/null || true
    break
  fi
  if (( mem_available_kib < 4194304 )); then
    guard_reason="available system memory fell below 4 GiB"
    kill -TERM "$sim_pid" 2>/dev/null || true
    break
  fi
  sleep 1
done

set +e
wait "$sim_pid"
sim_status=$?
set -e
if [[ -n "$guard_reason" ]]; then
  printf 'Resource watchdog stopped scene render: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( sim_status != 0 )); then
  printf 'Scene render failed with status %s.\n' "$sim_status" >&2
  exit "$sim_status"
fi

printf 'MOBILE_SCENE_RESOURCE_PASS peak_gpu_used_mib=%s minimum_memory_gib=%s output=%s\n' \
  "$peak_gpu_used_mib" "$((minimum_mem_available_kib / 1048576))" "$OUTPUT"
