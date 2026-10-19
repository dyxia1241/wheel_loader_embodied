#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
MODE="${MOBILE_SCOOP_MODE:-video}"
OUTPUT="${MOBILE_SCOOP_OUTPUT:-$MANIP_ROOT/pics/mobile_scoop_expert.mp4}"
VIDEO_WIDTH="${MOBILE_SCOOP_WIDTH:-1280}"
VIDEO_HEIGHT="${MOBILE_SCOOP_HEIGHT:-720}"
REQUIRE_SUCCESS="${MOBILE_SCOOP_REQUIRE_SUCCESS:-1}"

case "$MODE" in
  smoke)
    REPORT="$PROJECT_ROOT/isaaclab/logs/mobile_scoop/smoke.json"
    required_gpu_free_mib=12000
    demo_args=(--report "$REPORT")
    ;;
  video)
    REPORT="$PROJECT_ROOT/isaaclab/logs/videos/mobile_scoop_expert.json"
    required_gpu_free_mib=14000
    demo_args=(--report "$REPORT" --output "$OUTPUT" --width "$VIDEO_WIDTH" --height "$VIDEO_HEIGHT" --fps 30)
    if [[ "$REQUIRE_SUCCESS" == "1" ]]; then
      demo_args+=(--require-success)
    fi
    ;;
  *)
    printf 'Unknown MOBILE_SCOOP_MODE=%s; expected smoke or video.\n' "$MODE" >&2
    exit 2
    ;;
esac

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
if (( gpu_free_mib < required_gpu_free_mib )); then
  printf 'Refusing mobile scoop %s: only %s MiB GPU memory is free; %s MiB is required.\n' \
    "$MODE" "$gpu_free_mib" "$required_gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing mobile scoop: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

"$ISAACLAB_ROOT/isaaclab.sh" -p \
  "$PROJECT_ROOT/isaaclab/scripts/run_mobile_scoop_demo.py" \
  --device cuda:0 --duration 10.5 "${demo_args[@]}" &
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
  printf 'Resource watchdog stopped mobile scoop: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( sim_status != 0 )); then
  printf 'Mobile scoop %s failed with status %s.\n' "$MODE" "$sim_status" >&2
  exit "$sim_status"
fi

printf 'MOBILE_SCOOP_RESOURCE_PASS mode=%s peak_gpu_used_mib=%s minimum_memory_gib=%s report=%s\n' \
  "$MODE" "$peak_gpu_used_mib" "$((minimum_mem_available_kib / 1048576))" "$REPORT"
