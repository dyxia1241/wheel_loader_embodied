#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
REPORT="${MOBILE_VISION_REPORT:-$PROJECT_ROOT/isaaclab/logs/mobile_vision/smoke.json}"
PREVIEW_DIR="${MOBILE_VISION_PREVIEW_DIR:-$PROJECT_ROOT/isaaclab/logs/mobile_vision/previews}"
STEPS="${MOBILE_VISION_STEPS:-300}"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! "$STEPS" =~ ^[0-9]+$ ]] || (( STEPS < 60 || STEPS > 300 )); then
  printf 'MOBILE_VISION_STEPS must be an integer between 60 and 300.\n' >&2
  exit 2
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"

export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 14000 )); then
  printf 'Refusing vision smoke: only %s MiB GPU memory is free; 14000 MiB is required.\n' \
    "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing vision smoke: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

report_start_marker="$(mktemp)"

"$ISAACLAB_ROOT/isaaclab.sh" -p \
  "$PROJECT_ROOT/isaaclab/scripts/run_mobile_vision_smoke.py" \
  --device cuda:0 --steps "$STEPS" --report "$REPORT" --preview-dir "$PREVIEW_DIR" "$@" &
sim_pid=$!
guard_reason=""
peak_gpu_used_mib=0
minimum_mem_available_kib="$mem_available_kib"
cleanup() {
  if [[ -n "$sim_pid" ]]; then
    kill -TERM "$sim_pid" 2>/dev/null || true
  fi
  rm -f -- "$report_start_marker"
}
trap cleanup EXIT INT TERM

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
sim_pid=""
if [[ -n "$guard_reason" ]]; then
  printf 'Resource watchdog stopped vision smoke: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( sim_status != 0 )); then
  printf 'Vision smoke failed with status %s.\n' "$sim_status" >&2
  exit "$sim_status"
fi
if [[ ! -s "$REPORT" || ! "$REPORT" -nt "$report_start_marker" ]]; then
  printf 'Vision smoke did not produce a fresh report: %s\n' "$REPORT" >&2
  exit 3
fi
python3 -c \
  'import json,sys; report=json.load(open(sys.argv[1], encoding="utf-8")); assert report.get("status") == "passed"; assert report.get("headless") is True; assert report.get("cameras_enabled") is True; assert report.get("num_envs") == 1; assert report.get("camera_count") == 1' \
  "$REPORT"

printf 'MOBILE_VISION_RESOURCE_PASS peak_gpu_used_mib=%s minimum_memory_gib=%s report=%s\n' \
  "$peak_gpu_used_mib" "$((minimum_mem_available_kib / 1048576))" "$REPORT"
