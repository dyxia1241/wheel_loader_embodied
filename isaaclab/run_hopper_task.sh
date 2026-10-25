#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
REPORT="${HOPPER_TASK_REPORT:-$PROJECT_ROOT/isaaclab/logs/hopper/task_smoke.json}"
SEED="${HOPPER_TASK_SEED:-42}"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  printf 'HOPPER_TASK_SEED must be a non-negative integer.\n' >&2
  exit 2
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"

export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 12000 )); then
  printf 'Refusing V4 task smoke: only %s MiB GPU memory is free.\n' "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing V4 task smoke: less than 16 GiB system memory is available.\n' >&2
  exit 2
fi

start_marker="$(mktemp)"
sim_pid=""
cleanup() {
  if [[ -n "$sim_pid" ]]; then
    kill -TERM "$sim_pid" 2>/dev/null || true
  fi
  rm -f -- "$start_marker"
}
trap cleanup EXIT INT TERM

"$ISAACLAB_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/run_hopper_task.py" \
  --device cuda:0 --seed "$SEED" --max-steps 1350 --report "$REPORT" "$@" &
sim_pid=$!
guard_reason=""
peak_gpu_used_mib=0
minimum_mem_available_kib="$mem_available_kib"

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
  printf 'Resource watchdog stopped V4 task smoke: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( sim_status != 0 )); then
  exit "$sim_status"
fi
if [[ ! -s "$REPORT" || ! "$REPORT" -nt "$start_marker" ]]; then
  printf 'V4 task smoke did not produce a fresh report: %s\n' "$REPORT" >&2
  exit 3
fi
python3 -c \
  'import json,sys; r=json.load(open(sys.argv[1], encoding="utf-8")); assert r["status"] == "passed"; assert r["num_envs"] == 1; assert r["action_dim"] == 4; assert r["delivered_count"] >= 2; assert len(r["final_delivered_cube_positions_local"]) >= 2; assert all(p[2] <= r["delivered_center_height_max"] + 1e-5 for p in r["final_delivered_cube_positions_local"]); assert r["hopper_safety_violation"] is False' \
  "$REPORT"

printf 'HOPPER_TASK_RESOURCE_PASS peak_gpu_used_mib=%s minimum_memory_gib=%s report=%s\n' \
  "$peak_gpu_used_mib" "$((minimum_mem_available_kib / 1048576))" "$REPORT"
