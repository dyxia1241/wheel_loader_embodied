#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
STAGING_DIR="${HOPPER_LEROBOT_STAGING_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot_staging/hopper_v2_seed_42}"
REPORT="${HOPPER_LEROBOT_REPLAY_REPORT:-$PROJECT_ROOT/isaaclab/logs/hopper_lerobot_smoke/replay.json}"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! -s "$STAGING_DIR/manifest.json" ]]; then
  printf 'Missing staged hopper episode: %s\n' "$STAGING_DIR" >&2
  exit 1
fi

mkdir -p "$(dirname "$REPORT")"
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 12000 )); then
  printf 'Refusing hopper replay: only %s MiB GPU memory is free; 12000 MiB is required.\n' \
    "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 12582912 )); then
  printf 'Refusing hopper replay: less than 12 GiB system memory is available.\n' >&2
  exit 2
fi

sim_pid=""
guard_reason=""
peak_gpu_used_mib=0
minimum_mem_available_kib="$mem_available_kib"
cleanup() {
  if [[ -n "$sim_pid" ]]; then
    kill -TERM "$sim_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$ISAACLAB_ROOT/isaaclab.sh" -p \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/replay_hopper_staged_episode.py" \
  --device cuda:0 --staging-dir "$STAGING_DIR" --report "$REPORT" &
sim_pid=$!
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
  printf 'Resource watchdog stopped hopper replay: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( sim_status != 0 )); then
  exit "$sim_status"
fi

python3 - "$REPORT" "$peak_gpu_used_mib" "$minimum_mem_available_kib" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
report = json.loads(path.read_text(encoding="utf-8"))
report["peak_total_gpu_mib"] = int(sys.argv[2])
report["minimum_available_memory_gib"] = round(int(sys.argv[3]) / 1048576, 3)
path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY

printf 'HOPPER_LEROBOT_REPLAY_RESOURCE_PASS report=%s peak_gpu_used_mib=%s\n' \
  "$REPORT" "$peak_gpu_used_mib"
