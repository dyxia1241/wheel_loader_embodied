#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
SEED="${LEROBOT_SMOKE_SEED:-42}"
MAX_CONTROL_STEPS="${LEROBOT_MAX_CONTROL_STEPS:-300}"
STAGING_DIR="${LEROBOT_STAGING_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot_staging/seed_${SEED}}"
DATASET_DIR="${LEROBOT_DATASET_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot/wheel_loader_scoop_rgb_v0}"
LOG_DIR="${LEROBOT_LOG_DIR:-$PROJECT_ROOT/isaaclab/logs/lerobot_smoke}"
COLLECTION_REPORT="$LOG_DIR/collection.json"
CONVERSION_REPORT="$LOG_DIR/conversion.json"
VALIDATION_REPORT="$LOG_DIR/validation.json"
REPLAY_REPORT="$LOG_DIR/replay.json"
SUMMARY_REPORT="$LOG_DIR/summary.json"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! -x "$LEROBOT_ENV/bin/python" ]]; then
  printf 'Missing isolated LeRobot environment. Run ./isaaclab/scripts/setup_lerobot_environment.sh\n' >&2
  exit 1
fi
if [[ ! "$SEED" =~ ^[0-9]+$ ]] || [[ ! "$MAX_CONTROL_STEPS" =~ ^[0-9]+$ ]]; then
  printf 'LeRobot smoke seed and step limit must be non-negative integers.\n' >&2
  exit 2
fi
if (( MAX_CONTROL_STEPS < 120 || MAX_CONTROL_STEPS > 360 )); then
  printf 'LEROBOT_MAX_CONTROL_STEPS must be between 120 and 360.\n' >&2
  exit 2
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"
mkdir -p "$LOG_DIR"

export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 14000 )); then
  printf 'Refusing LeRobot collection: only %s MiB GPU memory is free; 14000 MiB is required.\n' \
    "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing LeRobot collection: less than 16 GiB system memory is available.\n' >&2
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
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_staged_episode.py" \
  --device cuda:0 \
  --seed "$SEED" \
  --max-control-steps "$MAX_CONTROL_STEPS" \
  --output-dir "$STAGING_DIR" \
  --report "$COLLECTION_REPORT" \
  --replace &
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
  printf 'Resource watchdog stopped LeRobot collection: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( sim_status != 0 )); then
  printf 'LeRobot staging collection failed with status %s.\n' "$sim_status" >&2
  exit "$sim_status"
fi

python3 - "$COLLECTION_REPORT" "$STAGING_DIR/manifest.json" \
  "$peak_gpu_used_mib" "$minimum_mem_available_kib" <<'PY'
import json
import sys
from pathlib import Path

report_path, manifest_path = map(Path, sys.argv[1:3])
peak_gpu = int(sys.argv[3])
minimum_memory_gib = round(int(sys.argv[4]) / 1048576, 3)
for path in (report_path, manifest_path):
    value = json.loads(path.read_text(encoding="utf-8"))
    runtime = value.setdefault("runtime", {})
    runtime["peak_total_gpu_mib"] = peak_gpu
    runtime["minimum_available_memory_gib"] = minimum_memory_gib
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
PY

LEROBOT_STAGING_DIR="$STAGING_DIR" LEROBOT_REPLAY_REPORT="$REPLAY_REPORT" \
  "$PROJECT_ROOT/isaaclab/run_lerobot_staged_replay.sh"

# Isaac has exited before this CPU-only process starts. Empty CUDA visibility is
# intentional and is checked again by the setup script.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/convert_staged_episode.py" \
  --staging-dir "$STAGING_DIR" \
  --output-dir "$DATASET_DIR" \
  --report "$CONVERSION_REPORT" \
  --replace

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/validate_lerobot_dataset.py" \
  --staging-dir "$STAGING_DIR" \
  --dataset-dir "$DATASET_DIR" \
  --conversion-report "$CONVERSION_REPORT" \
  --report "$VALIDATION_REPORT"

python3 - "$COLLECTION_REPORT" "$REPLAY_REPORT" "$CONVERSION_REPORT" "$VALIDATION_REPORT" \
  "$SUMMARY_REPORT" <<'PY'
import json
import sys
from pathlib import Path

collection_path, replay_path, conversion_path, validation_path, summary_path = map(
    Path, sys.argv[1:]
)
collection = json.loads(collection_path.read_text(encoding="utf-8"))
replay = json.loads(replay_path.read_text(encoding="utf-8"))
conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
validation = json.loads(validation_path.read_text(encoding="utf-8"))
if {
    collection.get("status"),
    replay.get("status"),
    conversion.get("status"),
    validation.get("status"),
} != {"passed"}:
    raise SystemExit("A LeRobot smoke stage did not pass")
summary = {
    "schema": "wheel_loader_lerobot_smoke_summary_v1",
    "status": "passed",
    "collection_report": str(collection_path.resolve()),
    "replay_report": str(replay_path.resolve()),
    "conversion_report": str(conversion_path.resolve()),
    "validation_report": str(validation_path.resolve()),
    "dataset_dir": validation["dataset_dir"],
    "dataset_contract_sha256": validation["dataset_contract_sha256"],
    "episodes": validation["episodes"],
    "frames": validation["frames"],
    "fps": validation["fps"],
    "success": validation["success"],
    "privileged_state_excluded_from_training": validation[
        "privileged_state_excluded_from_training"
    ],
    "replay_max_observation_error": replay["max_observation_error"],
    "replay_max_interval_reward_error": replay["max_interval_reward_error"],
    "peak_total_gpu_mib": max(
        collection["runtime"]["peak_total_gpu_mib"], replay["peak_total_gpu_mib"]
    ),
    "minimum_available_memory_gib": min(
        collection["runtime"]["minimum_available_memory_gib"],
        replay["minimum_available_memory_gib"],
    ),
    "hub_upload": False,
    "training_started": False,
}
summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
PY

printf 'LEROBOT_EPISODE_SMOKE_PASS summary=%s dataset=%s peak_gpu_used_mib=%s\n' \
  "$SUMMARY_REPORT" "$DATASET_DIR" "$peak_gpu_used_mib"
