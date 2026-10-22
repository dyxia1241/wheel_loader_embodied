#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
EPISODE_COUNT="${LEROBOT_BATCH_EPISODES:-30}"
EPISODE_LIMIT="${LEROBOT_BATCH_STOP_AFTER:-$EPISODE_COUNT}"
SEED_START="${LEROBOT_BATCH_SEED_START:-1000}"
PLAN_SEED="${LEROBOT_BATCH_PLAN_SEED:-20261022}"
MAX_CONTROL_STEPS="${LEROBOT_MAX_CONTROL_STEPS:-360}"
RESUME="${LEROBOT_BATCH_RESUME:-1}"
PLAN_DIR="${LEROBOT_PLAN_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot_plans/pilot_v1_30}"
STAGING_ROOT="${LEROBOT_BATCH_STAGING_ROOT:-$PROJECT_ROOT/isaaclab/data/lerobot_staging/pilot_v1_30}"
DATASET_DIR="${LEROBOT_DATASET_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot/wheel_loader_scoop_rgb_pilot_v1}"
LOG_DIR="${LEROBOT_LOG_DIR:-$PROJECT_ROOT/isaaclab/logs/lerobot_batch/pilot_v1_30}"
CONVERSION_REPORT="$LOG_DIR/conversion.json"
VALIDATION_REPORT="$LOG_DIR/validation.json"
SUMMARY_REPORT="$LOG_DIR/summary.json"

if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi
if [[ ! -x "$LEROBOT_ENV/bin/python" ]]; then
  printf 'Missing isolated LeRobot environment: %s\n' "$LEROBOT_ENV" >&2
  exit 1
fi
for value in "$EPISODE_COUNT" "$EPISODE_LIMIT" "$SEED_START" "$PLAN_SEED" "$MAX_CONTROL_STEPS"; do
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    printf 'Batch counts, limits, and seeds must be non-negative integers.\n' >&2
    exit 2
  fi
done
if (( EPISODE_COUNT < 5 || EPISODE_COUNT > 1000 )); then
  printf 'LEROBOT_BATCH_EPISODES must be between 5 and 1000.\n' >&2
  exit 2
fi
if (( EPISODE_LIMIT < 1 || EPISODE_LIMIT > EPISODE_COUNT )); then
  printf 'LEROBOT_BATCH_STOP_AFTER must be in [1, episode count].\n' >&2
  exit 2
fi
if (( MAX_CONTROL_STEPS < 120 || MAX_CONTROL_STEPS > 360 )); then
  printf 'LEROBOT_MAX_CONTROL_STEPS must be between 120 and 360.\n' >&2
  exit 2
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"
mkdir -p "$LOG_DIR/episodes" "$LOG_DIR/raw" "$STAGING_ROOT"

if [[ ! -s "$PLAN_DIR/plan.json" ]]; then
  "$LEROBOT_ENV/bin/python" \
    "$PROJECT_ROOT/isaaclab/scripts/lerobot/generate_episode_plan.py" \
    --count "$EPISODE_COUNT" \
    --seed-start "$SEED_START" \
    --plan-seed "$PLAN_SEED" \
    --output-dir "$PLAN_DIR"
else
  PYTHONPATH="$PROJECT_ROOT/isaaclab" "$LEROBOT_ENV/bin/python" - \
    "$PLAN_DIR/plan.json" "$EPISODE_COUNT" "$SEED_START" "$PLAN_SEED" <<'PY'
import sys
from lerobot_bridge import load_episode_plan

plan, _ = load_episode_plan(sys.argv[1])
expected = tuple(map(int, sys.argv[2:5]))
actual = (plan["count"], plan["seed_start"], plan["plan_seed"])
if actual != expected:
    raise SystemExit(f"Existing plan settings {actual} differ from requested {expected}.")
PY
fi

export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"

sim_pid=""
cleanup() {
  if [[ -n "$sim_pid" ]]; then
    kill -TERM "$sim_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for (( episode_index=0; episode_index<EPISODE_LIMIT; episode_index++ )); do
  episode_name="$(printf 'episode_%03d' "$episode_index")"
  spec_path="$PLAN_DIR/$episode_name.json"
  staging_dir="$STAGING_ROOT/$episode_name"
  collection_report="$LOG_DIR/episodes/$episode_name.json"
  raw_log="$LOG_DIR/raw/$episode_name.log"
  episode_seed="$($LEROBOT_ENV/bin/python -c \
    'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["seed"])' \
    "$spec_path")"

  if [[ "$RESUME" == "1" && -s "$staging_dir/manifest.json" && -s "$collection_report" ]]; then
    if PYTHONPATH="$PROJECT_ROOT/isaaclab" "$LEROBOT_ENV/bin/python" - \
      "$staging_dir" "$spec_path" "$collection_report" <<'PY'
import json
import sys
from lerobot_bridge import load_staged_episode

manifest, _ = load_staged_episode(sys.argv[1])
spec = json.load(open(sys.argv[2], encoding="utf-8"))
report = json.load(open(sys.argv[3], encoding="utf-8"))
if manifest.get("episode_randomization") != spec or report.get("status") != "passed":
    raise SystemExit(1)
PY
    then
      printf 'LEROBOT_BATCH_RESUME episode=%s seed=%s\n' "$episode_index" "$episode_seed"
      continue
    fi
  fi

  gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( gpu_free_mib < 14000 )); then
    printf 'Refusing episode %s: only %s MiB GPU memory is free; 14000 MiB is required.\n' \
      "$episode_index" "$gpu_free_mib" >&2
    exit 2
  fi
  if (( mem_available_kib < 16777216 )); then
    printf 'Refusing episode %s: less than 16 GiB system memory is available.\n' \
      "$episode_index" >&2
    exit 2
  fi

  guard_reason=""
  peak_gpu_used_mib=0
  minimum_mem_available_kib="$mem_available_kib"
  "$ISAACLAB_ROOT/isaaclab.sh" -p \
    "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_staged_episode.py" \
    --device cuda:0 \
    --seed "$episode_seed" \
    --max-control-steps "$MAX_CONTROL_STEPS" \
    --episode-spec "$spec_path" \
    --output-dir "$staging_dir" \
    --report "$collection_report" \
    --replace >"$raw_log" 2>&1 &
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
    printf 'Resource watchdog stopped episode %s: %s\n' "$episode_index" "$guard_reason" >&2
    exit 86
  fi
  if (( sim_status != 0 )) || [[ ! -s "$collection_report" ]] || \
    [[ ! -s "$staging_dir/manifest.json" ]]; then
    printf 'Collection failed for episode %s with status %s or omitted its completion artifacts. Tail of log:\n' \
      "$episode_index" "$sim_status" >&2
    tail -80 "$raw_log" >&2
    (( sim_status == 0 )) && sim_status=1
    exit "$sim_status"
  fi

  "$LEROBOT_ENV/bin/python" - "$collection_report" "$staging_dir/manifest.json" \
    "$peak_gpu_used_mib" "$minimum_mem_available_kib" <<'PY'
import json
import sys
from pathlib import Path

for path_string in sys.argv[1:3]:
    path = Path(path_string)
    value = json.loads(path.read_text(encoding="utf-8"))
    runtime = value.setdefault("runtime", {})
    runtime["peak_total_gpu_mib"] = int(sys.argv[3])
    runtime["minimum_available_memory_gib"] = round(int(sys.argv[4]) / 1048576, 3)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
PY
  printf 'LEROBOT_BATCH_EPISODE_PASS episode=%s seed=%s peak_gpu_used_mib=%s\n' \
    "$episode_index" "$episode_seed" "$peak_gpu_used_mib"
done

if (( EPISODE_LIMIT < EPISODE_COUNT )); then
  printf 'LEROBOT_BATCH_PARTIAL_PASS collected_through=%s total=%s\n' \
    "$EPISODE_LIMIT" "$EPISODE_COUNT"
  exit 0
fi

# Isaac has fully exited before CPU-only conversion begins.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/convert_staged_dataset.py" \
  --plan "$PLAN_DIR/plan.json" \
  --staging-root "$STAGING_ROOT" \
  --output-dir "$DATASET_DIR" \
  --report "$CONVERSION_REPORT" \
  --replace

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/validate_lerobot_batch_dataset.py" \
  --plan "$PLAN_DIR/plan.json" \
  --staging-root "$STAGING_ROOT" \
  --dataset-dir "$DATASET_DIR" \
  --conversion-report "$CONVERSION_REPORT" \
  --report "$VALIDATION_REPORT" \
  --expected-episodes "$EPISODE_COUNT"

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/summarize_lerobot_batch.py" \
  --plan "$PLAN_DIR/plan.json" \
  --staging-root "$STAGING_ROOT" \
  --log-dir "$LOG_DIR" \
  --conversion-report "$CONVERSION_REPORT" \
  --validation-report "$VALIDATION_REPORT" \
  --output "$SUMMARY_REPORT"

printf 'LEROBOT_BATCH_PASS summary=%s dataset=%s episodes=%s\n' \
  "$SUMMARY_REPORT" "$DATASET_DIR" "$EPISODE_COUNT"
