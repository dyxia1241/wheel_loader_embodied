#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
SEED_START="${HOPPER_GEOMETRY_SEED_START:-242}"
START_INDEX="${HOPPER_GEOMETRY_START_INDEX:-0}"
END_INDEX="${HOPPER_GEOMETRY_END_INDEX:-15}"
RESUME="${HOPPER_GEOMETRY_RESUME:-1}"
PLAN_DIR="${HOPPER_GEOMETRY_PLAN_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot_plans/hopper_geometry_canary_v1_15}"
LOG_DIR="${HOPPER_GEOMETRY_LOG_DIR:-$PROJECT_ROOT/isaaclab/logs/hopper_geometry_canary_v1_15}"
SUMMARY_REPORT="$LOG_DIR/summary.json"
EPISODE_COUNT=15

if [[ ! -x "$ISAACLAB_ENV/bin/python" || ! -x "$LEROBOT_ENV/bin/python" ]]; then
  printf 'Missing isolated Isaac Lab or LeRobot environment.\n' >&2
  exit 1
fi
if [[ ! "$SEED_START" =~ ^[0-9]+$ ]] || \
  [[ ! "$START_INDEX" =~ ^[0-9]+$ ]] || [[ ! "$END_INDEX" =~ ^[0-9]+$ ]]; then
  printf 'Geometry canary seed and bounds must be non-negative integers.\n' >&2
  exit 2
fi
if (( START_INDEX >= END_INDEX || END_INDEX > EPISODE_COUNT )); then
  printf 'Geometry canary bounds must satisfy 0 <= start < end <= 15.\n' >&2
  exit 2
fi
if ! git -C "$PROJECT_ROOT" diff --quiet -- || \
  ! git -C "$PROJECT_ROOT" diff --cached --quiet -- || \
  [[ -n "$(git -C "$PROJECT_ROOT" ls-files --others --exclude-standard)" ]]; then
  printf 'Refusing geometry canary: commit the source tree first.\n' >&2
  exit 2
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"
mkdir -p "$LOG_DIR/episodes" "$LOG_DIR/raw"
"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/generate_hopper_geometry_canary_plan.py" \
  --seed-start "$SEED_START" --output-dir "$PLAN_DIR" --replace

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

for (( episode_index=START_INDEX; episode_index<END_INDEX; episode_index++ )); do
  episode_name="$(printf 'episode_%03d' "$episode_index")"
  spec_path="$PLAN_DIR/$episode_name.json"
  report="$LOG_DIR/episodes/$episode_name.json"
  raw_log="$LOG_DIR/raw/$episode_name.log"
  episode_seed="$($LEROBOT_ENV/bin/python -c \
    'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["seed"])' \
    "$spec_path")"

  if [[ "$RESUME" == "1" && -s "$report" ]]; then
    if "$LEROBOT_ENV/bin/python" - "$report" "$spec_path" "$PROJECT_ROOT" <<'PY'
import json
import subprocess
import sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
spec = json.load(open(sys.argv[2], encoding="utf-8"))
commit = subprocess.run(
    ["git", "-C", sys.argv[3], "rev-parse", "HEAD"],
    check=True, capture_output=True, text=True,
).stdout.strip()
if (
    report.get("status") != "passed"
    or report.get("episode_randomization") != spec
    or report.get("source_git_commit") != commit
    or report.get("source_git_dirty") is not False
    or "peak_total_gpu_mib" not in report.get("runtime", {})
):
    raise SystemExit(1)
PY
    then
      printf 'HOPPER_GEOMETRY_RESUME episode=%s seed=%s\n' \
        "$episode_index" "$episode_seed"
      continue
    fi
  fi

  gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( gpu_free_mib < 14000 )); then
    printf 'Refusing geometry canary %s: only %s MiB GPU memory is free.\n' \
      "$episode_index" "$gpu_free_mib" >&2
    exit 2
  fi
  if (( mem_available_kib < 16777216 )); then
    printf 'Refusing geometry canary %s: less than 16 GiB RAM is available.\n' \
      "$episode_index" >&2
    exit 2
  fi

  guard_reason=""
  peak_gpu_used_mib=0
  minimum_mem_available_kib="$mem_available_kib"
  "$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/run_hopper_task.py" \
    --device cuda:0 --seed "$episode_seed" --max-steps 1350 \
    --episode-spec "$spec_path" --report "$report" >"$raw_log" 2>&1 &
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
    printf 'Resource watchdog stopped geometry canary %s: %s\n' \
      "$episode_index" "$guard_reason" >&2
    exit 86
  fi
  if (( sim_status != 0 )) || [[ ! -s "$report" ]]; then
    printf 'Geometry canary episode %s failed. Tail of log:\n' \
      "$episode_index" >&2
    tail -100 "$raw_log" >&2
    (( sim_status == 0 )) && sim_status=1
    exit "$sim_status"
  fi

  "$LEROBOT_ENV/bin/python" - "$report" "$peak_gpu_used_mib" \
    "$minimum_mem_available_kib" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
value = json.loads(path.read_text(encoding="utf-8"))
value["runtime"] = {
    "peak_total_gpu_mib": int(sys.argv[2]),
    "minimum_available_memory_gib": round(int(sys.argv[3]) / 1048576, 3),
}
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
temporary.replace(path)
PY
  printf 'HOPPER_GEOMETRY_EPISODE_PASS episode=%s seed=%s peak_gpu_mib=%s\n' \
    "$episode_index" "$episode_seed" "$peak_gpu_used_mib"
done

if (( START_INDEX > 0 || END_INDEX < EPISODE_COUNT )); then
  printf 'HOPPER_GEOMETRY_PARTIAL_PASS start=%s end=%s\n' "$START_INDEX" "$END_INDEX"
  exit 0
fi

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/summarize_hopper_geometry_canary.py" \
  --plan "$PLAN_DIR/plan.json" --reports-dir "$LOG_DIR/episodes" \
  --output "$SUMMARY_REPORT"
printf 'HOPPER_GEOMETRY_CANARY_PASS summary=%s episodes=%s\n' \
  "$SUMMARY_REPORT" "$EPISODE_COUNT"
