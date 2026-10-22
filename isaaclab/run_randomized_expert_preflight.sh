#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
EPISODE_COUNT="${LEROBOT_BATCH_EPISODES:-30}"
EPISODE_START="${LEROBOT_PREFLIGHT_START_AT:-0}"
EPISODE_LIMIT="${LEROBOT_PREFLIGHT_STOP_AFTER:-$EPISODE_COUNT}"
CONTINUE_ON_FAILURE="${LEROBOT_PREFLIGHT_CONTINUE_ON_FAILURE:-0}"
PLAN_DIR="${LEROBOT_PLAN_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot_plans/pilot_v1_30}"
LOG_DIR="${LEROBOT_PREFLIGHT_LOG_DIR:-$PROJECT_ROOT/isaaclab/logs/lerobot_batch/pilot_v1_30/preflight}"

if [[ ! -x "$LEROBOT_ENV/bin/python" ]]; then
  printf 'Missing isolated LeRobot environment: %s\n' "$LEROBOT_ENV" >&2
  exit 1
fi
if [[ ! "$EPISODE_COUNT" =~ ^[0-9]+$ ]] || [[ ! "$EPISODE_START" =~ ^[0-9]+$ ]] || \
  [[ ! "$EPISODE_LIMIT" =~ ^[0-9]+$ ]]; then
  printf 'Preflight counts must be non-negative integers.\n' >&2
  exit 2
fi
if (( EPISODE_START < 0 || EPISODE_START >= EPISODE_LIMIT || EPISODE_LIMIT > EPISODE_COUNT )); then
  printf 'Preflight range must satisfy 0 <= start < stop <= episode count.\n' >&2
  exit 2
fi
if [[ "$CONTINUE_ON_FAILURE" != "0" && "$CONTINUE_ON_FAILURE" != "1" ]]; then
  printf 'LEROBOT_PREFLIGHT_CONTINUE_ON_FAILURE must be 0 or 1.\n' >&2
  exit 2
fi

PYTHONPATH="$PROJECT_ROOT/isaaclab" "$LEROBOT_ENV/bin/python" - \
  "$PLAN_DIR/plan.json" "$EPISODE_COUNT" <<'PY'
import sys
from lerobot_bridge import load_episode_plan

plan, _ = load_episode_plan(sys.argv[1])
if plan["count"] != int(sys.argv[2]):
    raise SystemExit("Randomization plan count differs from the requested preflight count.")
PY

mkdir -p "$LOG_DIR/raw"
failed_indices=()
for (( episode_index=EPISODE_START; episode_index<EPISODE_LIMIT; episode_index++ )); do
  episode_name="$(printf 'episode_%03d' "$episode_index")"
  spec_path="$PLAN_DIR/$episode_name.json"
  report="$LOG_DIR/$episode_name.json"
  raw_log="$LOG_DIR/raw/$episode_name.log"
  episode_seed="$($LEROBOT_ENV/bin/python -c \
    'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["seed"])' \
    "$spec_path")"
  if ! MOBILE_TASK_SEEDS="$episode_seed" MOBILE_TASK_REPORT="$report" \
    "$PROJECT_ROOT/isaaclab/run_mobile_scoop_task.sh" \
    --episode-spec "$spec_path" --expert-hold-steps 2 >"$raw_log" 2>&1; then
    printf 'Randomized expert preflight failed at episode %s. Tail of log:\n' \
      "$episode_index" >&2
    tail -80 "$raw_log" >&2
    failed_indices+=("$episode_index")
    if [[ "$CONTINUE_ON_FAILURE" == "1" ]]; then
      continue
    fi
    exit 1
  fi
  printf 'LEROBOT_PREFLIGHT_EPISODE_PASS episode=%s seed=%s\n' \
    "$episode_index" "$episode_seed"
done

if (( ${#failed_indices[@]} > 0 )); then
  printf 'LEROBOT_PREFLIGHT_FAILED indices=%s\n' "${failed_indices[*]}" >&2
  exit 1
fi

printf 'LEROBOT_PREFLIGHT_PASS start=%s stop=%s plan=%s\n' \
  "$EPISODE_START" "$EPISODE_LIMIT" "$PLAN_DIR/plan.json"
