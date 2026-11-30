#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
PROFILE="${GRANULAR_CANARY_PROFILE:-80}"
SEED="${GRANULAR_CANARY_SEED:-42}"
report_basename="canary_${PROFILE}"
result_label=GRANULAR_MULTICYCLE_CANARY_PASS
[[ "$PROFILE" == "24" ]] && result_label=WHOLE_PILE_REPORT_WRITTEN
for argument in "$@"; do
  if [[ "$argument" == "--continue-after-two" ]]; then
    report_basename="whole_pile160_seed${SEED}_continuation"
    result_label=WHOLE_PILE_REPORT_WRITTEN
  fi
done
for argument in "$@"; do
  if [[ "$argument" == "--earlier-toe-insert" ]]; then
    report_basename="${report_basename}_earlier_toe_insert"
  fi
  if [[ "$argument" == "--stage-later-load" ]]; then
    report_basename="${report_basename}_staged_later_load"
  fi
  if [[ "$argument" == "--lift-before-curl" ]]; then
    report_basename="${report_basename}_lift_before_curl"
  fi
  if [[ "$argument" == "--cleanup-scoops" ]]; then
    report_basename="${report_basename}_guarded_cleanup"
  fi
  if [[ "$argument" == "--cleanup-crowd" ]]; then
    report_basename="${report_basename}_crowd"
  fi
  if [[ "$argument" == "--seam-roll-third-scoop" ]]; then
    report_basename="${report_basename}_seam_roll_third_scoop"
  fi
  if [[ "$argument" == "--seam-roll-fourth-scoop" ]]; then
    report_basename="${report_basename}_through_fourth_scoop"
  fi
  if [[ "$argument" == "--pile-selected-cut" ]]; then
    report_basename="${report_basename}_pile_selected_cut"
  fi
  if [[ "$argument" == "--repeat-pile-scoops" ]]; then
    report_basename="${report_basename}_repeat"
  fi
  if [[ "$argument" == "--scoop-recovery" ]]; then
    report_basename="${report_basename}_recovery"
  fi
done
REPORT="${GRANULAR_CANARY_REPORT:-$PROJECT_ROOT/isaaclab/logs/granular_multicycle/${report_basename}.json}"
PINNED_GRANULAR_ASSET_DIGEST="70b8127a81525f74"
export GRANULAR_ASSET_DIGEST_OVERRIDE="${GRANULAR_ASSET_DIGEST_OVERRIDE:-$PINNED_GRANULAR_ASSET_DIGEST}"

if [[ "$PROFILE" != "24" && "$PROFILE" != "80" && "$PROFILE" != "160" ]]; then
  printf 'GRANULAR_CANARY_PROFILE must be 24, 80 or 160.\n' >&2
  exit 2
fi
if [[ ! -x "$ISAACLAB_ENV/bin/python" ]]; then
  printf 'Missing Isaac Lab environment: %s\n' "$ISAACLAB_ENV" >&2
  exit 1
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"
"$PROJECT_ROOT/isaaclab/scripts/build_granular_assets.sh"
mkdir -p "$(dirname "$REPORT")"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/wheel-loader-single-scoop-${UID}.lock"
flock -n 9 || { printf 'Another wheel-loader simulation run is active.\n' >&2; exit 2; }
gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 14000 )); then
  printf 'Refusing V5 canary: only %s MiB GPU memory is free.\n' "$gpu_free_mib" >&2
  exit 2
fi
if (( mem_available_kib < 16777216 )); then
  printf 'Refusing V5 canary: less than 16 GiB RAM is available.\n' >&2
  exit 2
fi

export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-4}"
max_steps=3600
[[ "$PROFILE" == "160" ]] && max_steps=14400
[[ "$PROFILE" == "24" ]] && max_steps=10800
if [[ -n "${GRANULAR_CANARY_MAX_STEPS:-}" ]]; then
  max_steps="$GRANULAR_CANARY_MAX_STEPS"
fi

sim_pid=""
cleanup() {
  if [[ -n "$sim_pid" ]]; then
    kill -TERM "$sim_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"$ISAACLAB_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/run_granular_multicycle_task.py" \
  --device cuda:0 --particle-count "$PROFILE" --seed "$SEED" \
  --max-steps "$max_steps" --report "$REPORT" "$@" &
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
  if (( mem_available_kib < 8388608 )); then
    guard_reason="available system memory fell below 8 GiB"
    kill -TERM "$sim_pid" 2>/dev/null || true
    break
  fi
  sleep 1
done
set +e
wait "$sim_pid"
status=$?
set -e
sim_pid=""
if [[ -n "$guard_reason" ]]; then
  printf 'Resource watchdog stopped V5 canary: %s\n' "$guard_reason" >&2
  exit 86
fi
if (( status != 0 )); then
  exit "$status"
fi

python3 - "$REPORT" "$peak_gpu_used_mib" "$minimum_mem_available_kib" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
resources = {
    "peak_total_gpu_mib": int(sys.argv[2]),
    "minimum_available_memory_gib": round(int(sys.argv[3]) / 1048576, 3),
}
path.with_name(path.stem + "_resources.json").write_text(json.dumps(resources, indent=2) + "\n")
if not path.exists():
    raise SystemExit("The simulator exited without its required result report.")
report = json.loads(path.read_text(encoding="utf-8"))
report.setdefault("resources", {}).update(resources)
if report.get("profile") not in ("whole_pile24", "whole_pile160_continuation"):
    if report["status"] != "passed":
        raise SystemExit("V5 report did not pass")
    if report["completed_cycles"] != report["target_cycles"]:
        raise SystemExit("V5 report did not complete every requested cycle")
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
temporary.replace(path)
PY
printf '%s profile=%s peak_gpu_mib=%s report=%s\n' "$result_label" \
  "$PROFILE" "$peak_gpu_used_mib" "$REPORT"
