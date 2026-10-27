#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
PLAN_DIR="${HOPPER_GEOMETRY_VISUAL_PLAN_DIR:-$PROJECT_ROOT/isaaclab/data/lerobot_plans/hopper_geometry_visual_v1_5}"
STAGING_ROOT="${HOPPER_GEOMETRY_VISUAL_STAGING_ROOT:-$PROJECT_ROOT/isaaclab/data/lerobot_staging/hopper_geometry_visual_probe_v1_5}"
LOG_DIR="${HOPPER_GEOMETRY_VISUAL_LOG_DIR:-$PROJECT_ROOT/isaaclab/logs/hopper_geometry_visual_probe_v1_5}"
SUMMARY_REPORT="$LOG_DIR/summary.json"
RESUME="${HOPPER_GEOMETRY_VISUAL_RESUME:-1}"
PLAN_INDICES=(0 1 2 3 4)

if [[ ! -x "$ISAACLAB_ENV/bin/python" || ! -x "$LEROBOT_ENV/bin/python" ]]; then
  printf 'Missing isolated Isaac Lab or LeRobot environment.\n' >&2
  exit 1
fi
if ! git -C "$PROJECT_ROOT" diff --quiet -- || \
  ! git -C "$PROJECT_ROOT" diff --cached --quiet -- || \
  [[ -n "$(git -C "$PROJECT_ROOT" ls-files --others --exclude-standard)" ]]; then
  printf 'Refusing geometry visual probe: commit the source tree first.\n' >&2
  exit 2
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"
mkdir -p "$STAGING_ROOT" "$LOG_DIR/episodes" "$LOG_DIR/raw"
"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/generate_hopper_geometry_visual_plan.py" \
  --seed-start 342 --output-dir "$PLAN_DIR" --replace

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

for probe_index in "${!PLAN_INDICES[@]}"; do
  plan_index="${PLAN_INDICES[$probe_index]}"
  probe_name="$(printf 'probe_%03d' "$probe_index")"
  episode_name="$(printf 'episode_%03d' "$plan_index")"
  spec_path="$PLAN_DIR/$episode_name.json"
  staging_dir="$STAGING_ROOT/$probe_name"
  report="$LOG_DIR/episodes/$probe_name.json"
  raw_log="$LOG_DIR/raw/$probe_name.log"
  episode_seed="$($LEROBOT_ENV/bin/python -c \
    'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["seed"])' \
    "$spec_path")"

  if [[ "$RESUME" == "1" && -s "$staging_dir/manifest.json" && -s "$report" ]]; then
    if PYTHONPATH="$PROJECT_ROOT/isaaclab" "$LEROBOT_ENV/bin/python" - \
      "$staging_dir" "$spec_path" "$report" "$PROJECT_ROOT" <<'PY'
import json
import subprocess
import sys
from lerobot_bridge import load_hopper_staged_episode
manifest, _ = load_hopper_staged_episode(sys.argv[1])
spec = json.load(open(sys.argv[2], encoding="utf-8"))
report = json.load(open(sys.argv[3], encoding="utf-8"))
commit = subprocess.run(
    ["git", "-C", sys.argv[4], "rev-parse", "HEAD"],
    check=True, capture_output=True, text=True,
).stdout.strip()
if (
    manifest.get("episode_randomization") != spec
    or manifest.get("runtime", {}).get("project_git_commit") != commit
    or manifest.get("runtime", {}).get("project_git_dirty") is not False
    or report.get("status") != "passed"
    or "peak_total_gpu_mib" not in manifest.get("runtime", {})
):
    raise SystemExit(1)
PY
    then
      printf 'HOPPER_GEOMETRY_VISUAL_RESUME probe=%s plan_episode=%s\n' \
        "$probe_index" "$plan_index"
      continue
    fi
  fi

  gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( gpu_free_mib < 14000 )); then
    printf 'Refusing geometry visual probe %s: only %s MiB GPU memory is free.\n' \
      "$probe_index" "$gpu_free_mib" >&2
    exit 2
  fi
  if (( mem_available_kib < 16777216 )); then
    printf 'Refusing geometry visual probe %s: less than 16 GiB RAM is available.\n' \
      "$probe_index" >&2
    exit 2
  fi

  guard_reason=""
  peak_gpu_used_mib=0
  minimum_mem_available_kib="$mem_available_kib"
  "$ISAACLAB_ROOT/isaaclab.sh" -p \
    "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_hopper_staged_episode.py" \
    --device cuda:0 --seed "$episode_seed" --max-control-steps 1350 \
    --episode-spec "$spec_path" --output-dir "$staging_dir" \
    --report "$report" --replace >"$raw_log" 2>&1 &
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
    printf 'Resource watchdog stopped geometry visual probe %s: %s\n' \
      "$probe_index" "$guard_reason" >&2
    exit 86
  fi
  if (( sim_status != 0 )) || [[ ! -s "$report" ]] || \
    [[ ! -s "$staging_dir/manifest.json" ]]; then
    printf 'Geometry visual probe %s failed. Tail of log:\n' "$probe_index" >&2
    tail -100 "$raw_log" >&2
    (( sim_status == 0 )) && sim_status=1
    exit "$sim_status"
  fi

  "$LEROBOT_ENV/bin/python" - "$report" "$staging_dir/manifest.json" \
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
  printf 'HOPPER_GEOMETRY_VISUAL_PASS probe=%s plan_episode=%s seed=%s peak_gpu_mib=%s\n' \
    "$probe_index" "$plan_index" "$episode_seed" "$peak_gpu_used_mib"
done

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/summarize_hopper_geometry_visual_probe.py" \
  --plan "$PLAN_DIR/plan.json" --staging-root "$STAGING_ROOT" \
  --reports-dir "$LOG_DIR/episodes" --output "$SUMMARY_REPORT"
printf 'HOPPER_GEOMETRY_VISUAL_PROBE_PASS summary=%s episodes=5\n' "$SUMMARY_REPORT"
