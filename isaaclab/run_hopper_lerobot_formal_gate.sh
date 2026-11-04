#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$MANIP_ROOT/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
FORMAL_KIND="${HOPPER_FORMAL_KIND:-lighting_v3}"
if [[ "$FORMAL_KIND" == "geometry_v1" ]]; then
  SEED_START="${HOPPER_FORMAL_SEED_START:-5200}"
  PLAN_GENERATOR="generate_hopper_geometry_formal_plan.py"
  PLAN_DIR_DEFAULT="$PROJECT_ROOT/isaaclab/data/lerobot_plans/hopper_geometry_formal_v1_30"
  STAGING_ROOT_DEFAULT="$PROJECT_ROOT/isaaclab/data/lerobot_staging/hopper_geometry_formal_v1_30"
  DATASET_DIR_DEFAULT="$PROJECT_ROOT/isaaclab/data/lerobot/wheel_loader_hopper_rgb_geometry_formal_v1_30"
  LOG_DIR_DEFAULT="$PROJECT_ROOT/isaaclab/logs/hopper_lerobot_geometry_formal_v1_30"
  REPO_ID="local/wheel_loader_hopper_rgb_geometry_formal_v1_30"
elif [[ "$FORMAL_KIND" == "lighting_v3" ]]; then
  SEED_START="${HOPPER_FORMAL_SEED_START:-142}"
  PLAN_GENERATOR="generate_hopper_formal_plan.py"
  PLAN_DIR_DEFAULT="$PROJECT_ROOT/isaaclab/data/lerobot_plans/hopper_formal_v3_30"
  STAGING_ROOT_DEFAULT="$PROJECT_ROOT/isaaclab/data/lerobot_staging/hopper_formal_v3_30"
  DATASET_DIR_DEFAULT="$PROJECT_ROOT/isaaclab/data/lerobot/wheel_loader_hopper_rgb_formal_v3_30"
  LOG_DIR_DEFAULT="$PROJECT_ROOT/isaaclab/logs/hopper_lerobot_formal_v3_30"
  REPO_ID="local/wheel_loader_hopper_rgb_formal_v3_30"
else
  printf 'Unsupported HOPPER_FORMAL_KIND: %s\n' "$FORMAL_KIND" >&2
  exit 2
fi
MAX_CONTROL_STEPS="${HOPPER_FORMAL_MAX_CONTROL_STEPS:-1350}"
RESUME="${HOPPER_FORMAL_RESUME:-1}"
START_INDEX="${HOPPER_FORMAL_START_INDEX:-0}"
END_INDEX="${HOPPER_FORMAL_END_INDEX:-30}"
PLAN_DIR="${HOPPER_FORMAL_PLAN_DIR:-$PLAN_DIR_DEFAULT}"
STAGING_ROOT="${HOPPER_FORMAL_STAGING_ROOT:-$STAGING_ROOT_DEFAULT}"
DATASET_DIR="${HOPPER_FORMAL_DATASET_DIR:-$DATASET_DIR_DEFAULT}"
LOG_DIR="${HOPPER_FORMAL_LOG_DIR:-$LOG_DIR_DEFAULT}"
CONVERSION_REPORT="$LOG_DIR/conversion.json"
VALIDATION_REPORT="$LOG_DIR/validation.json"
SUMMARY_REPORT="$LOG_DIR/summary.json"
NORMALIZATION_REPORT="$LOG_DIR/train_normalization.json"
EPISODE_COUNT=30

if [[ ! -x "$ISAACLAB_ENV/bin/python" || ! -x "$LEROBOT_ENV/bin/python" ]]; then
  printf 'Missing isolated Isaac Lab or LeRobot environment.\n' >&2
  exit 1
fi
if [[ ! "$SEED_START" =~ ^[0-9]+$ ]] || \
  [[ ! "$MAX_CONTROL_STEPS" =~ ^[0-9]+$ ]] || \
  [[ ! "$START_INDEX" =~ ^[0-9]+$ ]] || [[ ! "$END_INDEX" =~ ^[0-9]+$ ]]; then
  printf 'Hopper formal seed, step limit, and index bounds must be non-negative integers.\n' >&2
  exit 2
fi
if (( MAX_CONTROL_STEPS < 900 || MAX_CONTROL_STEPS > 1350 )); then
  printf 'HOPPER_FORMAL_MAX_CONTROL_STEPS must be between 900 and 1350.\n' >&2
  exit 2
fi
if (( START_INDEX >= END_INDEX || END_INDEX > EPISODE_COUNT )); then
  printf 'Formal episode bounds must satisfy 0 <= start < end <= %s.\n' \
    "$EPISODE_COUNT" >&2
  exit 2
fi
if ! git -C "$PROJECT_ROOT" diff --quiet -- || \
  ! git -C "$PROJECT_ROOT" diff --cached --quiet -- || \
  [[ -n "$(git -C "$PROJECT_ROOT" ls-files --others --exclude-standard)" ]]; then
  printf 'Refusing formal collection: commit the source tree first.\n' >&2
  exit 2
fi
disk_available_kib="$(df -Pk "$PROJECT_ROOT" | awk 'NR == 2 {print $4}')"
if (( disk_available_kib < 3145728 )); then
  printf 'Refusing formal collection: less than 3 GiB disk space is available.\n' >&2
  exit 2
fi

"$PROJECT_ROOT/isaaclab/scripts/build_mobile_assets.sh"
mkdir -p "$LOG_DIR/episodes" "$LOG_DIR/raw" "$STAGING_ROOT"
"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/$PLAN_GENERATOR" \
  --seed-start "$SEED_START" \
  --output-dir "$PLAN_DIR" \
  --replace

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
  staging_dir="$STAGING_ROOT/$episode_name"
  collection_report="$LOG_DIR/episodes/${episode_name}_collection.json"
  replay_report="$LOG_DIR/episodes/${episode_name}_replay.json"
  raw_log="$LOG_DIR/raw/$episode_name.log"
  episode_seed="$($LEROBOT_ENV/bin/python -c \
    'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["seed"])' \
    "$spec_path")"

  if [[ "$RESUME" == "1" && -s "$staging_dir/manifest.json" && \
    -s "$collection_report" && -s "$replay_report" ]]; then
    if PYTHONPATH="$PROJECT_ROOT/isaaclab" "$LEROBOT_ENV/bin/python" - \
      "$staging_dir" "$spec_path" "$collection_report" "$replay_report" \
      "$PROJECT_ROOT" <<'PY'
import json
import subprocess
import sys
from pathlib import Path
from lerobot_bridge import load_hopper_staged_episode, sha256_file

manifest, _ = load_hopper_staged_episode(sys.argv[1])
spec = json.load(open(sys.argv[2], encoding="utf-8"))
collection = json.load(open(sys.argv[3], encoding="utf-8"))
replay = json.load(open(sys.argv[4], encoding="utf-8"))
project_root = Path(sys.argv[5]).resolve()
current_commit = subprocess.run(
    ["git", "-C", str(project_root), "rev-parse", "HEAD"],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()
source_matches = all(
    sha256_file(project_root / relative_path) == digest
    for relative_path, digest in manifest.get("source_sha256", {}).items()
)
if (
    manifest.get("episode_randomization") != spec
    or collection.get("status") != "passed"
    or replay.get("status") != "passed"
    or collection.get("randomization_sha256") != spec["sha256"]
    or replay.get("randomization_sha256") != spec["sha256"]
    or manifest.get("runtime", {}).get("project_git_commit") != current_commit
    or manifest.get("runtime", {}).get("project_git_dirty") is not False
    or not source_matches
):
    raise SystemExit(1)
PY
    then
      printf 'HOPPER_FORMAL_RESUME episode=%s seed=%s\n' \
        "$episode_index" "$episode_seed"
      continue
    fi
  fi

  gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  mem_available_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( gpu_free_mib < 14000 )); then
    printf 'Refusing hopper formal %s: only %s MiB GPU memory is free.\n' \
      "$episode_index" "$gpu_free_mib" >&2
    exit 2
  fi
  if (( mem_available_kib < 16777216 )); then
    printf 'Refusing hopper formal %s: less than 16 GiB RAM is available.\n' \
      "$episode_index" >&2
    exit 2
  fi

  guard_reason=""
  peak_gpu_used_mib=0
  minimum_mem_available_kib="$mem_available_kib"
  "$ISAACLAB_ROOT/isaaclab.sh" -p \
    "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_hopper_staged_episode.py" \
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
    printf 'Resource watchdog stopped hopper formal %s: %s\n' \
      "$episode_index" "$guard_reason" >&2
    exit 86
  fi
  if (( sim_status != 0 )) || [[ ! -s "$collection_report" ]] || \
    [[ ! -s "$staging_dir/manifest.json" ]]; then
    printf 'Hopper formal collection %s failed. Tail of log:\n' \
      "$episode_index" >&2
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

  HOPPER_LEROBOT_STAGING_DIR="$staging_dir" \
  HOPPER_LEROBOT_REPLAY_REPORT="$replay_report" \
    "$PROJECT_ROOT/isaaclab/run_hopper_lerobot_staged_replay.sh" \
    >>"$raw_log" 2>&1
  printf 'HOPPER_FORMAL_EPISODE_PASS episode=%s seed=%s peak_collection_gpu_mib=%s\n' \
    "$episode_index" "$episode_seed" "$peak_gpu_used_mib"
done

if (( END_INDEX < EPISODE_COUNT )); then
  printf 'HOPPER_FORMAL_PARTIAL_PASS start=%s end=%s\n' "$START_INDEX" "$END_INDEX"
  exit 0
fi

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/convert_hopper_staged_dataset.py" \
  --plan "$PLAN_DIR/plan.json" \
  --staging-root "$STAGING_ROOT" \
  --output-dir "$DATASET_DIR" \
  --report "$CONVERSION_REPORT" \
  --repo-id "$REPO_ID" \
  --replace

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/validate_hopper_lerobot_batch_dataset.py" \
  --plan "$PLAN_DIR/plan.json" \
  --staging-root "$STAGING_ROOT" \
  --dataset-dir "$DATASET_DIR" \
  --conversion-report "$CONVERSION_REPORT" \
  --report "$VALIDATION_REPORT"

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/summarize_hopper_formal.py" \
  --plan "$PLAN_DIR/plan.json" \
  --staging-root "$STAGING_ROOT" \
  --log-dir "$LOG_DIR" \
  --conversion-report "$CONVERSION_REPORT" \
  --validation-report "$VALIDATION_REPORT" \
  --output "$SUMMARY_REPORT"

"$LEROBOT_ENV/bin/python" \
  "$PROJECT_ROOT/isaaclab/scripts/lerobot/compute_hopper_train_normalization.py" \
  --plan "$PLAN_DIR/plan.json" \
  --dataset-dir "$DATASET_DIR" \
  --validation-report "$VALIDATION_REPORT" \
  --output "$NORMALIZATION_REPORT"

printf 'HOPPER_FORMAL_GATE_PASS summary=%s dataset=%s normalization=%s episodes=%s\n' \
  "$SUMMARY_REPORT" "$DATASET_DIR" "$NORMALIZATION_REPORT" "$EPISODE_COUNT"
