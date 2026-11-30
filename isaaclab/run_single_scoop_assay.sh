#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$(dirname "$PROJECT_ROOT")/IsaacLab}"
ISAACLAB_ENV="${ISAACLAB_ENV:-$ISAACLAB_ROOT/env_isaaclab}"
OUTPUT="${SINGLE_SCOOP_OUTPUT:-$PROJECT_ROOT/isaaclab/logs/granular_multicycle/single_scoop_seed42}"
mode="${1:-}"
case "$mode" in
  capture|compare|verify-transfer|adapt-cut|camera-smoke|collect-rgb|replay-rgb|collect-local-rgb|collect-intervention|collect-event-rgb|event-lift|recover-local|prepare-local-fixtures|current-geometry-expert|render-current-episode) ;;
  *) printf 'Usage: %s {capture|compare|verify-transfer|adapt-cut|camera-smoke|collect-rgb|replay-rgb|collect-local-rgb|collect-intervention|collect-event-rgb|event-lift|recover-local|prepare-local-fixtures|current-geometry-expert}\n' "$0" >&2; exit 2 ;;
esac
shift
mkdir -p "$OUTPUT"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/wheel-loader-single-scoop-${UID}.lock"
flock -n 9 || { printf 'Another single-scoop run is active.\n' >&2; exit 2; }

export GRANULAR_ASSET_DIGEST_OVERRIDE=70b8127a81525f74
if [[ "$mode" == current-geometry-expert || "$mode" == render-current-episode ]]; then
  export GRANULAR_ASSET_DIGEST_OVERRIDE="${SINGLE_SCOOP_ASSET_DIGEST:-$(python3 "$PROJECT_ROOT/isaaclab/wheel_loader_task/granular_asset_paths.py" digest)}"
  [[ "$GRANULAR_ASSET_DIGEST_OVERRIDE" =~ ^[0-9a-f]{16}$ ]] || { printf 'Invalid loader asset digest.\n' >&2; exit 2; }
fi
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=4

gpu_memory() {
  nvidia-smi -i 0 --query-gpu="memory.$1" --format=csv,noheader,nounits
}
available_memory() {
  awk '/MemAvailable:/ {print $2}' /proc/meminfo
}
free_gpu_mib="$(gpu_memory free)"
available_ram_kib="$(available_memory)"
if (( free_gpu_mib < 14000 || available_ram_kib < 16777216 )); then
  printf 'Insufficient memory to start: %s MiB GPU and %s KiB RAM available.\n' \
    "$free_gpu_mib" "$available_ram_kib" >&2
  exit 2
fi

report="${SINGLE_SCOOP_REPORT:-$OUTPUT/$mode.json}"
runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/run_single_scoop_assay.py"
  "$mode" --checkpoints "$OUTPUT")
if [[ "$mode" == camera-smoke ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/run_whole_pile_camera_smoke.py"
    --output-dir "$(dirname "$report")/samples")
fi
if [[ "$mode" == collect-rgb ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_granular_staged_episode.py"
    --output-dir "$(dirname "$report")/staging")
fi
if [[ "$mode" == replay-rgb ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/replay_granular_staged_episode.py"
    --staging-dir "$(dirname "$report")/staging")
fi
if [[ "$mode" == collect-local-rgb ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_granular_local_canary.py"
    --output-dir "$(dirname "$report")/staging")
fi
if [[ "$mode" == collect-intervention ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_granular_intervention.py"
    --output-dir "$(dirname "$report")/staging")
fi
if [[ "$mode" == event-lift ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/verify_event_driven_scoop.py")
fi
if [[ "$mode" == collect-event-rgb ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/collect_granular_event_canary.py"
    --output-dir "$(dirname "$report")/staging")
fi
if [[ "$mode" == recover-local ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/run_scoop_recovery_probe.py")
fi
if [[ "$mode" == current-geometry-expert ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/verify_current_geometry_expert.py")
  "$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/audit_granular_asset_geometry.py" \
    --loader-usd "$PROJECT_ROOT/isaaclab/assets/generated/granular_v5/$GRANULAR_ASSET_DIGEST_OVERRIDE/loader/wheel_loader_granular/wheel_loader_granular.usda" \
    --report "${report%.json}_preflight_geometry.json"
fi
if [[ "$mode" == render-current-episode ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/render_granular_research_scene.py")
fi
if [[ "$mode" == prepare-local-fixtures ]]; then
  runner=("$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/prepare_granular_local_fixtures.py"
    --output-dir "$(dirname "$report")/fixtures")
fi
sim_pid=""
trap 'if [[ -n "$sim_pid" ]]; then kill -TERM "$sim_pid" 2>/dev/null || true; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${runner[@]}" --report "$report" "$@" &
sim_pid=$!
peak_gpu_mib=0
minimum_ram_kib="$available_ram_kib"
while kill -0 "$sim_pid" 2>/dev/null; do
  used_gpu_mib="$(gpu_memory used)"
  available_ram_kib="$(available_memory)"
  if (( used_gpu_mib > 18000 || available_ram_kib < 8388608 )); then
    printf 'Stopped by memory guard: %s MiB GPU in use and %s KiB RAM available.\n' \
      "$used_gpu_mib" "$available_ram_kib" >&2
    kill -TERM "$sim_pid" 2>/dev/null || true
    wait "$sim_pid" || true
    exit 86
  fi
  if (( used_gpu_mib > peak_gpu_mib )); then peak_gpu_mib="$used_gpu_mib"; fi
  if (( available_ram_kib < minimum_ram_kib )); then minimum_ram_kib="$available_ram_kib"; fi
  sleep 1
done
wait "$sim_pid"
sim_pid=""

python3 - "$report" "$peak_gpu_mib" "$minimum_ram_kib" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
resources = {
    "peak_total_gpu_mib": int(sys.argv[2]),
    "minimum_available_memory_gib": round(int(sys.argv[3]) / 1048576, 3),
}
path.parent.mkdir(parents=True, exist_ok=True)
path.with_name(path.stem + "_resources.json").write_text(json.dumps(resources, indent=2) + "\n")
if not path.exists():
    raise SystemExit("The simulator exited without its required result report.")
data = json.loads(path.read_text(encoding="utf-8"))
data.setdefault("resources", {}).update(resources)
temporary = path.with_suffix(path.suffix + ".tmp")
temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
temporary.replace(path)
if data.get("passed") is False:
    raise SystemExit("The simulator report failed its acceptance gate.")
PY
printf 'Single-scoop %s report: %s (peak total GPU %s MiB)\n' "$mode" "$report" "$peak_gpu_mib"
