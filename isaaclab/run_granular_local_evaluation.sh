#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_ENV="${ISAACLAB_ENV:-$(dirname "$PROJECT_ROOT")/IsaacLab/env_isaaclab}"
evaluation_runner="${GRANULAR_EVALUATION_RUNNER:-deploy_granular_local_act.py}"
case "$evaluation_runner" in
  deploy_granular_local_act.py|deploy_granular_prepared_act.py) ;;
  *) printf 'Unknown local evaluation runner.\n' >&2; exit 2 ;;
esac
arguments=("$@")
report=""
while (( $# )); do
  if [[ "$1" == --report ]]; then report="$2"; shift 2; else shift; fi
done
[[ -n "$report" ]] || { printf 'A --report path is required.\n' >&2; exit 2; }
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/wheel-loader-single-scoop-${UID}.lock"
flock -n 9 || { printf 'Another wheel-loader run is active.\n' >&2; exit 2; }
gpu_free_mib="$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)"
available_ram_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 14000 || available_ram_kib < 16777216 )); then
  printf 'Insufficient free memory for local policy evaluation.\n' >&2
  exit 2
fi
export GRANULAR_ASSET_DIGEST_OVERRIDE=70b8127a81525f74
export OMNI_KIT_ACCEPT_EULA=yes
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=4
sim_pid=""
trap 'if [[ -n "$sim_pid" ]]; then kill -TERM "$sim_pid" 2>/dev/null || true; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/$evaluation_runner" "${arguments[@]}" &
sim_pid=$!
peak_gpu_mib=0
minimum_ram_kib="$available_ram_kib"
guard_reason=""
while kill -0 "$sim_pid" 2>/dev/null; do
  used_gpu_mib="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)"
  available_ram_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( used_gpu_mib > peak_gpu_mib )); then peak_gpu_mib="$used_gpu_mib"; fi
  if (( available_ram_kib < minimum_ram_kib )); then minimum_ram_kib="$available_ram_kib"; fi
  if (( used_gpu_mib > 18000 || available_ram_kib < 8388608 )); then
    guard_reason="GPU or system memory guard exceeded"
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
python3 - "$report" "$peak_gpu_mib" "$minimum_ram_kib" "$guard_reason" "$status" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
resources = {"peak_total_gpu_mib": int(sys.argv[2]),
    "minimum_available_memory_gib": int(sys.argv[3]) / 1048576,
    "guard_reason": sys.argv[4] or None, "exit_code": int(sys.argv[5])}
path.parent.mkdir(parents=True, exist_ok=True)
path.with_name(path.stem + "_resources.json").write_text(json.dumps(resources, indent=2) + "\n")
if path.exists():
    value = json.loads(path.read_text())
    value["resources"] = {**value.get("resources", {}), **resources}
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    # A measured policy failure is a valid evaluation result. Runtime failures
    # and incomplete evaluations fail this execution gate.
    if not value.get("evaluation_completed"):
        raise SystemExit("Local policy evaluation was not completed.")
elif int(sys.argv[5]) == 0:
    raise SystemExit("Evaluation exited without its mandatory result report.")
PY
if [[ -n "$guard_reason" ]]; then printf 'Evaluation stopped by memory guard.\n' >&2; exit 86; fi
exit "$status"
