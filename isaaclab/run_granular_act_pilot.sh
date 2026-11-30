#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ACT_ENV="${ACT_ENV:-$(dirname "$PROJECT_ROOT")/env_act}"
training_runner="${GRANULAR_ACT_RUNNER:-run_granular_act_pilot.py}"
case "$training_runner" in
  run_granular_act_pilot.py|run_granular_act_repair.py) ;;
  *) printf 'Unknown bounded ACT runner.\n' >&2; exit 2 ;;
esac
training_output=""
arguments=("$@")
while (( $# )); do
  if [[ "$1" == --output-dir ]]; then training_output="$2"; shift 2; else shift; fi
done
[[ -n "$training_output" ]] || { printf 'A fresh --output-dir is required.\n' >&2; exit 2; }
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/wheel-loader-single-scoop-${UID}.lock"
flock -n 9 || { printf 'Another wheel-loader simulation or training run is active.\n' >&2; exit 2; }
gpu_free_mib="$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)"
available_ram_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
if (( gpu_free_mib < 14000 || available_ram_kib < 16777216 )); then
  printf 'Insufficient free GPU or system memory for the ACT pilot.\n' >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MALLOC_ARENA_MAX=4
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
training_pid=""
trap 'if [[ -n "$training_pid" ]]; then kill -TERM "$training_pid" 2>/dev/null || true; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$ACT_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/$training_runner" "${arguments[@]}" &
training_pid=$!
peak_gpu_mib=0
minimum_ram_kib="$available_ram_kib"
guard_reason=""
while kill -0 "$training_pid" 2>/dev/null; do
  used_gpu_mib="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)"
  available_ram_kib="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
  if (( used_gpu_mib > peak_gpu_mib )); then peak_gpu_mib="$used_gpu_mib"; fi
  if (( available_ram_kib < minimum_ram_kib )); then minimum_ram_kib="$available_ram_kib"; fi
  if (( used_gpu_mib > 18000 || available_ram_kib < 8388608 )); then
    guard_reason="GPU or system memory guard exceeded"
    kill -TERM "$training_pid" 2>/dev/null || true
    break
  fi
  sleep 1
done
set +e
wait "$training_pid"
status=$?
set -e
training_pid=""
python3 - "$training_output" "$peak_gpu_mib" "$minimum_ram_kib" "$guard_reason" "$status" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
resources = {"peak_total_gpu_mib": int(sys.argv[2]),
             "minimum_available_memory_gib": int(sys.argv[3]) / 1048576,
             "guard_reason": sys.argv[4] or None, "exit_code": int(sys.argv[5])}
root.parent.mkdir(parents=True, exist_ok=True)
(root.parent / (root.name + "_resources.json")).write_text(json.dumps(resources, indent=2) + "\n")
report = root / "report.json"
if report.exists():
    value = json.loads(report.read_text())
    value["resources"] = resources
    report.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    if not value.get("passed"):
        raise SystemExit("ACT pilot did not pass its result gate.")
elif int(sys.argv[5]) == 0:
    raise SystemExit("ACT exited without its mandatory result report.")
PY
if [[ -n "$guard_reason" ]]; then printf 'ACT pilot stopped by its memory guard.\n' >&2; exit 86; fi
exit "$status"
