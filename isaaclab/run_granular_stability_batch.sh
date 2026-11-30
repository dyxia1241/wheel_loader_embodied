#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED_TEXT="${GRANULAR_STABILITY_SEEDS:-42 43 44}"
MAX_STEPS="${GRANULAR_STABILITY_MAX_STEPS:-3600}"

read -r -a SEEDS <<< "$SEED_TEXT"
if (( ${#SEEDS[@]} < 1 || ${#SEEDS[@]} > 10 )); then
  printf 'GRANULAR_STABILITY_SEEDS must contain between 1 and 10 seeds.\n' >&2
  exit 2
fi
for seed in "${SEEDS[@]}"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    printf 'Invalid non-negative integer seed: %s\n' "$seed" >&2
    exit 2
  fi
done
if [[ ! "$MAX_STEPS" =~ ^[0-9]+$ ]] || (( MAX_STEPS < 300 || MAX_STEPS > 3600 )); then
  printf 'GRANULAR_STABILITY_MAX_STEPS must lie in [300, 3600].\n' >&2
  exit 2
fi

seed_tag="$(IFS=_; printf '%s' "${SEEDS[*]}")"
OUTPUT_DIR="${GRANULAR_STABILITY_OUTPUT_DIR:-$PROJECT_ROOT/isaaclab/logs/granular_multicycle/stability_80_${seed_tag}}"
SUMMARY="${GRANULAR_STABILITY_SUMMARY:-$PROJECT_ROOT/isaaclab/logs/granular_multicycle/stability_80_${seed_tag}.json}"
mkdir -p "$OUTPUT_DIR" "$(dirname "$SUMMARY")"

declare -a REPORTS=()
for seed in "${SEEDS[@]}"; do
  report="$OUTPUT_DIR/seed_${seed}.json"
  log="$OUTPUT_DIR/seed_${seed}.log"
  REPORTS+=("$report")
  printf 'GRANULAR_STABILITY_START seed=%s report=%s\n' "$seed" "$report"
  set +e
  GRANULAR_CANARY_PROFILE=80 \
  GRANULAR_CANARY_SEED="$seed" \
  GRANULAR_CANARY_MAX_STEPS="$MAX_STEPS" \
  GRANULAR_CANARY_REPORT="$report" \
    "$PROJECT_ROOT/isaaclab/run_granular_multicycle_canary.sh" \
      --target-cycles 1 >"$log" 2>&1
  launch_status=$?
  set -e
  if (( launch_status == 86 )); then
    printf 'Resource watchdog stopped seed %s; aborting the serial batch.\n' "$seed" >&2
    exit 86
  fi
  if [[ -f "$report" ]]; then
    python3 - "$report" "$launch_status" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
report = json.loads(path.read_text(encoding="utf-8"))
print(
    "GRANULAR_STABILITY_EPISODE "
    f"seed={report['seed']} status={report['status']} "
    f"delivered={report['final_delivered_particles']} "
    f"steps={report['steps']} launch_status={sys.argv[2]}"
)
PY
  else
    printf 'GRANULAR_STABILITY_EPISODE seed=%s status=missing_report launch_status=%s\n' \
      "$seed" "$launch_status"
  fi
done

python3 - "$SUMMARY" "${REPORTS[@]}" <<'PY'
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
report_paths = [Path(value) for value in sys.argv[2:]]
episodes = []
for path in report_paths:
    if not path.exists():
        episodes.append(
            {
                "seed": None,
                "report": str(path.resolve()),
                "accepted": False,
                "status": "missing_report",
            }
        )
        continue
    report = json.loads(path.read_text(encoding="utf-8"))
    accepted = bool(
        report.get("status") == "passed"
        and report.get("success") is True
        and report.get("completed_cycles") == 1
        and report.get("final_delivered_particles", 0)
        >= report.get("minimum_delivered_per_cycle", 3)
        and report.get("final_out_of_bounds_particles") == 0
        and report.get("wheel_material_contact_violation") is False
        and report.get("headless") is True
        and report.get("cameras_enabled") is False
        and report.get("training_started") is False
    )
    resources = report.get("resources", {})
    cycle_data = report.get("cycles", {})
    episodes.append(
        {
            "seed": report.get("seed"),
            "report": str(path.resolve()),
            "accepted": accepted,
            "status": report.get("status"),
            "termination_reason": report.get("termination_reason"),
            "steps": report.get("steps"),
            "simulated_seconds": report.get("simulated_seconds"),
            "loaded_particles": cycle_data.get("cycle_loaded_particles", [0])[0],
            "delivered_particles": cycle_data.get("cycle_delivered_particles", [0])[0],
            "spilled_particles": cycle_data.get("cycle_spilled_particles", [0])[0],
            "max_contained_particles": report.get("max_contained_particles"),
            "max_lifted_contained_particles": report.get(
                "max_lifted_contained_particles"
            ),
            "out_of_bounds_particles": report.get("final_out_of_bounds_particles"),
            "wheel_material_contact_violation": report.get(
                "wheel_material_contact_violation"
            ),
            "peak_process_rss_gib": resources.get("peak_process_rss_gib"),
            "peak_total_gpu_mib": resources.get("peak_total_gpu_mib"),
            "minimum_available_memory_gib": resources.get(
                "minimum_available_memory_gib"
            ),
        }
    )

accepted_count = sum(bool(item["accepted"]) for item in episodes)
episode_count = len(episodes)
numeric = lambda key: [
    item[key] for item in episodes if isinstance(item.get(key), (int, float))
]
gpu_values = numeric("peak_total_gpu_mib")
rss_values = numeric("peak_process_rss_gib")
memory_values = numeric("minimum_available_memory_gib")
summary = {
    "schema": "wheel_loader_granular_stability_batch_v1",
    "status": "passed" if accepted_count == episode_count else "failed",
    "profile": "canary80_single_cycle",
    "execution": "serial_isolated_processes",
    "headless": True,
    "cameras_enabled": False,
    "training_started": False,
    "seeds": [item["seed"] for item in episodes],
    "episode_count": episode_count,
    "accepted_count": accepted_count,
    "success_rate": accepted_count / episode_count if episode_count else 0.0,
    "episodes": episodes,
    "aggregate": {
        "minimum_loaded_particles": min(numeric("loaded_particles"), default=None),
        "minimum_delivered_particles": min(
            numeric("delivered_particles"), default=None
        ),
        "maximum_spilled_particles": max(
            numeric("spilled_particles"), default=None
        ),
        "maximum_peak_total_gpu_mib": max(gpu_values, default=None),
        "maximum_peak_process_rss_gib": max(rss_values, default=None),
        "minimum_available_memory_gib": min(memory_values, default=None),
    },
}
summary_path.parent.mkdir(parents=True, exist_ok=True)
temporary = summary_path.with_suffix(summary_path.suffix + ".tmp")
temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
temporary.replace(summary_path)
print(
    "GRANULAR_STABILITY_BATCH "
    f"status={summary['status']} accepted={accepted_count}/{episode_count} "
    f"summary={summary_path}"
)
raise SystemExit(0 if summary["status"] == "passed" else 1)
PY
