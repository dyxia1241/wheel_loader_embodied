#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIP_ROOT="$(dirname "$PROJECT_ROOT")"
LEROBOT_ENV="${LEROBOT_ENV:-$MANIP_ROOT/env_lerobot}"
run_stamp="$(date -u +%Y%m%dT%H%M%S%NZ)"
REPORT_ROOT="${GRANULAR_RGB_REPORT_ROOT:-$PROJECT_ROOT/isaaclab/logs/granular_rgb_episode_smoke_${run_stamp}}"
DATASET_ROOT="${GRANULAR_RGB_DATASET_ROOT:-$PROJECT_ROOT/isaaclab/data/lerobot/wheel_loader_granular_rgb_smoke_${run_stamp}}"

mkdir -p "$REPORT_ROOT"
python3 - "$PROJECT_ROOT" "$REPORT_ROOT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root, output = map(Path, sys.argv[1:])
files = list((root / "isaaclab/wheel_loader_task").glob("*.py"))
files += [root / "isaaclab/scripts/lerobot/collect_granular_staged_episode.py"]
files += [root / "isaaclab/lerobot_bridge" / name for name in ("granular_contract.py", "contract.py", "hopper_contract.py", "staging.py")]
snapshot = {"schema": "granular_rgb_capture_source_v1", "files": {
    str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)
}}
(output / "source_snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")
PY

SINGLE_SCOOP_REPORT="$REPORT_ROOT/collection.json" \
  "$PROJECT_ROOT/isaaclab/run_single_scoop_assay.sh" collect-rgb
SINGLE_SCOOP_REPORT="$REPORT_ROOT/replay.json" \
  "$PROJECT_ROOT/isaaclab/run_single_scoop_assay.sh" replay-rgb

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
"$LEROBOT_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/lerobot/convert_granular_staged_episode.py" \
  --staging-dir "$REPORT_ROOT/staging" --output-dir "$DATASET_ROOT" --report "$REPORT_ROOT/conversion.json"

python3 - "$REPORT_ROOT" <<'PY'
import json
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
reports = {name: json.loads((root / f"{name}.json").read_text()) for name in ("collection", "replay", "conversion")}
if not all(report["passed"] for report in reports.values()):
    raise SystemExit("A granular recording gate did not pass.")
summary = {
    "schema": "wheel_loader_granular_rgb_episode_smoke_v1",
    "passed": True, "episodes": 1, "frames": reports["conversion"]["frames"],
    "completed_cycles": reports["replay"]["completed_cycles"],
    "stable_delivered": reports["replay"]["stable_delivered"],
    "maximum_replay_state_error": reports["replay"]["maximum_privileged_state_error"],
    "dataset_dir": reports["conversion"]["dataset_dir"],
    "dataset_bytes": reports["conversion"]["dataset_bytes"],
    "actor_state_dim": 23, "action_dim": 4, "privileged_qa_dim": 996,
    "fps": 30, "recording_truncated": True,
    "whole_pile_completed": reports["conversion"]["whole_pile_completed"],
    "training_started": False, "hub_upload": False,
    "source_snapshot_sha256": hashlib.sha256((root / "source_snapshot.json").read_bytes()).hexdigest(),
    "resources": {name: report.get("resources", {}) for name, report in reports.items()},
}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
