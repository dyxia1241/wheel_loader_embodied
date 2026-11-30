#!/usr/bin/env bash
# One reusable, guarded command for the evolving 160-particle task.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SINGLE_SCOOP_REPORT="${SINGLE_SCOOP_REPORT:-$PROJECT_ROOT/isaaclab/logs/granular_multicycle/supervised_transfer_$(date +%Y%m%d_%H%M%S)_$$/report.json}"
if [[ -e "$SINGLE_SCOOP_REPORT" ]]; then
  printf 'Report already exists; choose a new output path: %s\n' "$SINGLE_SCOOP_REPORT" >&2
  exit 2
fi
exec "$PROJECT_ROOT/isaaclab/run_single_scoop_assay.sh" current-geometry-expert \
  --supervised-greedy --max-trips 24 --max-seconds 1800 \
  --no-delivery-seconds 180 "$@"
