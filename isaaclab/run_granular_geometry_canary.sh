#!/usr/bin/env bash
# Explicit current-geometry experiment. Historical pinned replay entrypoints remain intact.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_ENV="${ISAACLAB_ENV:-$(dirname "$PROJECT_ROOT")/IsaacLab/env_isaaclab}"
digest="${GRANULAR_GEOMETRY_DIGEST:-$(python3 "$PROJECT_ROOT/isaaclab/wheel_loader_task/granular_asset_paths.py" digest)}"
if [[ ! "$digest" =~ ^[0-9a-f]{16}$ ]]; then
  printf 'Invalid geometry asset digest.\n' >&2
  exit 2
fi
export GRANULAR_ASSET_DIGEST_OVERRIDE="$digest"
export GRANULAR_CANARY_PROFILE=160
export GRANULAR_CANARY_SEED=42
export GRANULAR_CANARY_REPORT="${GRANULAR_CANARY_REPORT:-$PROJECT_ROOT/isaaclab/logs/granular_multicycle/current_geometry_v1/report.json}"
loader_usd="$PROJECT_ROOT/isaaclab/assets/generated/granular_v5/$digest/loader/wheel_loader_granular/wheel_loader_granular.usda"
# This check uses CPU only and refuses incompatible colliders before Isaac starts.
"$ISAACLAB_ENV/bin/python" "$PROJECT_ROOT/isaaclab/scripts/audit_granular_asset_geometry.py" \
  --loader-usd "$loader_usd" --report "${GRANULAR_CANARY_REPORT%.json}_preflight_geometry.json"
exec "$PROJECT_ROOT/isaaclab/run_granular_multicycle_canary.sh" --require-asset-geometry-match "$@"
