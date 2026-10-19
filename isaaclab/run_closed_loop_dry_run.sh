#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_ENV="${TRAIN_ENV:-$(dirname "$PROJECT_ROOT")/env_train}"
PYTHON="$TRAIN_ENV/bin/python"
CONFIG_DIR="$PROJECT_ROOT/isaaclab/configs/closed_loop"
DATASET="$PROJECT_ROOT/isaaclab/data/smoke_expert.hdf5"
MODEL="$PROJECT_ROOT/isaaclab/artifacts/smoke_bc_policy.npz"
MANIFEST="$PROJECT_ROOT/isaaclab/artifacts/smoke_bc_policy.json"
DEPLOY_REPORT="$PROJECT_ROOT/isaaclab/logs/closed_loop/deploy.json"

if [[ ! -x "$PYTHON" ]]; then
  printf 'Missing CPU-only environment: %s\n' "$TRAIN_ENV" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=""
"$PYTHON" "$PROJECT_ROOT/isaaclab/scripts/closed_loop/plan_training_run.py" \
  --config "$CONFIG_DIR/training_state_bc.json" --dataset "$DATASET" \
  --output "$PROJECT_ROOT/isaaclab/artifacts/training_plan.json"
"$PYTHON" "$PROJECT_ROOT/isaaclab/scripts/closed_loop/preflight_policy_deployment.py" \
  --config "$CONFIG_DIR/deployment_headless.json" --manifest "$MANIFEST" \
  --model "$MODEL" --dataset "$DATASET" \
  --output "$PROJECT_ROOT/isaaclab/artifacts/deployment_preflight.json"
"$PYTHON" "$PROJECT_ROOT/isaaclab/scripts/closed_loop/evaluate_policy_report.py" \
  --config "$CONFIG_DIR/evaluation_smoke.json" --deployment-report "$DEPLOY_REPORT" \
  --output "$PROJECT_ROOT/isaaclab/logs/closed_loop/evaluation.json"
"$PYTHON" "$PROJECT_ROOT/isaaclab/scripts/closed_loop/register_release_candidate.py" \
  --manifest "$MANIFEST" \
  --preflight "$PROJECT_ROOT/isaaclab/artifacts/deployment_preflight.json" \
  --evaluation "$PROJECT_ROOT/isaaclab/logs/closed_loop/evaluation.json" \
  --output "$PROJECT_ROOT/isaaclab/artifacts/release_candidate.json"

printf 'CLOSED_LOOP_DRY_RUN_PASS optimizer_steps=0 simulator_started=false actions_sent=0\n'
