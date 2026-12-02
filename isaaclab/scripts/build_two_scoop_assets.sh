#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ISAACLAB_PYTHON="${ISAACLAB_PYTHON:-${REPO_ROOT}/../IsaacLab/env_isaaclab/bin/python}"

if [[ ! -x "${ISAACLAB_PYTHON}" ]]; then
  ISAACLAB_PYTHON="python3"
fi

exec "${ISAACLAB_PYTHON}" "${SCRIPT_DIR}/build_two_scoop_assets.py" "$@"
