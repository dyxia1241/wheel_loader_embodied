#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Please source this file: source ./activate_env.sh"
  exit 1
fi

WHEEL_LOADER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/humble/setup.bash
source "${WHEEL_LOADER_ROOT}/.venv/bin/activate"

if [[ -f "${WHEEL_LOADER_ROOT}/install/setup.bash" ]]; then
  source "${WHEEL_LOADER_ROOT}/install/setup.bash"
fi

# Conservative defaults for shared workstations.
export CMAKE_BUILD_PARALLEL_LEVEL=2
export MAKEFLAGS="-j2"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export COLCON_DEFAULTS_FILE="${WHEEL_LOADER_ROOT}/colcon.defaults.yaml"

unset WHEEL_LOADER_ROOT
