#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${repo_dir}/activate_env.sh"
set -u

# Keep any single simulation process below 12 GiB of virtual memory.
ulimit -v 12582912

gui="${1:-true}"
exec ros2 launch wheel_loader_description wheel_loader_gazebo.launch.py gui:="${gui}"
