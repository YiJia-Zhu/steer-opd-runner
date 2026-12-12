#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/scripts/env.sh"
exec "$RT_CORE_PYTHON" "$root/scripts/run_job.py" "$@"
