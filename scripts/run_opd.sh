#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/scripts/runtime_env.sh"
exec "$STEER_OPD_PYTHON" "$root/scripts/run_opd.py" "$@"
