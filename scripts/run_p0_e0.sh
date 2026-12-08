#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/runtime_env.sh
exec "$STEER_OPD_PYTHON" scripts/run_p0_e0.py "$@"
