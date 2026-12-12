#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
source scripts/env.sh
if [[ $# == 0 ]]; then set -- --check; fi
exec "$RT_CORE_PYTHON" -m rt_core.engine.train_entry "$@"
