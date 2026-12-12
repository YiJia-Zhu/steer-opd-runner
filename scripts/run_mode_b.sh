#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# <= 1 )); then
    case "${1:---check}" in
        --check|--prepare|--run) exec bash scripts/run_job.sh configs/templates/mode_b_full.json "$@" ;;
    esac
fi
source scripts/env.sh
dynamic_src=$("$RT_CORE_PYTHON" scripts/prep_runtime.py --mode-b)
export PYTHONPATH="$dynamic_src:$PYTHONPATH"
if [[ $# == 0 ]]; then set -- --check; fi
exec "$RT_CORE_PYTHON" -m rt_core.engine.train_entry --diag-metrics "$@"
