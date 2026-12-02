#!/usr/bin/env bash
# Use the formal dynamic JSON by default. Extra arguments select the explicit CLI.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# <= 1 )); then
    case "${1:---check}" in
        --check|--prepare|--run) exec bash scripts/run_opd.sh configs/opd/dynamic_formal.json "$@" ;;
    esac
fi
source scripts/runtime_env.sh
dynamic_src=$("$STEER_OPD_PYTHON" scripts/prepare_training_runtime.py --dynamic-sv)
export PYTHONPATH="$dynamic_src:$PYTHONPATH"
if [[ $# == 0 ]]; then set -- --check; fi
exec "$STEER_OPD_PYTHON" -m steer_opd.training.verl_entry --overlap-metrics "$@"
