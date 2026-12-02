#!/usr/bin/env bash
# Usage: bash scripts/run_quick_opd.sh {vanilla|static|dynamic} [--check|--prepare|--run] [training arguments]
set -euo pipefail
method="${1:-}"
case "$method" in
    vanilla) runtime_args=(--baseline) ;;
    static) runtime_args=() ;;
    dynamic) runtime_args=(--dynamic-sv) ;;
    *) echo 'Usage: bash scripts/run_quick_opd.sh {vanilla|static|dynamic} [--check|--prepare|--run] [training arguments]' >&2; exit 2 ;;
esac
shift
mode="${1:---check}"
case "$mode" in
    --check|--prepare|--run) ;;
    *) echo 'Specify --check, --prepare, or --run before training arguments' >&2; exit 2 ;;
esac
if (( $# )); then shift; fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# == 0 )) && [[ "$method" != static ]]; then
    exec bash scripts/run_opd.sh "configs/opd/${method}_quick.json" "$mode"
fi
source scripts/runtime_env.sh
quick_src=$("$STEER_OPD_PYTHON" scripts/prepare_training_runtime.py --quick "${runtime_args[@]}")
export PYTHONPATH="$quick_src:$PYTHONPATH"
if [[ "$mode" != --run ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec "$STEER_OPD_PYTHON" -m steer_opd.training.verl_entry "$mode" \
    --run-name "quick_$method" --overlap-metrics "$@"
