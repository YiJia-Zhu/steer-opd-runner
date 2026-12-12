#!/usr/bin/env bash
set -euo pipefail
method="${1:-}"
case "$method" in
    mode_a) runtime_args=(--mode-a) ;;
    mode_c) runtime_args=() ;;
    mode_b) runtime_args=(--mode-b) ;;
    *) echo 'Usage: bash scripts/run_fast.sh {mode_a|mode_c|mode_b} [--check|--prepare|--run] [training arguments]' >&2; exit 2 ;;
esac
shift
mode="${1:---check}"
case "$mode" in
    --check|--prepare|--run) ;;
    *) echo 'Specify --check, --prepare, or --run before training arguments' >&2; exit 2 ;;
esac
if (( $# )); then shift; fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# == 0 )); then
    exec bash scripts/run_job.sh "configs/templates/${method}_fast.json" "$mode"
fi
source scripts/env.sh
quick_src=$("$RT_CORE_PYTHON" scripts/prep_runtime.py --fast "${runtime_args[@]}")
export PYTHONPATH="$quick_src:$PYTHONPATH"
if [[ "$mode" != --run ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec "$RT_CORE_PYTHON" -m rt_core.engine.train_entry "$mode" \
    --run-name "fast_${method}_job" --diag-metrics "$@"
