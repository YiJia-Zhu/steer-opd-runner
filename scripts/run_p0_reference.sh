#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/runtime_env.sh

output="${P0_REFERENCE_OUTPUT:-outputs/step_1_rollout/p0_v2/teacher_reference}"
case "${1:---check}" in
    --check)
        exec "$STEER_OPD_PYTHON" -m steer_opd.p0_reference check --output "$output"
        ;;
    --run)
        attempt=$(mktemp -d "$TMPDIR/p0_teacher_admission.XXXXXXXX")
        PYTHONPATH="$PYTHONPATH:$STEER_OPD_ROOT/.runtime/easysteer-plugin" \
            "$STEER_OPD_PYTHON" scripts/run_on_idle_gpus.py --gpu-ids "${GPU_ID:-0}" --count 1 \
            --wait-seconds 0 --run-dir "$attempt" -- \
            "$STEER_OPD_ROOT/.venv-easysteer/bin/python" -m steer_opd.p0_reference cache --output "$output"
        exec "$STEER_OPD_PYTHON" -m steer_opd.p0_reference grade --output "$output"
        ;;
    *)
        echo 'Usage: bash scripts/run_p0_reference.sh [--check|--run]' >&2
        exit 2
        ;;
esac
