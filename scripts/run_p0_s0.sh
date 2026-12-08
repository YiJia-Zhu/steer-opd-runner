#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/runtime_env.sh

output="${P0_S0_OUTPUT:-outputs/step_6_summary/p0_v2/s0}"
teacher_cache="${P0_REFERENCE_OUTPUT:-outputs/step_1_rollout/p0_v2/teacher_reference}"
reference="${P0_REFERENCE_MODEL:-assets/models/Qwen3.5-0.8B}"
easysteer="$STEER_OPD_ROOT/.venv-easysteer/bin/python"
wait_seconds="${P0_GPU_WAIT_SECONDS:-120}"
inputs=("$STEER_OPD_PYTHON" -m steer_opd.p0_handoff --teacher-cache "$teacher_cache" \
    --output "$output" --reference "$reference")

mode="${1:---check}"
if (( $# > 1 )) || [[ "$mode" != --check && "$mode" != --run ]]; then
    echo 'Usage: bash scripts/run_p0_s0.sh [--check|--run]' >&2
    exit 2
fi
if [[ "$mode" == --check ]]; then
    exec "${inputs[@]}"
fi
mkdir -p "$output"
exec 9>"$output/s0.lock"
flock -n 9
student_state=$("${inputs[@]}" --for-run)

gpu_stage() {
    local execution="$1" module="$2" stage="$3" attempt
    shift 3
    attempt=$(mktemp -d "$TMPDIR/p0_s0_${stage}.XXXXXXXX")
    PYTHONPATH="$PYTHONPATH:$STEER_OPD_ROOT/.runtime/easysteer-plugin" \
        "$STEER_OPD_PYTHON" scripts/run_on_idle_gpus.py --gpu-ids "${GPU_ID:-0}" --count 1 \
        --run-dir "$attempt" --wait-seconds "$wait_seconds" -- "$execution" -m "$module" "$stage" --output "$output" "$@"
}

if [[ "$student_state" == sample_student ]]; then
    gpu_stage "$easysteer" steer_opd.p0_screen sample
else
    echo 'Reusing the committed S0 student rollouts.'
fi
"$STEER_OPD_PYTHON" -m steer_opd.p0_screen grade --output "$output"
"$STEER_OPD_PYTHON" -m steer_opd.p0_screen align --output "$output" --reference "$reference"
gpu_stage "$easysteer" steer_opd.p0_screen fit --teacher-cache "$teacher_cache"
gpu_stage "$STEER_OPD_PYTHON" steer_opd.p0_scoring reference --reference "$reference"
gpu_stage "$STEER_OPD_PYTHON" steer_opd.p0_scoring teacher
gpu_stage "$STEER_OPD_PYTHON" steer_opd.p0_scoring gradients
"$STEER_OPD_PYTHON" -m steer_opd.p0_report --output "$output"
gpu_stage "$STEER_OPD_PYTHON" steer_opd.p0_teacher_eval evaluate
"$STEER_OPD_PYTHON" -m steer_opd.p0_teacher_eval finish --output "$output"
