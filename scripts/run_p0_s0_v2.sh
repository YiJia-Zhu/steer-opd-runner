#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/runtime_env.sh

output="${P0_S0_V2_OUTPUT:-outputs/step_6_summary/p0_v2/s0_v2}"
base_s0="${P0_S0_OUTPUT:-outputs/step_6_summary/p0_v2/s0}"
easysteer="$STEER_OPD_ROOT/.venv-easysteer/bin/python"
wait_seconds="${P0_GPU_WAIT_SECONDS:-120}"

mkdir -p "$output"
exec 9>"$output/s0_v2.lock"
flock -n 9

gpu_stage() {
    local stage="$1" attempt
    shift 1
    attempt=$(mktemp -d "$TMPDIR/p0_s0_v2_${stage}.XXXXXXXX")
    PYTHONPATH="$PYTHONPATH:$STEER_OPD_ROOT/.runtime/easysteer-plugin" \
        "$STEER_OPD_PYTHON" scripts/run_on_idle_gpus.py --count 1 \
        --run-dir "$attempt" --wait-seconds "$wait_seconds" -- \
        "$easysteer" -m steer_opd.p0_s0_v2 "$stage" --output "$output" --base-s0 "$base_s0" "$@"
}

# 1. CPU (~15s): grade existing pp=2.0 teacher_rollouts.json (1024 questions)
"$STEER_OPD_PYTHON" -m steer_opd.p0_s0_v2 grade-teacher --output "$output" --base-s0 "$base_s0"

# 2. EasySteer vLLM GPU (~2-3 min): sample initial student (16K, n=1) on teacher-correct pool (256..1023)
gpu_stage sample-probe

# 3. CPU (~10s): grade student probe rollouts & lock 64-question 16K paired probe set (normal EOS + both correct)
"$STEER_OPD_PYTHON" -m steer_opd.p0_s0_v2 select-probe --output "$output" --base-s0 "$base_s0"

# 4. EasySteer vLLM GPU (~1.5 min): pure prefill L29/L35/L39 pooling (teacher fit 128 + probe 64 + student probe 64)
gpu_stage pool-activations

# 5. CPU (~2s): fit 4-way style variants (A/B/C/D) + paired/global 2B + geometry/cosine matrix
"$STEER_OPD_PYTHON" -m steer_opd.p0_s0_v2 fit-directions --output "$output" --base-s0 "$base_s0"

# 6. EasySteer vLLM GPU (~12-15 min, single engine load, zero HF):
#    Route 2 projections + Vanilla baseline + all 30 Route 1 conditions (D 18-grid + A/B/C L35&L39 ablation)
gpu_stage score-easysteer "$@"

# 7. CPU (~15s): full S0-v2 offline diagnostic report
"$STEER_OPD_PYTHON" -m steer_opd.p0_s0_v2 report --output "$output" --base-s0 "$base_s0"
