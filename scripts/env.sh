#!/usr/bin/env bash
RT_CORE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || return 1
export RT_CORE_PYTHON="${RT_CORE_PYTHON:-${RT_CORE_ROOT}/.venv-opd/bin/python}"
if [[ ! -x "$RT_CORE_PYTHON" ]]; then
    printf 'Cannot use Python at %s. Repair .venv-opd or set RT_CORE_PYTHON to a working environment.\n' "$RT_CORE_PYTHON" >&2
    return 1
fi
RT_CORE_PREFIX=$(cd -- "$(dirname -- "$RT_CORE_PYTHON")/.." && pwd) || return 1
export PYTHONPATH="${RT_CORE_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1
export HF_HOME="${RT_CORE_ROOT}/.cache/huggingface"
export HF_DATASETS_CACHE="${RT_CORE_ROOT}/.cache/datasets"
export XDG_CACHE_HOME="${RT_CORE_ROOT}/.cache"
export TORCH_HOME="${RT_CORE_ROOT}/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="${RT_CORE_ROOT}/.cache/torchinductor"
export TORCH_EXTENSIONS_DIR="${RT_CORE_ROOT}/.cache/torch_extensions"
export FLASHINFER_WORKSPACE_BASE="${RT_CORE_ROOT}"
export TRITON_CACHE_DIR="${RT_CORE_ROOT}/.cache/triton"
export CUDA_CACHE_PATH="${RT_CORE_ROOT}/.cache/cuda"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_HOME="${RT_CORE_PREFIX}/lib/python3.12/site-packages/nvidia/cu13"
if [[ -n "${RT_CORE_CUDA_HOME:-}" ]]; then
    CUDA_HOME="$RT_CORE_CUDA_HOME"
elif [[ -x /usr/local/cuda-13.0/bin/nvcc ]]; then
    CUDA_HOME=/usr/local/cuda-13.0
elif [[ -x "${RT_CORE_ROOT}/.runtime/cuda-13.0/bin/nvcc" ]]; then
    export RT_CORE_CUDA_HOME="${RT_CORE_ROOT}/.runtime/cuda-13.0"
    CUDA_HOME="$RT_CORE_CUDA_HOME"
fi
export PATH="${RT_CORE_PREFIX}/bin:${CUDA_HOME}/bin:${PATH}"
export PIP_CACHE_DIR="${RT_CORE_ROOT}/.cache/pip"
export UV_CACHE_DIR="${RT_CORE_ROOT}/.cache/uv"
export TMPDIR="${RT_CORE_ROOT}/.runtime/tmp"
export RAY_TMPDIR="${RT_CORE_ROOT}/r"
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export RT_CORE_WORKERS="${RT_CORE_WORKERS:-16}"
mkdir -p "$TMPDIR" "$RAY_TMPDIR" "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"

case "${BASH_SOURCE[1]:-}" in
    ''|run_pipeline.sh|*/run_pipeline.sh|run_verl.sh|*/run_verl.sh) rt_select_engine=1 ;;
    *) if [[ "${1:-}" == --training ]]; then rt_select_engine=1; else rt_select_engine=0; fi ;;
esac
if [[ "$rt_select_engine" == 1 ]]; then
    rt_engine_src=$("$RT_CORE_PYTHON" "$RT_CORE_ROOT/scripts/prep_runtime.py") || return 1
    export PYTHONPATH="$rt_engine_src:$PYTHONPATH"
    unset rt_engine_src
fi
unset rt_select_engine
