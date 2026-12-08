#!/usr/bin/env bash
#SBATCH --job-name=dapo35b-pp2
#SBATCH --gres=gpu:pilot:2
#SBATCH --time=1-08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --signal=B:USR1@120
#SBATCH --no-requeue
set -euo pipefail

cd -- "$SLURM_SUBMIT_DIR"
campaign=$(realpath -- "$1")
model="${DAPO_TEACHER_MODEL:-$HOME/data/huggingface_models/Qwen3.5-35B-A3B}"
tokenizer="$PWD/assets/metadata/Qwen3.5-35B-A3B"
python_bin="${DAPO_TEACHER_PYTHON:-$PWD/.venv-dapo-teacher/bin/python}"
export PYTHONPATH="$campaign:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
exec "$python_bin" -u "$campaign/run_dapo_teacher.py" --data "$campaign/data" --output "$campaign" \
    --model "$model" --tokenizer "$tokenizer"
