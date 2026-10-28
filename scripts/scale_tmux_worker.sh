#!/usr/bin/env bash
set -euo pipefail
task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task_root"
gpu=${1:?GPU index required}
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_CACHE="$task_root/data/hf_scale_cache"
mkdir -p logs/scale10k
model_directory="$task_root/data/scale_models/olmo2-1b"
.venv/bin/python -u scripts/prepare_scale_model.py --worker "gpu$gpu" --model olmo2-1b \
    --out "$model_directory" --revision a1847dff35000b4271fa70afc5db10fd29fedbdf \
    2>&1 | tee -a "logs/scale10k/gpu${gpu}.log"
.venv/bin/python -u scripts/run_checkpointed_scale.py --worker "gpu$gpu" \
    --model olmo2-1b --langs en --sizes 5000 --max-n 10000 \
    --model-path "$model_directory" \
    --milestones 300 500 1000 2000 3000 \
    --checkpoint-seconds 30 --chunk-tokens 12000 --max-chunk 256 \
    2>&1 | tee -a "logs/scale10k/gpu${gpu}.log"
