#!/usr/bin/env bash
# Fixed 48-token runs, seeds 0–299; distribute unfinished runs over eight GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UV_CACHE_DIR=/tmp/lrm-uv-cache
mkdir -p logs/seed_variability_gpu
uv run --no-sync python - <<'PY'
import json
from lrm.arrays import array_exists
from lrm.config import CONFIG, MATRIX_DIR
runs = []
for seed in range(300):
    for lang in CONFIG['wikipedia_langs']:
        tag = f'wikipedia_olmo2-1b_{lang}_fixed48_H300_F300_k50_s{seed}_bfloat16'
        if not ((MATRIX_DIR / f'{tag}.json').exists() and array_exists(MATRIX_DIR / f'{tag}.npz')):
            runs.append((seed, lang))
with open('logs/seed_variability_gpu/tasks.json', 'w') as f:
    json.dump(runs, f)
print('Remaining matrices:', len(runs), flush=True)
PY
pids=()
for gpu in {0..7}; do
  CUDA_VISIBLE_DEVICES="$gpu" uv run --no-sync python -u scripts/seed_variability.py --worker "$gpu" --workers 8 --tasks logs/seed_variability_gpu/tasks.json > "logs/seed_variability_gpu/gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status == 0 )); then
  MPLCONFIGDIR=/tmp/lrm-mpl uv run --no-sync python scripts/plot_basic_seed_variability.py
fi
exit "$status"
