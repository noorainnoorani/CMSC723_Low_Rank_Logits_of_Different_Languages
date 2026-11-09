#!/usr/bin/env bash
# Fixed 48-token runs, seeds 0-299, for languages outside the configured grid.
# Usage: scripts/run_seed_variability_extra.sh "fr de es ar" 5 6 7
# Restart-safe: finished matrices are skipped, so workers can be stopped and restarted on other GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
langs=$1; shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=/export/hibiki/hf XDG_CACHE_HOME=/export/hibiki/.cache TOKENIZERS_PARALLELISM=false
export TRITON_HOME=/export/hibiki/cache/triton TRITON_CACHE_DIR=/export/hibiki/cache/triton/cache TORCHINDUCTOR_CACHE_DIR=/export/hibiki/cache/inductor
log=logs/seed_variability_extra
mkdir -p "$log"
LANGS="$langs" .venv/bin/python - <<'PY'
import json, os
from lrm.config import MATRIX_DIR
runs = [(s, l) for s in range(300) for l in os.environ['LANGS'].split()
        if not all((MATRIX_DIR / f'wikipedia_olmo2-1b_{l}_fixed48_H300_F300_k50_s{s}_bfloat16.{e}').exists()
                   for e in ('json', 'npy'))]
json.dump(runs, open('logs/seed_variability_extra/tasks.json', 'w'))
print('Remaining matrices:', len(runs), flush=True)
PY
i=0; n=$#; pids=()
for gpu in "$@"; do
  CUDA_VISIBLE_DEVICES=$gpu nice -n 5 .venv/bin/python -u scripts/seed_variability.py \
    --worker "$i" --workers "$n" --tasks "$log/tasks.json" > "$log/gpu$gpu.log" 2>&1 &
  pids+=("$!"); i=$((i + 1))
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "exit $status" >> "$log/run.log"
exit "$status"
