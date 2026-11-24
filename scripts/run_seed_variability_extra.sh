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
log=${LOG:-logs/seed_variability_extra}
export SEEDS=${SEEDS:-300} LMIN=${LMIN:-48} LOGDIR=$log  # e.g. SEEDS=100 LMIN=12: conventional 12-48 token window
export MODEL=${MODEL:-olmo2-1b}  # e.g. MODEL=olmo2-7b
export N=${N:-300}  # histories = futures per matrix, e.g. N=2000
mkdir -p "$log"
LANGS="$langs" .venv/bin/python - <<'PY'
import json, os
from lrm.arrays import array_exists
from lrm.config import MATRIX_DIR
lmin = int(os.environ['LMIN'])
d, length = (MATRIX_DIR, 'fixed48') if lmin == 48 else (MATRIX_DIR / 'token_window_seeds', f'tokens{lmin}-48')
def finished(lang, seed):
    tag = f'wikipedia_{os.environ["MODEL"]}_{lang}_{length}_H{os.environ["N"]}_F{os.environ["N"]}_k50_s{seed}_bfloat16'
    return (d / f'{tag}.json').exists() and array_exists(d / f'{tag}.npz')
runs = [(s, l) for s in range(int(os.environ['SEEDS'])) for l in os.environ['LANGS'].split()
        if not finished(l, s)]
json.dump(runs, open(os.environ['LOGDIR'] + '/tasks.json', 'w'))
print('Remaining matrices:', len(runs), flush=True)
PY
i=0; n=$#; pids=()
for gpu in "$@"; do
  CUDA_VISIBLE_DEVICES=$gpu nice -n 5 .venv/bin/python -u scripts/seed_variability.py \
    --model "$MODEL" --n "$N" --chunk-tokens "${CHUNK_TOKENS:-6000}" --max-chunk "${MAX_CHUNK:-64}" --worker "$i" --workers "$n" --l-min "$LMIN" --tasks "$log/tasks.json" > "$log/gpu$gpu.log" 2>&1 &
  pids+=("$!"); i=$((i + 1))
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "exit $status" >> "$log/run.log"
exit "$status"
