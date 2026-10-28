#!/usr/bin/env bash
# Start (or resume) the paper reproduction workers, one tmux window per GPU. They survive SSH logout,
# restart after a crash, and resume from checkpoints. Default GPUs: 1 2 3.
#   bash scripts/start_reproduction.sh [GPU ...]
#   tmux -L cmsc723-repro attach -t repro          # detach: Ctrl-b, then d
#   touch logs/reproduction/STOP; pkill -TERM -f "^\.venv/bin/python scripts/run_reproduction.py"   # stop (forced save)
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
gpus=("$@")
[[ ${#gpus[@]} -gt 0 ]] || gpus=(1 2 3)
mkdir -p "$root/logs/reproduction" /export/hibiki/cache/triton/cache /export/hibiki/cache/inductor /export/hibiki/cache/xdg
rm -f "$root/logs/reproduction/STOP"
server=cmsc723-repro
session=repro
for gpu in "${gpus[@]}"; do
    # Everything the worker writes lives on /export: the AFS home is not writable after logout.
    cmd="cd '$root' && while [ ! -e logs/reproduction/STOP ]; do
  env HF_HOME=/export/hibiki/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu \
    TRITON_HOME=/export/hibiki/cache/triton TRITON_CACHE_DIR=/export/hibiki/cache/triton/cache \
    TORCHINDUCTOR_CACHE_DIR=/export/hibiki/cache/inductor XDG_CACHE_HOME=/export/hibiki/cache/xdg \
    .venv/bin/python scripts/run_reproduction.py --worker gpu$gpu >> logs/reproduction/gpu$gpu.log 2>&1 && break
  echo \"\$(date -u +%FT%TZ) worker exited with \$?; restarting in 120 s\" >> logs/reproduction/gpu$gpu.log
  sleep 120
done"
    if pgrep -f "run_reproduction.py --worker gpu$gpu\$" >/dev/null; then
        echo "GPU $gpu: worker already running"
        continue
    fi
    if ! tmux -L "$server" has-session -t "$session" 2>/dev/null; then
        tmux -L "$server" new-session -d -s "$session" -n "gpu$gpu" bash --noprofile --norc -c "$cmd"
    else
        tmux -L "$server" kill-window -t "$session:gpu$gpu" 2>/dev/null || true
        tmux -L "$server" new-window -d -t "$session" -n "gpu$gpu" bash --noprofile --norc -c "$cmd"
    fi
    echo "GPU $gpu: started (log: logs/reproduction/gpu$gpu.log)"
done
