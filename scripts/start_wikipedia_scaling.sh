#!/usr/bin/env bash
# HPC B: build one English Wikipedia 10K matrix across GPU 0–3 (or 0–2).
set -euo pipefail
task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task_root"
gpus=("$@")
if [[ ${#gpus[@]} == 0 ]]; then gpus=(0 1 2 3); fi
for gpu in "${gpus[@]}"; do
    [[ "$gpu" =~ ^[0-3]$ ]] || { echo 'Use GPU indices 0–3.' >&2; exit 2; }
done
command -v tmux >/dev/null
model_directory="$task_root/data/scale_models/olmo2-1b"
[[ -f "$model_directory/model_verified.json" ]] || { echo 'Prepare verified local model weights first.' >&2; exit 1; }
for gpu in "${gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit('Requested GPU unavailable')
free, _ = torch.cuda.mem_get_info()
if free < 12 * 2**30:
    raise SystemExit('Less than 12 GiB free on requested GPU')
PY
done
.venv/bin/python scripts/run_wikipedia_scaling.py --model-path "$model_directory" --prepare-only
mkdir -p logs/wikipedia_scaling
server=cmsc723-wikipedia-scaling
session=wikipedia-scaling
for gpu in "${gpus[@]}"; do
    pane="$session:gpu$gpu"
    printf -v command 'cd %q && export CUDA_VISIBLE_DEVICES=%q OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 && exec .venv/bin/python -u scripts/run_wikipedia_scaling.py --worker gpu%s --model-path %q >> logs/wikipedia_scaling/gpu%s.log 2>&1' "$task_root" "$gpu" "$gpu" "$model_directory" "$gpu"
    if ! tmux -L "$server" has-session -t "$session" 2>/dev/null; then
        tmux -L "$server" new-session -d -s "$session" -n "gpu$gpu" bash --noprofile --norc -c "$command"
    elif tmux -L "$server" list-windows -t "$session" -F '#{window_name}' | grep -Fxq "gpu$gpu"; then
        if [[ $(tmux -L "$server" display-message -p -t "$pane" '#{pane_dead}') == 1 ]]; then
            tmux -L "$server" respawn-pane -t "$pane" bash --noprofile --norc -c "$command"
        else
            echo "$pane already active; left it running."
            continue
        fi
    else
        tmux -L "$server" new-window -d -t "$session" -n "gpu$gpu" bash --noprofile --norc -c "$command"
    fi
    tmux -L "$server" set-window-option -t "$pane" remain-on-exit on
    tmux -L "$server" set-window-option -t "$pane" automatic-rename off
    echo "Started GPU $gpu: logs/wikipedia_scaling/gpu${gpu}.log"
done
echo "Attach: tmux -L $server attach -t $session"
echo 'Status: .venv/bin/python scripts/wikipedia_scaling_status.py'
