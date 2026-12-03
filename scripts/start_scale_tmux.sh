#!/usr/bin/env bash
# Start/resume the English n=5000 experiment. Default: physical GPU 4.
set -euo pipefail
task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task_root"
command -v tmux >/dev/null
gpu=${1:-4}
if [[ $# -gt 1 || ! "$gpu" =~ ^[0-9]+$ ]]; then
    echo 'Usage: bash scripts/start_scale_tmux.sh [GPU index, default 4]' >&2
    exit 2
fi
CUDA_VISIBLE_DEVICES="$gpu" SCALE_PHYSICAL_GPU="$gpu" .venv/bin/python - <<'PY'
import os
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit('GPU unavailable here. Run this script from a normal GPU-enabled SSH terminal.')
free, total = torch.cuda.mem_get_info(0)
print(f"physical GPU {os.environ['SCALE_PHYSICAL_GPU']}: {torch.cuda.get_device_name(0)}, free={free / 2**30:.1f} GiB")
if free < 12 * 2**30:
    raise SystemExit('Less than 12 GiB free; wait for the GPU to become available.')
PY
mkdir -p logs/scale10k
session=scale-10k
server=cmsc723-scale
pane="$session:gpu$gpu"
worker_pid() {
    local pid
    for pid in $(pgrep -u "$UID" -f "([r]un_checkpointed_scale|[p]repare_scale_model).py --worker gpu${gpu}([[:space:]]|$)" || true); do
        if [[ $(readlink "/proc/$pid/cwd" 2>/dev/null || true) == "$task_root" ]]; then
            echo "$pid"
            return 0
        fi
    done
    return 1
}
if running_pid=$(worker_pid); then
    echo "GPU $gpu Python worker is already running (PID $running_pid)."
    echo "Attach: tmux -L $server attach -t $session"
    exit 0
fi

# Start a shell first, then submit the literal worker command. This also repairs
# an existing idle pane instead of mistaking a live shell for a live worker.
if ! tmux -L "$server" has-session -t "$session" 2>/dev/null; then
    tmux -L "$server" -f "$task_root/scripts/scale.tmux.conf" \
        new-session -d -s "$session" -n "gpu$gpu"
elif ! tmux -L "$server" list-windows -t "$session" -F '#{window_name}' | grep -Fxq "gpu$gpu"; then
    tmux -L "$server" new-window -t "$session" -n "gpu$gpu"
elif [[ $(tmux -L "$server" display-message -p -t "$pane" '#{pane_dead}') == 1 ]]; then
    tmux -L "$server" respawn-pane -t "$pane"
fi
tmux -L "$server" set-window-option -t "$pane" remain-on-exit on
tmux -L "$server" set-window-option -t "$pane" automatic-rename off

idle=false
for attempt in {1..50}; do
    current=$(tmux -L "$server" display-message -p -t "$pane" '#{pane_current_command}')
    pane_pid=$(tmux -L "$server" display-message -p -t "$pane" '#{pane_pid}')
    case "$current" in
        bash|-bash|sh|-sh|zsh|-zsh)
            if ! pgrep -P "$pane_pid" >/dev/null; then
                idle=true
                break
            fi
            ;;
        *)
            echo "Pane $pane is busy ($current); left it untouched. Attach and inspect it." >&2
            exit 1
            ;;
    esac
    sleep 0.2
done
if [[ "$idle" != true ]]; then
    echo "Pane $pane has active child processes; left it untouched." >&2
    exit 1
fi
printf -v worker_command 'exec /bin/bash %q %q' "$task_root/scripts/scale_tmux_worker.sh" "$gpu"
tmux -L "$server" send-keys -t "$pane" -l "$worker_command"
tmux -L "$server" send-keys -t "$pane" Enter

running_pid=
for attempt in {1..50}; do
    if running_pid=$(worker_pid); then
        break
    fi
    sleep 0.2
done
if [[ -z "$running_pid" ]]; then
    echo 'Python worker did not start; pane output:' >&2
    tmux -L "$server" capture-pane -p -S -40 -t "$pane" >&2
    exit 1
fi
echo "Python worker started/resumed (PID $running_pid)."
echo "Attach: tmux -L $server attach -t $session"
echo 'Detach with Ctrl-b then d. SSH disconnection does not stop the workers.'
echo "Log: logs/scale10k/gpu${gpu}.log"
echo 'Progress: results/scale10k/olmo2-1b/en/progress.json'
