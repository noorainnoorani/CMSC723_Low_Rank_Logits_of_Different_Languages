#!/usr/bin/env bash
# HPC B: restartable CPU reanalysis of existing reproduction matrix blocks.
set -euo pipefail
task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task_root"
threads=${1:-8}
[[ $# -le 1 && "$threads" =~ ^[1-9][0-9]*$ ]] || { echo 'Usage: bash scripts/start_reproduction_scaling.sh [threads]' >&2; exit 2; }
mkdir -p logs/reproduction_scaling
server=cmsc723-reproduction-scaling
session=reproduction-scaling
printf -v command 'cd %q && exec nice -n 10 env OMP_NUM_THREADS=%q OPENBLAS_NUM_THREADS=%q MKL_NUM_THREADS=%q .venv/bin/python -u scripts/run_reproduction_scaling.py --device cpu --threads %q >> logs/reproduction_scaling/cpu.log 2>&1' \
    "$task_root" "$threads" "$threads" "$threads" "$threads"
if tmux -L "$server" has-session -t "$session" 2>/dev/null; then
    if [[ $(tmux -L "$server" display-message -p -t "$session:cpu" '#{pane_dead}') == 1 ]]; then
        tmux -L "$server" respawn-pane -t "$session:cpu" bash --noprofile --norc -c "$command"
    else
        echo 'Reproduction CPU analysis already active.'
        exit 0
    fi
else
    tmux -L "$server" new-session -d -s "$session" -n cpu bash --noprofile --norc -c "$command"
fi
tmux -L "$server" set-window-option -t "$session:cpu" remain-on-exit on
echo "Started reproduction CPU analysis ($threads threads)."
echo 'Log: logs/reproduction_scaling/cpu.log'
