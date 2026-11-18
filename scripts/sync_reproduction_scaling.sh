#!/usr/bin/env bash
# Retrieve only small CPU-reanalysis results; --watch follows through completion.
set -euo pipefail
task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task_root"
watch=false
if [[ ${1:-} == --watch && $# == 1 ]]; then watch=true
elif [[ $# != 0 ]]; then echo 'Usage: bash scripts/sync_reproduction_scaling.sh [--watch]' >&2; exit 2
fi
mkdir -p logs/reproduction_scaling results/reproduction_scaling/olmo1b
exec 9> logs/reproduction_scaling/sync.lock
flock -n 9 || { echo 'A reproduction scaling sync is already running.' >&2; exit 1; }
host=${REPRODUCTION_SCALE_HOST:-umd.b}
remote_root=${REPRODUCTION_SCALE_REMOTE_ROOT:-/export/hibiki/CMSC723}
local_results=results/reproduction_scaling/olmo1b
while true; do
    if rsync -a -e "ssh -F $HOME/.ssh/config -o BatchMode=yes -o ConnectTimeout=15" \
        --exclude='*.lock' --exclude='*.tmp*' \
        "$host:$remote_root/$local_results/" "$local_results/"; then
        if compgen -G "$local_results/n*.spectrum.json" >/dev/null; then
            .venv/bin/python scripts/report/plot_reproduction_scaling.py
        fi
        if [[ -f "$local_results/done.json" ]]; then
            echo 'All reproduction scaling results retrieved; figures are complete.'
            break
        fi
    elif [[ "$watch" != true ]]; then
        exit 1
    fi
    [[ "$watch" == true ]] || break
    sleep 60
done
