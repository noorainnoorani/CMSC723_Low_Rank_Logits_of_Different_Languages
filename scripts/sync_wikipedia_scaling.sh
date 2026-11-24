#!/usr/bin/env bash
# Pull summaries only; --watch keeps the local alpha figure current until completion.
set -euo pipefail
task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$task_root"
watch=false
if [[ ${1:-} == --watch && $# == 1 ]]; then watch=true
elif [[ $# != 0 ]]; then echo 'Usage: bash scripts/sync_wikipedia_scaling.sh [--watch]' >&2; exit 2
fi
mkdir -p logs/wikipedia_scaling results/wikipedia_scaling/olmo2-1b/en
exec 9> logs/wikipedia_scaling/sync.lock
flock -n 9 || { echo 'A Wikipedia result sync is already running.' >&2; exit 1; }
host=${WIKIPEDIA_SCALE_HOST:-umd.b}
remote_root=${WIKIPEDIA_SCALE_REMOTE_ROOT:-/export/hibiki/CMSC723}
local_results=results/wikipedia_scaling/olmo2-1b/en
while true; do
    if rsync -a -e "ssh -F $HOME/.ssh/config -o BatchMode=yes -o ConnectTimeout=15" \
        --exclude='blocks/' --exclude='samples.json' --exclude='*.npy' --exclude='*.npz' \
        --exclude='.array-locks' --exclude='.npy-cache' \
        --exclude='*.lock' --exclude='*.tmp*' \
        "$host:$remote_root/$local_results/" "$local_results/"; then
        if compgen -G "$local_results/n*.spectrum.json" >/dev/null; then
            .venv/bin/python scripts/report/plot_wikipedia_scaling.py
            if compgen -G 'results/reproduction_scaling/olmo1b/n*.spectrum.json' >/dev/null; then
                .venv/bin/python scripts/report/plot_reproduction_scaling.py
            fi
        fi
        if [[ -f "$local_results/done.json" ]]; then
            echo 'All Wikipedia scaling spectra retrieved; local alpha figure is complete.'
            break
        fi
    elif [[ "$watch" != true ]]; then
        exit 1
    fi
    [[ "$watch" == true ]] || break
    sleep 300
done
