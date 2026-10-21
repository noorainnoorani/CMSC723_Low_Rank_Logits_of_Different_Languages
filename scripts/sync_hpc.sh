#!/usr/bin/env bash
# Sync this repository with the UMD Math HPC GPU nodes (mathhpavw1202{a,b,c}.math.umd.edu).
# Optional: only useful if you have a Math HPC account. Unreachable nodes are reported as failed.
#
#   scripts/sync_hpc.sh sync [node-a|node-b|node-c|all] [--dry-run]   two-way (unison)
#   scripts/sync_hpc.sh push ...                                       local -> remote mirror (rsync --delete)
#   scripts/sync_hpc.sh pull ...                                       remote -> local mirror (rsync --delete)
#   scripts/sync_hpc.sh resync ...                                     sync, ignoring unison's saved archives
#
# `sync all` makes two passes, so changes made on several nodes reach every node in one call.
# Remote copy: /export/$USER/CMSC723 on each node, with $USER as seen on the node (created if missing).
# Login name: $MATHHPC_USER, or asked once (the default is the User from ~/.ssh/config, if any).
# Authentication: SSH keys if they work; otherwise you are asked for the password once, it is kept
# only in memory and reused for all nodes.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ALL_NODES=(node-a node-b node-c)
declare -A HOSTS=(
    [node-a]="mathhpavw1202a.math.umd.edu"
    [node-b]="mathhpavw1202b.math.umd.edu"
    [node-c]="mathhpavw1202c.math.umd.edu"
)
SSH_OPTS=(-o ConnectTimeout=15 -o ServerAliveInterval=30)

# Not synced: environments, caches, logs and git metadata (commit from your local clone).
# data/ and results/matrices/*.npy are synced, so runs built on a node come back with `pull`/`sync`.
UNISON_IGNORES=(
    -ignore 'Path .git' -ignore 'Path .venv' -ignore 'Path logs' -ignore 'Path results/summary_cache'
    -ignore 'Name __pycache__' -ignore 'Name *.tmp' -ignore 'Name .ipynb_checkpoints'
)
RSYNC_EXCLUDES=(
    --exclude='/.git' --exclude='/.venv' --exclude='/logs' --exclude='/results/summary_cache'
    --exclude='__pycache__' --exclude='*.tmp' --exclude='.ipynb_checkpoints'
)

usage() { sed -n '2,/^set /p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'; }

MODE="${1:-}"; shift || true
case "$MODE" in sync|resync|push|pull) ;; -h|--help|"") usage; exit 0 ;; *) echo "ERROR: unknown mode '$MODE'"; usage; exit 1 ;; esac
TARGET="all"
if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then TARGET="$1"; shift; fi
DRY_RUN=false
for arg in "$@"; do
    case "$arg" in --dry-run) DRY_RUN=true ;; *) echo "ERROR: unknown option '$arg'"; exit 1 ;; esac
done
if [ "$TARGET" = "all" ]; then NODES=("${ALL_NODES[@]}")
elif [ -n "${HOSTS[$TARGET]:-}" ]; then NODES=("$TARGET")
else echo "ERROR: unknown target '$TARGET' (choose from ${ALL_NODES[*]} or all)"; exit 1
fi

# ---------- login name (the HPC user name usually differs from the local one) ----------
HPC_USER="${MATHHPC_USER:-}"
if [ -z "$HPC_USER" ]; then
    default_user="$(ssh -G "${HOSTS[${NODES[0]}]}" 2>/dev/null | awk '$1 == "user" {print $2}')"
    read -rp "Math HPC user name [$default_user]: " HPC_USER
    HPC_USER="${HPC_USER:-$default_user}"
fi

# ---------- authentication: keys if possible, else one password for every node ----------
# Each node is probed once: "key" (key login works), "pass" (needs the password) or "down" (unreachable).
declare -A AUTH
NEED_PASS=false
for node in "${NODES[@]}"; do
    if out="$(ssh "${SSH_OPTS[@]}" -o BatchMode=yes "$HPC_USER@${HOSTS[$node]}" true 2>&1)"; then
        AUTH[$node]=key
    elif grep -qiE 'permission denied|authentication' <<< "$out"; then
        AUTH[$node]=pass; NEED_PASS=true
    else
        AUTH[$node]=down
    fi
done
if [ "$NEED_PASS" = true ]; then
    command -v sshpass >/dev/null || {
        echo "ERROR: SSH key login failed and sshpass is not installed."
        echo "       Install sshpass (e.g. 'sudo apt install sshpass'), or set up SSH keys with ssh-copy-id."
        exit 1
    }
    read -rsp "Math HPC password for $HPC_USER: " SSHPASS; echo
    export SSHPASS                 # read by `sshpass -e`; never written to disk or put on a command line
    trap 'unset SSHPASS' EXIT
fi

# Run a command for a node, through sshpass when that node needs the password.
run() { local node="$1"; shift; if [ "${AUTH[$node]}" = pass ]; then sshpass -e "$@"; else "$@"; fi; }
remote() { run "$1" ssh "${SSH_OPTS[@]}" "$HPC_USER@${HOSTS[$1]}" "$2"; }

# ---------- unison on both sides ----------
UNISON_HELP="Install unison >= 2.52 on the HPC, in your HPC \$HOME:
    1. download the Linux x86_64 static build (\"...-ubuntu-x86_64-static.tar.gz\") from
       https://github.com/bcpierce00/unison/releases
    2. tar -xzf unison-*-static.tar.gz && mkdir -p ~/.local/bin && cp bin/unison ~/.local/bin/
    3. check: ~/.local/bin/unison -version
Versions 2.52 and newer can talk to each other; the local side is $(unison -version 2>/dev/null || echo 'not installed')."
if [[ "$MODE" == sync || "$MODE" == resync ]]; then
    command -v unison >/dev/null || { echo "ERROR: unison is not installed locally (>= 2.52 needed)."; exit 1; }
fi

# One node: resolve its remote directory (once), then sync, push or pull. Returns non-zero on failure.
declare -A REMOTE_DIRS SERVERCMDS
process_node() {
    local node="$1" mode="$2" host="${HOSTS[$1]}" remote_user opts src dst
    echo ""
    echo "=== $mode: $node ($HPC_USER@$host) ==="
    if [ "${AUTH[$node]}" = down ]; then
        echo "FAILED: cannot connect to $host (connection refused or timed out)"; return 1
    fi
    if [ -z "${REMOTE_DIRS[$node]:-}" ]; then
        # $USER is expanded once by the node's shell; unison and rsync need the resolved path.
        # shellcheck disable=SC2016
        remote_user="$(remote "$node" 'echo "$USER"' 2>/dev/null | tail -n1)"
        if [ -z "$remote_user" ]; then
            echo "FAILED: could not read \$USER on $node (wrong password?)"; return 1
        fi
        REMOTE_DIRS[$node]="/export/$remote_user/CMSC723"
        if ! remote "$node" "mkdir -p '${REMOTE_DIRS[$node]}'"; then
            echo "FAILED: could not create ${REMOTE_DIRS[$node]} on $node (wrong password?)"; return 1
        fi
    fi
    local remote_dir="${REMOTE_DIRS[$node]}"
    echo "remote directory: $remote_dir"
    case "$mode" in
        sync|resync)
            if [ -z "${SERVERCMDS[$node]:-}" ]; then
                SERVERCMDS[$node]="$(remote "$node" 'command -v unison || { [ -x ~/.local/bin/unison ] && echo ~/.local/bin/unison; }' 2>/dev/null | tail -n1 || true)"
            fi
            if [ -z "${SERVERCMDS[$node]}" ]; then
                echo "FAILED: unison not found on $node."; echo "$UNISON_HELP"; return 1
            fi
            if [ "$DRY_RUN" = true ]; then echo "SKIPPED: unison has no dry run (use push/pull --dry-run to preview)"; return 0; fi
            opts=(-batch -auto -times -prefer newer -servercmd "${SERVERCMDS[$node]}" -sshargs "${SSH_OPTS[*]}" "${UNISON_IGNORES[@]}")
            [ "$mode" = resync ] && opts+=(-ignorearchives)
            run "$node" unison "$REPO_DIR" "ssh://$HPC_USER@$host/$remote_dir" "${opts[@]}" || return 1
            ;;
        push|pull)
            opts=(-a --delete -e "ssh ${SSH_OPTS[*]}" "${RSYNC_EXCLUDES[@]}")
            [ "$DRY_RUN" = true ] && opts+=(--dry-run --itemize-changes)
            if [ "$mode" = push ]; then src="$REPO_DIR/"; dst="$HPC_USER@$host:$remote_dir/"
            else src="$HPC_USER@$host:$remote_dir/"; dst="$REPO_DIR/"; fi
            run "$node" rsync "${opts[@]}" "$src" "$dst" || return 1
            ;;
    esac
    echo "SUCCESS: $node"
}

FAILED=() SYNCED=()
for node in "${NODES[@]}"; do
    if process_node "$node" "$MODE"; then SYNCED+=("$node"); else FAILED+=("$node"); fi
done

# Two-way sync goes through this machine as the hub: after one pass it holds every node's changes, but
# a node synced early in the pass has not seen the changes of the nodes after it. A second pass over
# those nodes fixes that (the last node already has everything).
if [[ "$MODE" == sync || "$MODE" == resync ]] && [ "$DRY_RUN" = false ] && [ "${#SYNCED[@]}" -gt 1 ]; then
    echo ""
    echo "--- second pass: pass on changes collected from later nodes ---"
    for node in "${SYNCED[@]:0:${#SYNCED[@]}-1}"; do
        process_node "$node" sync || FAILED+=("$node")
    done
fi

echo ""
if [ "${#FAILED[@]}" -gt 0 ]; then echo "Failed: ${FAILED[*]}"; exit 1; fi
echo "All targets completed: ${NODES[*]}"
