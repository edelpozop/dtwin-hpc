#!/usr/bin/env bash
# =============================================================================
# c3_sync.sh – Copy the project (code only) to ~/$C3_REMOTE_DIR on the cluster
# =============================================================================
# Excludes binaries, local installs, traces, models and the report's heavy files:
# everything is rebuilt/regenerated on the C3. Logged in $C3_LOG_DIR (default logs/c3).
#   ./scripts/c3_sync.sh            project code
#   ./scripts/c3_sync.sh simgrid    also SimGrid 4.1 sources (once)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .c3.env ] && . ./.c3.env
: "${C3_HOST:?set C3_HOST=user@login-node (or put it in .c3.env)}"
R=${C3_REMOTE_DIR:-simgrid_smpi}   # directory under the remote home
LOG=${C3_LOG_DIR:-logs/c3}/$(date +%F).log
mkdir -p "$(dirname "$LOG")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"

run() {
    { echo "=============================================================================="
      echo "# $(date '+%F %T')  (local) $*"
      echo "------------------------------------------------------------------------------"; } >> "$LOG"
    "$@" 2>&1 | { grep -v "post-quantum\|store now\|pq.html" || true; } | tee -a "$LOG"
    echo "# exit code: ${PIPESTATUS[0]}" >> "$LOG"
}

run rsync -az --update --stats -e "$SSH" \
    --exclude='/build/' --exclude='/build-*/' --exclude='/third_party/' --exclude='/.venv/' \
    --exclude='/traces/' --exclude='/models/' --exclude='*.egg-info/' --exclude='__pycache__/' \
    --exclude='/platforms/*.npz' --exclude='/historial/' --exclude='/measurements' \
    --exclude='/logs/' --exclude='/results/' --exclude='/.c3.env' --exclude='/.git/' \
    ./ "$C3_HOST:$R/"

if [ "${1:-}" = simgrid ]; then
    run $SSH "$C3_HOST" "mkdir -p $R/third_party/src $R/c3/logs"
    run rsync -az --stats -e "$SSH" --exclude='/build/' --exclude='/.git/' \
        "${SIMGRID_SRC:-third_party/src/simgrid-4.1}/" "$C3_HOST:$R/third_party/src/simgrid-4.1/"
fi
