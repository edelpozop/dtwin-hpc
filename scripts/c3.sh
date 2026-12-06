#!/usr/bin/env bash
# =============================================================================
# c3.sh – Run a command on the C3 front-end and keep a record of it
# =============================================================================
# Every call appends to $C3_LOG_DIR/<date>.log (default logs/c3): timestamp, the exact
# command, its output and its exit code. Nothing is run without being logged.
#
# Usage:
#   ./scripts/c3.sh '<command>'        run in ~/simgrid_smpi on the C3 (created if missing)
#   C3_DIR=~ ./scripts/c3.sh '<cmd>'   run in another remote directory
# Environment: C3_HOST (user@login-node, required), C3_LOG_DIR. Both can be set in
# .c3.env at the repository root (not versioned).
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f .c3.env ] && . ./.c3.env
: "${C3_HOST:?set C3_HOST=user@login-node (or put it in .c3.env)}"
C3_DIR=${C3_DIR:-'~/simgrid_smpi'}
LOGDIR=${C3_LOG_DIR:-logs/c3}
mkdir -p "$LOGDIR"
LOG="$LOGDIR/$(date +%F).log"

cmd="$1"
{
    echo "=============================================================================="
    echo "# $(date '+%F %T')  host=$C3_HOST  dir=$C3_DIR"
    echo "\$ $cmd"
    echo "------------------------------------------------------------------------------"
} >> "$LOG"

# BatchMode: never prompt for a password; ConnectTimeout: fail fast if unreachable
ssh -o BatchMode=yes -o ConnectTimeout=20 "$C3_HOST" \
    "mkdir -p $C3_DIR && cd $C3_DIR && bash -lc $(printf '%q' "$cmd")" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "# exit code: $rc" >> "$LOG"
exit "$rc"
