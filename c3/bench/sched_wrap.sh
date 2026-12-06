#!/bin/bash
# sched_wrap.sh <app> [args]: run the MPI rank; local rank 0 also starts schedmon.sh
# (unbound, so it does not sit on its rank's core). SCHED_OUT = output directory.
if [ "${OMPI_COMM_WORLD_LOCAL_RANK:-0}" = 0 ]; then
    taskset -c 0-$(($(nproc --all) - 1)) bash "$(dirname "$0")/schedmon.sh" "$(basename "$1")" \
        "$SCHED_OUT/$(hostname -s)" </dev/null >/dev/null 2>&1 &
fi
exec "$@"
