#!/bin/bash
# =============================================================================
# schedmon.sh – Per-rank scheduler statistics of an MPI application on one node
# =============================================================================
# Started by sched_wrap.sh on the first rank of each node. Every second, for every
# process named <name> on the node, appends
#   <t_s> <pid> <cpu_ns> <run_delay_ns> <timeslices> <vol_ctx> <nonvol_ctx>
# from /proc/<pid>/schedstat and /proc/<pid>/status (main thread). run_delay is the
# time the rank was ready to run but waiting for its core (preempted). Also saves
# /proc/stat (irq/softirq time per core) at start and end. Stops when no <name> is left.
#   schedmon.sh <name> <out_prefix>
# =============================================================================
name=$1; out=$2
cat /proc/stat > "$out.stat0"
sleep 1
while pids=$(pgrep -x "$name"); do
    t=$(date +%s.%N)
    for p in $pids; do
        s=$(cat /proc/$p/schedstat 2>/dev/null) || continue
        c=$(awk '/^voluntary_ctxt/{v=$2} /^nonvoluntary_ctxt/{n=$2} END{print v, n}' /proc/$p/status 2>/dev/null)
        echo "$t $p $s $c"
    done >> "$out.txt"
    cat /proc/stat > "$out.stat1"
    sleep 1
done
