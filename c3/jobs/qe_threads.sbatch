#!/bin/bash
# =============================================================================
# qe_threads.sbatch – Are there extra threads competing with QE ranks on a full node?
# =============================================================================
# QE (AUSURF112, 512 ranks, 128 per node) twice: bound to cores (as phase 5) and with
# --bind-to none. During each run, after 40 s, a snapshot of every thread on the first
# node (ps: thread, core, %CPU, state, name) shows if anything else needs CPU.
# Why: on a full node QE's barriers wait ~4 ms each, the Linux scheduler tick.
# With RPN set (128 or 32) only the bound run, and snapshots at 30 s and 60 s of the
# voluntary/involuntary context switches of every rank on the first node (ctx-*.txt):
# involuntary switches = the rank was preempted by another thread.
#   sbatch c3/jobs/qe_threads.sbatch                                     (--bind-to none crashes: bus error)
#   sbatch --nodes=4  --export=ALL,RPN=128 c3/jobs/qe_threads.sbatch
#   sbatch --nodes=16 --export=ALL,RPN=32  c3/jobs/qe_threads.sbatch
# Results in c3/results/qe-threads-<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-qethr
#SBATCH --partition=cpu
#SBATCH --nodes=4
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --output=c3/logs/%x-%j.out

set -uo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
source c3/apps.sh
OUT=$PWD/c3/results/qe-threads-$SLURM_JOB_ID
RUN=$DTWIN_DATA/qe-threads-$SLURM_JOB_ID
mkdir -p "$OUT" "$RUN"
RPN=${RPN:-}
H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed "s/\$/:${RPN:-128}/" | paste -sd,)
ctx() {   # ctx <file>: pid, voluntary and involuntary context switches of the local ranks
    for p in $(pgrep -x pw.x); do
        echo "$p $(awk '/^voluntary_ctxt/{v=$2} /^nonvoluntary_ctxt/{n=$2} END{print v, n}' /proc/$p/status)"
    done > "$1"
}
if [ -n "$RPN" ]; then
    d=$RUN/qe-r$RPN
    app_setup qe 512 "$d" || exit 1
    ( cd "$d" && timeout 600 mpirun -np 512 --host "$H" --map-by ppr:$((RPN / 2)):socket --bind-to core \
        -x UCX_NET_DEVICES=mlx5_0:1 -x OMP_NUM_THREADS=1 "${CMD[@]}" ) > "$OUT/qe-r$RPN.out" 2>&1 &
    pid=$!
    sleep 30; ctx "$OUT/ctx-30.txt"
    sleep 30; ctx "$OUT/ctx-60.txt"
    wait $pid
    echo "RPN=$RPN: $(grep 'PWSCF.*WALL' "$OUT/qe-r$RPN.out" | tail -1)"
    join <(sort "$OUT/ctx-30.txt") <(sort "$OUT/ctx-60.txt") \
        | awk '{v+=$4-$2; n+=$5-$3; k++} END{printf "  per rank between 30 and 60 s: %.0f voluntary, %.0f involuntary switches (%d ranks)\n", v/k, n/k, k}'
    echo "== end $(date)"
    exit 0
fi
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$OUT/nodes.txt"
for bind in core none; do
    d=$RUN/qe-$bind
    app_setup qe 512 "$d" || exit 1
    ( cd "$d" && timeout 600 mpirun -np 512 --host "$H" --map-by ppr:64:socket --bind-to $bind \
        -x UCX_NET_DEVICES=mlx5_0:1 -x OMP_NUM_THREADS=1 "${CMD[@]}" ) > "$OUT/qe-$bind.out" 2>&1 &
    pid=$!
    sleep 40
    ps -eLo pid,tid,psr,pcpu,stat,comm --sort=-pcpu > "$OUT/ps-$bind.txt"
    wait $pid
    echo "bind=$bind: $(grep 'PWSCF.*WALL' "$OUT/qe-$bind.out" | tail -1)"
    echo "  threads with >1% CPU: $(awk 'NR>1 && $4>1' "$OUT/ps-$bind.txt" | wc -l); not pw.x: $(awk 'NR>1 && $4>1 && $6!="pw.x"' "$OUT/ps-$bind.txt" | head -8 | awk '{printf "%s(%s%%,cpu%s) ", $6,$4,$3}')"
    echo "  pw.x threads: $(awk '$6=="pw.x"' "$OUT/ps-$bind.txt" | wc -l), pw.x processes: $(awk '$6=="pw.x"{print $1}' "$OUT/ps-$bind.txt" | sort -u | wc -l)"
done
echo "== end $(date)"
