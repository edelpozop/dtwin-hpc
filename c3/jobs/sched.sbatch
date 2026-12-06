#!/bin/bash
# =============================================================================
# sched.sbatch – Time each rank loses waiting for its core, per app and occupancy
# =============================================================================
# The five apps (512 ranks, RPN per node, as phase 5) under c3/bench/sched_wrap.sh:
# every node samples /proc/<pid>/schedstat of its ranks each second (schedmon.sh).
# run_delay = time a rank was runnable but not running (preempted): on a full node,
# kernel work (network interrupts, softirq, kworkers) has no idle core to go to.
# Feeds the noise model of the twin (DTWIN_NOISE).
#   sbatch --nodes=4  --export=ALL,RPN=128 c3/jobs/sched.sbatch
#   sbatch --nodes=8  --export=ALL,RPN=64  c3/jobs/sched.sbatch
#   sbatch --nodes=16 --export=ALL,RPN=32  c3/jobs/sched.sbatch
# Results in c3/results/sched-r<RPN>-<jobid>/<app>/<node>.txt (+ .stat0/.stat1).
# =============================================================================
#SBATCH --job-name=dtwin-sched
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=c3/logs/%x-%j.out

set -uo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
source c3/apps.sh
: "${RPN:?}"
APPS=${APPS:-"qe amg pennant quicksilver gromacs"}
OUT=$PWD/c3/results/sched-r$RPN-$SLURM_JOB_ID
RUN=$DTWIN_DATA/sched-r$RPN-$SLURM_JOB_ID
mkdir -p "$OUT" "$RUN"
H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed "s/\$/:$RPN/" | paste -sd,)
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$OUT/nodes.txt"
echo "app,procesos_por_nodo,tiempo_s" > "$OUT/tiempos.csv"
for app in $APPS; do
    d=$RUN/$app
    app_setup "$app" 512 "$d" || continue
    mkdir -p "$OUT/$app"
    t0=$(date +%s.%N)
    ( cd "$d" && timeout 900 mpirun -np 512 --host "$H" --map-by "ppr:$((RPN / 2)):socket" --bind-to core \
        -x UCX_NET_DEVICES=mlx5_0:1 -x OMP_NUM_THREADS=1 -x SCHED_OUT="$OUT/$app" \
        "${DTWIN_ROOT:-$HOME/simgrid_smpi}/c3/bench/sched_wrap.sh" "${CMD[@]}" ) > "$OUT/$app/app.out" 2>&1 || echo "FAILED $app"
    t=$(echo "$(date +%s.%N) - $t0" | bc)
    sleep 2   # let the monitors write their last sample and exit
    echo "$app,$RPN,$t" >> "$OUT/tiempos.csv"
    echo "$app r$RPN: $t s"
done
echo "== end $(date)"
