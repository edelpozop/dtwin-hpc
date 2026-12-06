#!/bin/bash
# =============================================================================
# net_pairs.sbatch – Phase 2a: point-to-point latency/bandwidth by position
# =============================================================================
# Needs 4 exclusive nodes, in this order (see `scontrol show topology`):
#   N0, N1 : same leaf switch (e.g. s0)
#   N2     : another leaf under the same group (e.g. s1)
#   N3     : a leaf of the other group (e.g. s3)
#   sbatch --nodelist=srv01,srv02,srv23,srv102 c3/jobs/net_pairs.sbatch
# Measures with the OSU Micro-Benchmarks of HPC-X (osu_latency, osu_bw, osu_bibw):
#   intra-node (same socket, different sockets), N0-N1, N0-N2, N0-N3
# and records the node configuration (CPU, frequency, SMT, NUMA) and the SMPI
# benchmark of one core (smpi/host-speed:auto). Results in c3/results/<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-net-pairs
#SBATCH --partition=cpu
#SBATCH --nodes=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/net-pairs-$SLURM_JOB_ID
mkdir -p "$OUT"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
# keep the order requested in --nodelist if given (Slurm sorts the list)
echo "nodes (Slurm order): ${N[*]}"
echo "${N[*]}" > "$OUT/nodes.txt"
scontrol show topology "${N[@]}" > "$OUT/topology.txt" 2>&1 || true

# --- node configuration ----------------------------------------------------------
srun -N1 -n1 -w "${N[0]}" bash -c 'lscpu; echo; numactl -H 2>/dev/null | head -5;
    echo; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null;
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null;
    cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null; ibstat | grep -E "Rate|State"' \
    > "$OUT/node_config.txt" 2>&1 || true

OSU=$OSU_DIR
MPIRUN="mpirun --bind-to core -x UCX_NET_DEVICES=mlx5_0:1"
run() {   # run <name> <mpirun options...> <osu binary> [args]
    local name=$1; shift
    echo "== $name: $*"
    $MPIRUN "$@" > "$OUT/$name.txt" 2>&1 || echo "   FALLO (ver $OUT/$name.txt)"
    tail -3 "$OUT/$name.txt"
}

for t in osu_latency osu_bw osu_bibw; do
    # intra-node: two cores of the same socket, and one core on each socket
    run "intra_samesocket_$t" -np 2 --host "${N[0]}:2" --map-by core "$OSU/$t"
    run "intra_crosssocket_$t" -np 2 --host "${N[0]}:2" --map-by socket "$OSU/$t"
    # inter-node by position
    run "samesw_$t"    -np 2 --host "${N[0]}:1,${N[1]}:1" --map-by node "$OSU/$t"
    run "group_$t"     -np 2 --host "${N[0]}:1,${N[2]}:1" --map-by node "$OSU/$t"
    run "crossgrp_$t"  -np 2 --host "${N[0]}:1,${N[3]}:1" --map-by node "$OSU/$t"
done

# --- SMPI benchmark of one core (host speed used to turn CPU time into flops) ------
echo "== smpi host-speed:auto"
T=$(mktemp -d)
for i in 0 1; do echo host$i; done > "$T/hf"
smpicc -O2 apps/subcomm_test.c -o "$T/sub"
( cd "$T" && smpirun -np 2 -platform "${DTWIN_ROOT:-$HOME/simgrid_smpi}/c3/bench/smpi_speed_platform.xml" -hostfile hf \
    --cfg=smpi/host-speed:auto ./sub 2 1024 1 2>&1 | grep -iE "calibration|host-speed" ) \
    | tee "$OUT/smpi_host_speed.txt"
rm -rf "$T"
echo "== end $(date)"
