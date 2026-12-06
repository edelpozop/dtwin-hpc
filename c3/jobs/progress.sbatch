#!/bin/bash
# =============================================================================
# progress.sbatch – QE-like barriers/allreduces on a full vs a partly used node
# =============================================================================
# c3/bench/progress.c with 512 ranks, RPN per node (RPN/2 per socket, bound to cores,
# as the phase 5 runs): group = ranks multiple of 4 in two communicators of 64 ranks
# (QE's diagonalisation group). The other ranks poll in MPI, compute or sleep.
# Then "overlap": 2 ranks on 2 nodes, does Open MPI move data while not in MPI?
#   sbatch --nodes=4  --export=ALL,RPN=128 c3/jobs/progress.sbatch
#   sbatch --nodes=16 --export=ALL,RPN=32  c3/jobs/progress.sbatch
# MODE=loop runs only the QE-like loop (compute ~2.7 ms + barrier + allreduce 16 KB,
# 10000 times; cpu- or memory-bound compute; the others poll in MPI or compute):
#   sbatch --nodes=4 --export=ALL,RPN=128,MODE=loop c3/jobs/progress.sbatch
# MODE=halo: AMG-like halo exchange with 6 neighbours (40 B and 2 KB), CPU time per
# MPI_Isend/MPI_Irecv call by occupancy (DTWIN_CALL_COST without the application).
# Results in c3/results/progress-r<RPN>-<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-progress
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
RPN=${RPN:-128}
OUT=c3/results/progress-r$RPN-$SLURM_JOB_ID
mkdir -p "$OUT"
H=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed "s/\$/:$RPN/" | paste -sd,)
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$OUT/nodes.txt"
mpicc -O2 -o "$OUT/progress" c3/bench/progress.c
if [ "${MODE:-}" = halo ]; then
    for b in 40 2048; do
        timeout 300 mpirun -np 512 --host "$H" --map-by "ppr:$((RPN / 2)):socket" --bind-to core \
            "$OUT/progress" halo -n 20000 -b $b -s 200 2>&1 | tee -a "$OUT/halo.txt" || echo "FALLO halo $b"
    done
    echo "== end $(date)"
    exit 0
fi
if [ "${MODE:-}" = loop ]; then
    for k in cpu mem; do
        for o in poll compute; do
            timeout 300 mpirun -np 512 --host "$H" --map-by "ppr:$((RPN / 2)):socket" --bind-to core \
                "$OUT/progress" loop -o $o -k $k -n 10000 -s 2700 2>&1 | tee -a "$OUT/loop.txt" || echo "FALLO $o $k"
        done
    done
    echo "== end $(date)"
    exit 0
fi
for o in poll compute sleep poll; do
    timeout 300 mpirun -np 512 --host "$H" --map-by "ppr:$((RPN / 2)):socket" --bind-to core \
        "$OUT/progress" coll -o $o -n 2000 -d 25 2>&1 | tee -a "$OUT/coll.txt" || echo "FALLO $o"
done
H2=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -2 | sed 's/$/:1/' | paste -sd,)
timeout 120 mpirun -np 2 --host "$H2" --map-by node "$OUT/progress" overlap 2>&1 | tee "$OUT/overlap.txt" \
    || echo "FALLO overlap"
echo "== end $(date)"
