#!/bin/bash
# =============================================================================
# noise.sbatch – CPU time stolen from the ranks by node occupancy (FWQ benchmark)
# =============================================================================
# One exclusive node. c3/bench/fwq.c with P = 128, 127, 120, 96, 64, 32 ranks (P/2
# per socket, bound to cores, as the phase 5 runs), 100 us quanta:
#   fwq_P      : 50000 quanta, no synchronisation (detours of every rank)
#   fwq_P_b10  : the same with MPI_Barrier every 10 quanta (~1 ms), as an application
#                that synchronises often: total time vs ideal time
# Question: is a full node (no idle core) much noisier than a partly used one?
#   sbatch c3/jobs/noise.sbatch
# Results in c3/results/noise-<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-noise
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/noise-$SLURM_JOB_ID
mkdir -p "$OUT"
hostname > "$OUT/nodes.txt"
mpicc -O2 -o "$OUT/fwq" c3/bench/fwq.c
for p in 128 127 120 96 64 32; do
    ppr=$(((p + 1) / 2))
    for b in 0 10; do
        f=$OUT/fwq_$p.txt
        [ "$b" -gt 0 ] && f=$OUT/fwq_${p}_b$b.txt
        mpirun -np "$p" --map-by "ppr:$ppr:socket" --bind-to core "$OUT/fwq" -q 100 -n 50000 -b "$b" > "$f" 2>&1 \
            || echo "FALLO $f"
        echo "P=$p b=$b: $(grep '^# total' "$f")"
    done
done
echo "== end $(date)"
