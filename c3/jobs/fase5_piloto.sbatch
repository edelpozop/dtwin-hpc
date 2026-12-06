#!/bin/bash
# =============================================================================
# fase5_piloto.sbatch – Phase 5 pilot: size the real applications (512 ranks)
# =============================================================================
# Every app of c3/apps.sh with 512 ranks at 128 (4 nodes) and 32 (16 nodes) ranks per
# node, consecutive nodes, r/2 per socket, timed with libmpi_timer (MPI_Init ->
# MPI_Finalize). Used to choose the sizes of phase 5 (runs of 30-90 s).
#   sbatch --nodelist=<16 nodes> c3/jobs/fase5_piloto.sbatch
# Output: c3/results/fase5-piloto-<jobid>/tiempos.csv and <app>-<r>.out
# =============================================================================
#SBATCH --job-name=dtwin-f5-piloto
#SBATCH --partition=cpu
#SBATCH --nodes=16
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=c3/logs/%x-%j.out

set -uo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
source c3/apps.sh
OUT=$PWD/c3/results/fase5-piloto-$SLURM_JOB_ID
RUN=$DTWIN_DATA/fase5-piloto-$SLURM_JOB_ID
mkdir -p "$OUT" "$RUN"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "${N[*]}" > "$OUT/nodes.txt"
NP=512
hostlist() { local r=$1 n=$((NP / $1)) IFS=,; local h=(); for ((i = 0; i < n; i++)); do h+=("${N[$i]}:$r"); done; echo "${h[*]}"; }

echo "app,procesos,procesos_por_nodo,nodos,tiempo_s" > "$OUT/tiempos.csv"
for app in pennant amg quicksilver gromacs qe; do
    for r in 128 32; do
        d=$RUN/$app-$r
        app_setup "$app" "$NP" "$d" || continue
        echo "== $app r=$r: ${CMD[*]}"
        ( cd "$d" && timeout 900 mpirun -np $NP --host "$(hostlist $r)" --map-by "ppr:$((r / 2)):socket" \
            --bind-to core -x UCX_NET_DEVICES=mlx5_0:1 -x OMP_NUM_THREADS=1 \
            -x LD_PRELOAD="${DTWIN_ROOT:-$HOME/simgrid_smpi}/build-native/libmpi_timer.so" "${CMD[@]}" ) \
            > "$OUT/$app-$r.out" 2>&1
        t=$(grep -o "init->finalize = [0-9.]*" "$OUT/$app-$r.out" | awk '{print $3}')
        echo "$app,$NP,$r,$((NP / r)),${t:-NA}" | tee -a "$OUT/tiempos.csv"
        [ -z "$t" ] && tail -5 "$OUT/$app-$r.out"
    done
done
echo "== end $(date)"
