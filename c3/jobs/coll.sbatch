#!/bin/bash
# =============================================================================
# coll.sbatch – Block 1: collective operations on the C3 (to calibrate the model)
# =============================================================================
# OSU collective benchmarks (osu_allreduce, osu_alltoall, osu_bcast, osu_allgather)
# for several (ranks, ranks per node) on consecutive nodes, r/2 ranks per socket:
#   (256,128) (256,32) (256,8) (1024,128) (1024,32)
# with the default collectives of HPC-X (UCC) and, for allreduce and alltoall, also
# Open MPI's "tuned" component (the algorithms SMPI mimics with coll-selector:ompi).
# Output: c3/results/coll-<jobid>/<coll>-<stack>-<np>-<rpn>.txt (osu -f format:
# size, avg, min, max latency in us, iterations).
#   sbatch --nodelist=srv[01-32] c3/jobs/coll.sbatch
# =============================================================================
#SBATCH --job-name=dtwin-coll
#SBATCH --partition=cpu
#SBATCH --nodes=32
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/coll-$SLURM_JOB_ID
mkdir -p "$OUT"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "${N[*]}" > "$OUT/nodes.txt"

hostlist() {   # hostlist <np> <ranks per node>
    local n=$(($1 / $2)) IFS=,
    local h=()
    for ((i = 0; i < n; i++)); do h+=("${N[$i]}:$2"); done
    echo "${h[*]}"
}
TUNED=(--mca coll_hcoll_enable 0 --mca coll_ucc_enable 0)
declare -A OPTS=([osu_allreduce]="-T mpi_float -m 4:4194304" [osu_bcast]="-m 4:4194304"
                 [osu_alltoall]="-m 4:65536" [osu_allgather]="-m 4:65536")

for cfg in "256 128" "256 32" "256 8" "1024 128" "1024 32"; do
    read -r np r <<< "$cfg"
    for b in osu_allreduce osu_alltoall osu_bcast osu_allgather; do
        stacks=(ucc)
        [[ $b == osu_allreduce || $b == osu_alltoall ]] && stacks+=(tuned)
        for st in "${stacks[@]}"; do
            extra=(); [ "$st" = tuned ] && extra=("${TUNED[@]}")
            f="$OUT/${b#osu_}-$st-$np-$r.txt"
            echo "== ${b#osu_} $st np=$np r=$r"
            timeout 300 mpirun -np "$np" --host "$(hostlist "$np" "$r")" --map-by "ppr:$((r / 2)):socket" \
                --bind-to core -x UCX_NET_DEVICES=mlx5_0:1 "${extra[@]}" \
                "$OSU_DIR/$b" -f -i 20 -x 3 ${OPTS[$b]} > "$f" 2>&1 || echo "   FALLO o tiempo agotado"
            tail -1 "$f"
        done
    done
done
echo "== end $(date)"
