#!/bin/bash
# =============================================================================
# synthetic_ppn_b.sbatch – Phase 4b: separate compute and collective effects
# =============================================================================
# Same apps and placement as synthetic_ppn.sbatch (256 ranks, r ranks per node on the
# first 256/r nodes, r/2 per socket):
#   1. traces (PMPI tracer) at r = 64, 32, 16 (r = 128 and 8 were captured in phase 4):
#      replaying each r with its own trace isolates the network/collective model
#      from the compute slowdown, and gives the compute profile vs node occupancy;
#   2. fft_transpose and allreduce_train with HPC-X hierarchical collectives disabled
#      (HCOLL and UCC), i.e. Open MPI's "tuned" component, the one SMPI mimics with
#      smpi/coll-selector:ompi. Two repetitions per configuration.
#   sbatch --nodelist=srv[01-32] c3/jobs/synthetic_ppn_b.sbatch
# Results in c3/results/fase4b-<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-synth-b
#SBATCH --partition=cpu
#SBATCH --nodes=32
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/fase4b-$SLURM_JOB_ID
mkdir -p "$OUT"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "${N[*]}" > "$OUT/nodes.txt"
NP=256
declare -A ARGS=([stencil2d]="1024 50" [fft_transpose]="4096 20" [allreduce_train]="1048576 20")

hostlist() {
    local r=$1 n=$((NP / $1)) IFS=,
    local h=()
    for ((i = 0; i < n; i++)); do h+=("${N[$i]}:$r"); done
    echo "${h[*]}"
}
run() {   # run <binary> <r> [extra mpirun options]
    local bin=$1 r=$2; shift 2
    mpirun -np $NP --host "$(hostlist "$r")" --map-by "ppr:$((r / 2)):socket" --bind-to core \
        -x UCX_NET_DEVICES=mlx5_0:1 "$@" "build-native/$bin" ${ARGS[${bin%_traced}]}
}

for app in stencil2d fft_transpose allreduce_train; do
    for r in 64 32 16; do
        d=$OUT/trace-$app-$r
        run "${app}_traced" "$r" -x DTWIN_TRACE_DIR="$PWD/$d" -x DTWIN_HOST_SPEED=12.909e9 2>&1 | tail -1
    done
done

TUNED=(--mca coll_hcoll_enable 0 --mca coll_ucc_enable 0)
echo "app,procesos_por_nodo,nodos,repeticion,tiempo_s" > "$OUT/tiempos_tuned.csv"
for app in fft_transpose allreduce_train; do
    for r in 128 64 32 16 8; do
        for rep in 1 2; do
            t=$(run "$app" "$r" "${TUNED[@]}" 2>&1 | grep -o "time=[0-9.]*" | cut -d= -f2)
            echo "$app,$r,$((NP / r)),$rep,${t:-NA}" | tee -a "$OUT/tiempos_tuned.csv"
        done
    done
done
# which collective components were used (one short run with verbose selection)
run allreduce_train 128 "${TUNED[@]}" --mca coll_base_verbose 10 2>&1 | grep -iE "coll.*(select|priority)" | sort -u | head -20 \
    > "$OUT/coll_tuned.txt" || true
run allreduce_train 128 --mca coll_base_verbose 10 2>&1 | grep -iE "coll.*(select|priority)" | sort -u | head -20 \
    > "$OUT/coll_default.txt" || true
echo "== end $(date)"
