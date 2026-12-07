#!/bin/bash
# =============================================================================
# synthetic_ppn.sbatch – Phase 4: real runs with different processes per node
# =============================================================================
# 256 ranks of three synthetic apps (stencil2d: neighbours, fft_transpose: alltoall,
# allreduce_train: collective) with r = 128, 64, 32, 16, 8 ranks per node, i.e. on the
# first 2, 4, 8, 16, 32 nodes of the allocation (consecutive, like Slurm's linear
# placement). Ranks are bound to cores, r/2 on each socket (Slurm's default cyclic
# distribution over sockets). Two repetitions per configuration.
# Then the traced binaries (PMPI tracer) at r = 128 and r = 8, to replay them in the
# calibrated model and compare the predicted speed-ups with the measured ones.
#   sbatch --nodelist=srv[01-32] c3/jobs/synthetic_ppn.sbatch
# Results in c3/results/fase4-<jobid>/ (tiempos.csv + traces).
# =============================================================================
#SBATCH --job-name=dtwin-synth
#SBATCH --partition=cpu
#SBATCH --nodes=32
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/fase4-$SLURM_JOB_ID
mkdir -p "$OUT"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "${N[*]}" > "$OUT/nodes.txt"
NP=256
declare -A ARGS=([stencil2d]="1024 50" [fft_transpose]="4096 20" [allreduce_train]="1048576 20")

hostlist() {   # hostlist <ranks per node>: first NP/r nodes with r slots each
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

echo "app,procesos_por_nodo,nodos,repeticion,tiempo_s" > "$OUT/tiempos.csv"
for app in stencil2d fft_transpose allreduce_train; do
    for r in 128 64 32 16 8; do
        for rep in 1 2; do
            t=$(run "$app" "$r" 2>&1 | grep -o "time=[0-9.]*" | cut -d= -f2)
            echo "$app,$r,$((NP / r)),$rep,${t:-NA}" | tee -a "$OUT/tiempos.csv"
        done
    done
done

# traces (PMPI tracer, compute time -> flops with the SMPI speed of a C3 core)
for app in stencil2d fft_transpose allreduce_train; do
    for r in 128 8; do
        d=$OUT/trace-$app-$r
        run "${app}_traced" "$r" -x DTWIN_TRACE_DIR="$PWD/$d" -x DTWIN_HOST_SPEED=12.909e9 2>&1 | tail -1
        echo "trace $app r=$r: $(ls "$d" | wc -l) files, $(du -sh "$d" | cut -f1)"
    done
done
echo "== end $(date)"
