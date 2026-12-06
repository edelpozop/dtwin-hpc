#!/bin/bash
#SBATCH --job-name=dtwin-subcomm
#SBATCH --partition=batch
#SBATCH --exclusive
#SBATCH --output=c3/logs/%x-%j.out
# =============================================================================
# subcomm.sbatch – Small collectives on sub-communicators of 64 ranks with the
# production stack (HPC-X: UCC > HCOLL > tuned) and with each component disabled
# =============================================================================
# Groups of G=64 ranks taken every STRIDE ranks (QE: STRIDE=4) with RPN ranks per node.
# Output: c3/results/subcomm-<job>.csv
#   sbatch --nodes=8 --export=ALL,RPN=32,STRIDE=4 c3/jobs/subcomm.sbatch
# =============================================================================
set -uo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
: "${RPN:?}"
NP=$((SLURM_NNODES * RPN)); G=${G:-64}; ITERS=${ITERS:-2000}; STRIDE=${STRIDE:-1}
mkdir -p build-native
mpicc -O2 -o build-native/subcomm_bench tools/subcomm_bench.c || exit 1
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
H=$(IFS=,; h=(); for n in "${N[@]}"; do h+=("$n:$RPN"); done; echo "${h[*]}")
OUT=c3/results/subcomm-$SLURM_JOB_ID.csv
echo "stack,op,size_bytes,group,stride,us" > "$OUT"
for stack in default no-ucc tuned; do
    case $stack in
        default) mca=() ;;
        no-ucc)  mca=(--mca coll_ucc_enable 0) ;;
        tuned)   mca=(--mca coll_ucc_enable 0 --mca coll_hcoll_enable 0) ;;
    esac
    mpirun -np "$NP" --host "$H" --map-by "ppr:$((RPN / 2)):socket" --bind-to core \
        -x UCX_NET_DEVICES=mlx5_0:1 "${mca[@]}" --mca coll_base_verbose 0 \
        build-native/subcomm_bench "$G" "$ITERS" "$STRIDE" | sed "s/^/$stack,/" >> "$OUT"
done
cat "$OUT"
