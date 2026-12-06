#!/bin/bash
# =============================================================================
# net_congestion.sbatch – Phase 2b: do the links between leaf switches congest?
# =============================================================================
# Needs 2K exclusive nodes: K on leaf A followed by K on leaf B, e.g. K = 8:
#   sbatch --nodelist=srv[03-10],srv[103-110] c3/jobs/net_congestion.sbatch
# osu_mbw_mr pairs rank i with rank i + n/2. With one rank per node and the host
# list ordered A1..AK,B1..BK, every pair crosses from leaf A to leaf B.
#   cross_k : k pairs A->B at the same time, k = 1, 2, 4, 8 (aggregate bandwidth)
#   intra_k : k/2 pairs inside leaf A + k/2 inside leaf B (reference without uplinks)
#   cross_bidir : k pairs exchanging in both directions (osu_bibw-like load on uplinks)
# If the aggregate bandwidth grows linearly with k, the uplinks are not a
# bottleneck at that load. Results in c3/results/<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-net-cong
#SBATCH --partition=cpu
#SBATCH --nodes=16
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/net-congestion-$SLURM_JOB_ID
mkdir -p "$OUT"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
K=$(( ${#N[@]} / 2 ))
A=("${N[@]:0:K}"); B=("${N[@]:K:K}")
echo "leaf A: ${A[*]}"; echo "leaf B: ${B[*]}"
printf "A %s\nB %s\n" "${A[*]}" "${B[*]}" > "$OUT/nodes.txt"
scontrol show topology "${N[@]}" > "$OUT/topology.txt" 2>&1 || true

MPIRUN="mpirun --bind-to core -x UCX_NET_DEVICES=mlx5_0:1"
hosts() { local IFS=,; echo "$*" | sed 's/\([^,]*\)/\1:1/g'; }

for k in 1 2 4 $K; do
    [ "$k" -gt "$K" ] && continue
    H=$(hosts "${A[@]:0:k}" "${B[@]:0:k}")
    echo "== cross_$k ($H)"
    $MPIRUN -np $((2 * k)) --host "$H" --map-by node "$OSU_DIR/osu_mbw_mr" -W 64 \
        > "$OUT/cross_$k.txt" 2>&1 || echo "   FALLO"
    tail -2 "$OUT/cross_$k.txt"
    if [ "$k" -ge 2 ]; then
        h=$((k / 2))
        # pairs inside each leaf: A1..Ah with A(h+1)..Ak, same for B (no uplink crossed)
        H=$(hosts "${A[@]:0:h}" "${B[@]:0:h}" "${A[@]:h:h}" "${B[@]:h:h}")
        echo "== intra_$k ($H)"
        $MPIRUN -np $((2 * k)) --host "$H" --map-by node "$OSU_DIR/osu_mbw_mr" -W 64 \
            > "$OUT/intra_$k.txt" 2>&1 || echo "   FALLO"
        tail -2 "$OUT/intra_$k.txt"
    fi
done

# both directions at once on the uplinks: K pairs, each doing osu_bibw concurrently
echo "== cross_bidir_$K"
for i in $(seq 0 $((K - 1))); do
    $MPIRUN -np 2 --host "${A[$i]}:1,${B[$i]}:1" --map-by node "$OSU_DIR/osu_bibw" -m 4194304:4194304 \
        > "$OUT/cross_bidir_pair$i.txt" 2>&1 &
done
wait
grep -h "^4194304" "$OUT"/cross_bidir_pair*.txt | awk '{s+=$2; n++} END {printf "pares=%d  bibw total=%.0f MB/s\n", n, s}' \
    | tee "$OUT/cross_bidir_total.txt"
echo "== end $(date)"
