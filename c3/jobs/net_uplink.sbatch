#!/bin/bash
# =============================================================================
# net_uplink.sbatch – Phase 2b: saturate the uplinks between two leaf switches
# =============================================================================
# 2K exclusive nodes: K on leaf A followed by K on leaf B, e.g. K = 20, s0 -> s4:
#   sbatch --nodelist=srv[01-20],srv[123-142] c3/jobs/net_uplink.sbatch
# ibnetdiscover: each leaf goes up with 7 x 200 Gb/s (175 GB/s); s4 has one cable
# at 100 Gb/s (162.5 GB/s). The model (c3-uc3m) predicts saturation from ~13-14
# pairs. Only 4 MB messages (bandwidth regime) to keep the job short.
#   cross_k     : k pairs A -> B at the same time (osu_mbw_mr, 1 rank per node)
#   bidir_K     : K pairs exchanging in both directions (concurrent osu_bibw)
# Results in c3/results/net-uplink-<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-net-uplink
#SBATCH --partition=cpu
#SBATCH --nodes=40
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/net-uplink-$SLURM_JOB_ID
mkdir -p "$OUT"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
K=$(( ${#N[@]} / 2 ))
A=("${N[@]:0:K}"); B=("${N[@]:K:K}")
echo "leaf A: ${A[*]}"; echo "leaf B: ${B[*]}"
printf "A %s\nB %s\n" "${A[*]}" "${B[*]}" > "$OUT/nodes.txt"

MPIRUN="mpirun --bind-to core -x UCX_NET_DEVICES=mlx5_0:1"
hosts() { local IFS=,; echo "$*" | sed 's/\([^,]*\)/\1:1/g'; }

for k in 1 4 8 10 12 14 16 18 $K; do
    [ "$k" -gt "$K" ] && continue
    H=$(hosts "${A[@]:0:k}" "${B[@]:0:k}")
    echo "== cross_$k"
    $MPIRUN -np $((2 * k)) --host "$H" --map-by node "$OSU_DIR/osu_mbw_mr" -W 64 -m 4194304:4194304 \
        > "$OUT/cross_$k.txt" 2>&1 || echo "   FALLO"
    tail -1 "$OUT/cross_$k.txt"
done

echo "== bidir_$K"
for i in $(seq 0 $((K - 1))); do
    $MPIRUN -np 2 --host "${A[$i]}:1,${B[$i]}:1" --map-by node "$OSU_DIR/osu_bibw" -m 4194304:4194304 \
        > "$OUT/bidir_pair$i.txt" 2>&1 &
done
wait
grep -h "^4194304" "$OUT"/bidir_pair*.txt | awk '{s+=$2; n++} END {printf "pares=%d  bibw total=%.0f MB/s\n", n, s}' \
    | tee "$OUT/bidir_total.txt"
echo "== end $(date)"
