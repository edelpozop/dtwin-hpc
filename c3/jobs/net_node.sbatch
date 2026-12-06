#!/bin/bash
# =============================================================================
# net_node.sbatch – Phase 2b: sharing inside a node (NIC and memory)
# =============================================================================
# 2 exclusive nodes on the same leaf:
#   sbatch --nodelist=srv21,srv22 c3/jobs/net_node.sbatch
#   nic_k   : k ranks on node 0 send to k ranks on node 1 at the same time
#             (osu_mbw_mr, pairs i <-> i+k), k = 1 ... 128: how the NIC (bandwidth
#             and message rate) is shared by the processes of a node.
#   intra_k : k pairs inside node 0, k = 1 ... 64: memory-bandwidth contention.
#             Ranks bound to consecutive cores: for k <= 32 both ends of every pair
#             are on socket 0; for k = 64 rank i (socket 0) talks to i+64 (socket 1).
# Messages up to 1 MB (bandwidth regime already reached), 64 in flight per pair.
# Results in c3/results/net-node-<jobid>/.
# =============================================================================
#SBATCH --job-name=dtwin-net-node
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
OUT=c3/results/net-node-$SLURM_JOB_ID
mkdir -p "$OUT"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "${N[*]}" > "$OUT/nodes.txt"
MPIRUN="mpirun --bind-to core -x UCX_NET_DEVICES=mlx5_0:1"
OSU="$OSU_DIR/osu_mbw_mr -W 64 -m 1:1048576 -i 20 -x 5"

for k in 1 2 4 8 16 32 64 128; do
    echo "== nic_$k"
    $MPIRUN -np $((2 * k)) --host "${N[0]}:$k,${N[1]}:$k" --map-by core $OSU > "$OUT/nic_$k.txt" 2>&1 \
        || echo "   FALLO"
    tail -1 "$OUT/nic_$k.txt"
done
for k in 1 2 4 8 16 32 64; do
    echo "== intra_$k"
    $MPIRUN -np $((2 * k)) --host "${N[0]}:$((2 * k))" --map-by core $OSU > "$OUT/intra_$k.txt" 2>&1 \
        || echo "   FALLO"
    tail -1 "$OUT/intra_$k.txt"
done
echo "== end $(date)"
