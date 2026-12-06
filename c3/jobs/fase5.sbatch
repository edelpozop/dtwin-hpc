#!/bin/bash
# =============================================================================
# fase5.sbatch – Phase 5: real applications at scale, one placement per job
# =============================================================================
# Runs every app of c3/apps.sh with NP ranks and RPN ranks per node on the allocated
# nodes, in the order given by --nodelist (ranks 0..RPN-1 on the first node, ...),
# RPN/2 per socket, REPS repetitions timed with libmpi_timer (MPI_Init ->
# MPI_Finalize); if TRACE=1, one more run of each app under the PMPI tracer
# (DTWIN_HOST_SPEED = 12.909 Gf, SMPI speed of a C3 core).
# Variables (sbatch --export=ALL,...): NP (512), RPN (required), LABEL (required),
#   REPS (2), TRACE (0), APPS ("gromacs qe amg quicksilver pennant"),
#   TRACE_APPS (apps to trace, default APPS), COMPACT (1: DTWIN_COMPACT=1, one line per
#   collective on a sub-communicator; 0: expanded as before), POLL (drop: default, keep:
#   record the time after a failed MPI_Test* as computation), STATS (1: the tracer run
#   only writes the real time per MPI function, mpistats/, no trace), plus the sizes
#   of c3/apps.sh.
# Trace guards (after the QE incident of 2026-12-01, ~285 GB per trace): a trace is
# only captured if Lustre has >= MIN_FREE_GB free (400), polling is not recorded
# (DTWIN_POLL=drop) and a trace larger than MAX_TRACE_GB (30) is deleted.
#   sbatch --nodelist=srv[01-04] --nodes=4 --export=ALL,RPN=128,LABEL=r128,TRACE=1 c3/jobs/fase5.sbatch
# Output: c3/results/fase5-<LABEL>-<jobid>/ (tiempos.csv, nodes.txt, outputs);
#         traces in $DTWIN_DATA/fase5-<LABEL>-<jobid>/trace-<app> (Lustre).
# =============================================================================
#SBATCH --job-name=dtwin-fase5
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=c3/logs/%x-%j.out

set -uo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
source c3/apps.sh
: "${RPN:?}" "${LABEL:?}"
NP=${NP:-512}; REPS=${REPS:-2}; TRACE=${TRACE:-0}
APPS=${APPS:-"gromacs qe amg quicksilver pennant"}
TRACE_APPS=${TRACE_APPS:-$APPS}; MIN_FREE_GB=${MIN_FREE_GB:-400}; MAX_TRACE_GB=${MAX_TRACE_GB:-30}
COMPACT=${COMPACT:-1}; STATS=${STATS:-0}
OUT=$PWD/c3/results/fase5-$LABEL-$SLURM_JOB_ID
RUN=$DTWIN_DATA/fase5-$LABEL-$SLURM_JOB_ID
mkdir -p "$OUT" "$RUN"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
NN=$((NP / RPN))
[ "${#N[@]}" -ge "$NN" ] || { echo "missing nodes: ${#N[@]} < $NN"; exit 1; }
printf "%s\n" "${N[@]:0:NN}" > "$OUT/nodes.txt"
H=$(IFS=,; h=(); for n in "${N[@]:0:NN}"; do h+=("$n:$RPN"); done; echo "${h[*]}")
echo "NP=$NP RPN=$RPN nodes=${N[*]:0:NN}"

run() {   # run <dir> <log> [extra mpirun options]
    local d=$1 log=$2; shift 2
    local map="ppr:$((RPN / 2)):socket"
    [ "$RPN" -eq 1 ] && map="ppr:1:node"
    ( cd "$d" && timeout "${RUN_TIMEOUT:-1800}" mpirun -np "$NP" --host "$H" --map-by "$map" --bind-to core \
        -x UCX_NET_DEVICES=mlx5_0:1 -x OMP_NUM_THREADS=1 "$@" "${CMD[@]}" ) > "$log" 2>&1
}
echo "app,procesos,procesos_por_nodo,nodos,etiqueta,repeticion,tiempo_s" > "$OUT/tiempos.csv"
for app in $APPS; do
    for rep in $(seq 1 "$REPS"); do
        d=$RUN/$app-$rep
        app_setup "$app" "$NP" "$d" || continue
        run "$d" "$OUT/$app-$rep.out" -x LD_PRELOAD="${DTWIN_ROOT:-$HOME/simgrid_smpi}/build-native/libmpi_timer.so"
        t=$(grep -o "init->finalize = [0-9.]*" "$OUT/$app-$rep.out" | awk '{print $3}')
        echo "$app,$NP,$RPN,$NN,$LABEL,$rep,${t:-NA}" | tee -a "$OUT/tiempos.csv"
        [ -z "$t" ] && tail -5 "$OUT/$app-$rep.out"
    done
    if [ "$TRACE" = 1 ] && [[ " $TRACE_APPS " == *" $app "* ]]; then
        free=$(df -BG --output=avail "$DTWIN_DATA" | tail -1 | tr -dc 0-9)
        if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "trace $app skipped: ${free} GB free on Lustre"; continue; fi
        d=$RUN/$app-traza
        app_setup "$app" "$NP" "$d" || continue
        run "$d" "$OUT/$app-traza.out" -x LD_PRELOAD="${DTWIN_ROOT:-$HOME/simgrid_smpi}/build-native/libdtwin_trace.so" \
            -x DTWIN_TRACE_DIR="$RUN/trace-$app" -x DTWIN_HOST_SPEED=12.909e9 -x DTWIN_POLL="${POLL:-drop}" -x DTWIN_COMPACT="$COMPACT" \
            $([ "$STATS" = 1 ] && echo "-x DTWIN_STATS=only")
        if [ "$STATS" = 1 ]; then   # statistics only: keep them with the results
            cp -r "$RUN/trace-$app/mpistats" "$OUT/mpistats-$app" && echo "statistics $app: $OUT/mpistats-$app"
            continue
        fi
        grep -h "dtwin_trace:" "$OUT/$app-traza.out" | sed "s|$RUN/||"
        echo "trace $app: $(ls "$RUN/trace-$app" 2>/dev/null | wc -l) files, $(du -sh "$RUN/trace-$app" 2>/dev/null | cut -f1)"
        size=$(du -s -BG "$RUN/trace-$app" 2>/dev/null | cut -f1 | tr -dc 0-9)
        if [ "${size:-0}" -gt "$MAX_TRACE_GB" ]; then
            echo "trace $app deleted: ${size} GB > ${MAX_TRACE_GB} GB"; rm -rf "${RUN:?}/trace-$app"; continue
        fi
        .venv/bin/python -m dtwin check "$RUN/trace-$app/trace.idx" 2>&1 | tail -1
    fi
done
echo "== end $(date)"
