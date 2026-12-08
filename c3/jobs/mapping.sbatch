#!/bin/bash
# =============================================================================
# mapping.sbatch – the applications with rank orders from mapping tools (Scotch, TopoMatch)
# =============================================================================
# Same runs as apps.sbatch (512 processes, inputs of c3/apps.sh, libmpi_timer), but each
# process is placed with an Open MPI rankfile built from c3/mappings/<PLACEMENT>/
# <mapper>-<app>.txt (experiments/c3_mapping.py STEP=map): line r = index of the core of
# rank r in the tree order of the allocation (nodes as allocated, sorted by name, which
# groups them by leaf; then socket, then core). Mappers are interleaved within each
# repetition so that they see the same state of the machine.
# Variables: PLACEMENT (r128 | r32l2), APPS ("gromacs pennant quicksilver amg"),
#   MAPPERS ("identity scotch topomatch"), REPS (2), NP (512),
#   CHECK=1: stop after the binding check. The check always runs first: /bin/true with
#   --report-bindings for every mapping; if any rank is not bound to the core the
#   rankfile asks for, the job stops before running the applications.
#   sbatch --nodes=4 --nodelist=srv[19-22] --export=ALL,PLACEMENT=r128 c3/jobs/mapping.sbatch
#   sbatch --nodes=16 --nodelist=<8 nodes on each of two leaves> --export=ALL,PLACEMENT=r32l2 c3/jobs/mapping.sbatch
# Output: c3/results/fase5-map-<PLACEMENT>-<jobid>/ (times.csv, nodes.txt, outputs).
# =============================================================================
#SBATCH --job-name=dtwin-mapping
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=c3/logs/%x-%j.out

set -uo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
source c3/apps.sh
: "${PLACEMENT:?}"
NP=${NP:-512}; REPS=${REPS:-2}; CHECK=${CHECK:-0}
APPS=${APPS:-"gromacs pennant quicksilver amg"}
MAPPERS=${MAPPERS:-"identity scotch topomatch"}
case $PLACEMENT in
    r128) RPN=128 ;;
    r32l2) RPN=32 ;;
    *) echo "unknown PLACEMENT $PLACEMENT"; exit 1 ;;
esac
OUT=$PWD/c3/results/fase5-map-$PLACEMENT-$SLURM_JOB_ID
RUN=$DTWIN_DATA/fase5-map-$PLACEMENT-$SLURM_JOB_ID
mkdir -p "$OUT" "$RUN"
mapfile -t N < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
NN=$((NP / RPN))
[ "${#N[@]}" -ge "$NN" ] || { echo "missing nodes: ${#N[@]} < $NN"; exit 1; }
printf "%s\n" "${N[@]:0:NN}" > "$OUT/nodes.txt"
HALF=$((RPN / 2))
echo "NP=$NP RPN=$RPN placement=$PLACEMENT nodes=${N[*]:0:NN}"

rankfile() {   # rankfile <mapping file> <output>: core index -> node, socket, core in socket
    awk -v rpn="$RPN" -v half="$HALF" -v nodes="${N[*]:0:NN}" '
        BEGIN { split(nodes, h, " ") }
        { c = $1; n = int(c / rpn); w = c % rpn
          printf "rank %d=%s slot=%d:%d\n", NR - 1, h[n + 1], int(w / half), w % half }' "$1" > "$2"
}

check() {   # check <rankfile> <report>: every rank bound where the rankfile says
    .venv/bin/python - "$1" "$2" <<'EOF'
import re, sys
want = {}
for ln in open(sys.argv[1]):
    m = re.match(r"rank (\d+)=(\S+) slot=(\d+):(\d+)", ln)
    want[int(m[1])] = (m[2], int(m[3]), int(m[4]))
got = {}
for ln in open(sys.argv[2]):
    m = re.search(r"\[(\S+?):\d+\] MCW rank (\d+) bound to socket (\d+)\[core (\d+)", ln)
    if m:
        got[int(m[2])] = (m[1], int(m[3]), int(m[4]))
# core numbers in the report are global (socket 1 starts at 64): compare within socket
bad = [r for r, (h, s, c) in want.items()
       if r not in got or got[r][0] != h or got[r][1] != s or got[r][2] % 64 != c]
print(f"{len(got)}/{len(want)} ranks reported, {len(bad)} misplaced" + (f": {bad[:5]}" if bad else ""))
EOF
}

run() {   # run <dir> <log> <rankfile> [extra mpirun options]
    local d=$1 log=$2 rf=$3; shift 3
    ( cd "$d" && timeout "${RUN_TIMEOUT:-1800}" mpirun -np "$NP" --rankfile "$rf" --bind-to core \
        -x UCX_NET_DEVICES=mlx5_0:1 -x OMP_NUM_THREADS=1 "$@" "${CMD[@]}" ) > "$log" 2>&1
}

for app in $APPS; do
    for mapper in $MAPPERS; do
        f=c3/mappings/$PLACEMENT/$mapper-$app.txt
        [ -f "$f" ] || { echo "missing $f"; exit 1; }
        rankfile "$f" "$OUT/rankfile-$mapper-$app"
    done
done

# Always check the bindings first (a few seconds per mapping); stop if any rank is misplaced
bad=0
for app in $APPS; do
    for mapper in $MAPPERS; do
        rf=$OUT/rankfile-$mapper-$app
        mpirun -np "$NP" --rankfile "$rf" --bind-to core --report-bindings /bin/true > "$OUT/bind-$mapper-$app.txt" 2>&1
        res=$(check "$rf" "$OUT/bind-$mapper-$app.txt")
        echo "binding $app $mapper: $res"
        [[ "$res" == "$NP/$NP ranks reported, 0 misplaced" ]] || bad=1
    done
done
[ "$bad" = 0 ] || { echo "bindings differ from the rankfiles: no runs"; exit 1; }
if [ "$CHECK" = 1 ]; then echo "== end $(date)"; exit 0; fi

echo "app,np,ppn,nodes,placement,mapper,rep,time_s" > "$OUT/times.csv"
for rep in $(seq 1 "$REPS"); do
    for app in $APPS; do
        for mapper in $MAPPERS; do
            d=$RUN/$app-$mapper-$rep
            app_setup "$app" "$NP" "$d" || continue
            run "$d" "$OUT/$app-$mapper-$rep.out" "$OUT/rankfile-$mapper-$app" \
                -x LD_PRELOAD="${DTWIN_ROOT:-$HOME/simgrid_smpi}/build-native/libmpi_timer.so"
            t=$(grep -o "init->finalize = [0-9.]*" "$OUT/$app-$mapper-$rep.out" | awk '{print $3}')
            echo "$app,$NP,$RPN,$NN,$PLACEMENT,$mapper,$rep,${t:-NA}" | tee -a "$OUT/times.csv"
            [ -z "$t" ] && tail -5 "$OUT/$app-$mapper-$rep.out"
            rm -rf "$d"
        done
    done
done
echo "== end $(date)"
