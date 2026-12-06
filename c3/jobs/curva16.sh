#!/bin/bash
# =============================================================================
# curva16.sh – Submit the fixed-allocation curve: 16 nodes, 16..1024 ranks
# =============================================================================
# Strong scaling with the global problem of the 512-rank runs (phase 5):
#   PENNANT 512 x 40000 zones; AMG 512^3 (local grid 512/I x 512/J x 512/K with the
#   I x J x K decomposition of c3/apps.sh); Quicksilver 64^3 cells, 10.49 M particles
#   (2 new particles per cell and cycle; 1/16 of the 512-rank validation problem);
#   GROMACS benchRIB with GMX_STEPS (500 here, 2000 in phase 5).
# Usage (on the C3, from ~/simgrid_smpi):
#   c3/jobs/curva16.sh run   <np> <reps> <apps> [time]   16 nodes, np/16 ranks per node
#   c3/jobs/curva16.sh run8  <np> <reps> <apps> [time]   8 nodes, np/8 ranks per node (c8-n<np>)
#   c3/jobs/curva16.sh trace <np> <apps> [time]          traced run on the fewest nodes
#                                                        (np <= 128: 1 node; else np/128)
# Labels: c16-n<np> (16 nodes) and c16t-n<np> (traced, compact). Prints the job id.
# =============================================================================
set -euo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/apps.sh
mode=$1; np=$2
read -r I J K <<< "$(dims3 "$np")"
sizes="PENNANT_ZONES=$((512 * 40000 / np)),AMG_NXYZ=$((512 / I)) $((512 / J)) $((512 / K)),QS_GLOBAL=64 64 64,QS_NPART=10485760,GMX_STEPS=500"
[ "$np" -eq 1024 ] && sizes="$sizes,GMX_ARGS=-npme 448 -dd 9 8 8"
case $mode in
run)
    reps=$3; apps=$4; t=${5:-01:00:00}
    sbatch --parsable --nodes=16 --exclude=srv31 --time="$t" \
        --export="ALL,NP=$np,RPN=$((np / 16)),LABEL=c16-n$np,REPS=$reps,TRACE=0,RUN_TIMEOUT=3000,APPS=$apps,$sizes" \
        c3/jobs/fase5.sbatch ;;
run8)
    reps=$3; apps=$4; t=${5:-01:00:00}
    sbatch --parsable --nodes=8 --exclude=srv31 --time="$t" \
        --export="ALL,NP=$np,RPN=$((np / 8)),LABEL=c8-n$np,REPS=$reps,TRACE=0,RUN_TIMEOUT=3000,APPS=$apps,$sizes" \
        c3/jobs/fase5.sbatch ;;
trace)
    apps=$3; t=${4:-01:00:00}
    if [ "$np" -le 128 ]; then nn=1; rpn=$np; else nn=$((np / 128)); rpn=128; fi
    sbatch --parsable --nodes="$nn" --exclude=srv31 --time="$t" \
        --export="ALL,NP=$np,RPN=$rpn,LABEL=c16t-n$np,REPS=1,TRACE=1,RUN_TIMEOUT=3000,APPS=$apps,$sizes" \
        c3/jobs/fase5.sbatch ;;
*) echo "uso: $0 run|run8|trace ..." >&2; exit 1 ;;
esac
