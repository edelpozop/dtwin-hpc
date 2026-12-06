#!/bin/bash
# =============================================================================
# simular_parcial.sbatch – phase 5 simulations on part of a node (billed per core)
# =============================================================================
# Like simular_fase5.sbatch but not exclusive: for a few long simulations (QE) it is
# much cheaper than paying a whole node. One simulation per core; each replay of QE
# with 512 processes needs ~8 GB. Choose cores, memory and time on the command line:
#   sbatch --cpus-per-task=17 --mem=160G --time=24:00:00 \
#          --export=ALL,APPS=qe,OUT_TAG=_qe,SIM_TIMEOUT=80000 c3/jobs/simular_parcial.sbatch
# SCRIPT=c3_barrido.py runs the placement sweep instead of c3_fase5.py (same variables).
# =============================================================================
#SBATCH --job-name=dtwin-sim-parcial
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
# own build directory: relinking build-tools/dtwin_replay would crash other jobs using it
export DTWIN_TOOLS=$PWD/build-tools-$SLURM_JOB_ID
cmake -B "$DTWIN_TOOLS" -S tools -DSIMGRID_ROOT="$SIMGRID_ROOT" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ > /dev/null
cmake --build "$DTWIN_TOOLS" -j "${SLURM_CPUS_PER_TASK:-4}" 2>&1 | tail -1
trap 'rm -rf "$DTWIN_TOOLS"' EXIT
export MEAS_ROOT=$PWD/c3/results TRACE_ROOT=$DTWIN_DATA WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}
time .venv/bin/python -u experiments/${SCRIPT:-c3_fase5.py}
echo "== end $(date)"
