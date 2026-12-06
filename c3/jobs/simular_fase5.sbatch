#!/bin/bash
# =============================================================================
# simular_fase5.sbatch – replay the phase 5 traces in the C3 model, on the C3
# =============================================================================
# The traces of the real applications (GROMACS ~5 GB each) stay on Lustre: the digital
# twin runs on one compute node with many simulations in parallel
# (experiments/c3_fase5.py, WORKERS at a time). Rebuilds the S4U tools first
# (dtwin_replay with location-dependent factors, Isend cost and occupancy profile).
#   sbatch c3/jobs/simular_fase5.sbatch
# Output: data/c3_fase5.csv, results/tables/c3_fase5.tex (in ~/simgrid_smpi)
# =============================================================================
#SBATCH --job-name=dtwin-sim-f5
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
cmake -B build-tools -S tools -DSIMGRID_ROOT="$SIMGRID_ROOT" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ > /dev/null
cmake --build build-tools -j 16 2>&1 | tail -2
export MEAS_ROOT=$PWD/c3/results TRACE_ROOT=$DTWIN_DATA WORKERS=${WORKERS:-48}
time .venv/bin/python -u experiments/c3_fase5.py
echo "== end $(date)"
