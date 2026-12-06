#!/bin/bash
# build_tracer.sbatch – rebuild the PMPI tracer, timer and native test apps with HPC-X
# (make native) after changes to tools/pmpi_tracer. One node, 8 cores, a few seconds.
#   sbatch c3/jobs/build_tracer.sbatch
#SBATCH --job-name=dtwin-build-tracer
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=c3/logs/%x-%j.out
set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
make native > c3/logs/make-native-$SLURM_JOB_ID.log 2>&1 || { tail -20 c3/logs/make-native-$SLURM_JOB_ID.log; exit 1; }
ls -la build-native/libdtwin_trace.so
