#!/bin/bash
# =============================================================================
# amg_concurrencia.sbatch – AMG replay with several max-min concurrency limits
# =============================================================================
# Not exclusive: 4 replays in parallel need 4 cores (billed per core).
#   sbatch --export=ALL,TRACE=$DTWIN_DATA/fase5-d-r128-64574/trace-amg c3/jobs/amg_concurrencia.sbatch
# =============================================================================
#SBATCH --job-name=dtwin-amg-conc
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=c3/logs/%x-%j.out

set -eo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
export TIMEOUT=${TIMEOUT:-3300}
time .venv/bin/python -u experiments/c3_amg_concurrencia.py
echo "== end $(date)"
