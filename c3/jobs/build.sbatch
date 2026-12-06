#!/bin/bash
# =============================================================================
# build.sbatch – Phase 1: build everything the project needs on the C3
# =============================================================================
#   1. SimGrid 4.1 with Fortran (smpicc/smpicxx/smpif90), into third_party/install
#   2. route_matrix (S4U tool)
#   3. Python venv with dtwin (numpy, matplotlib)
#   4. Tracer + timer + native apps with HPC-X (make native)
#   5. Sanity checks: SMPI hello world, tracer on a 4-rank run, OSU binaries present
# Runs on a compute node (not on the shared front-end). One node, no --exclusive:
# 32 cores are enough to build.
#   sbatch c3/jobs/build.sbatch       (from ~/simgrid_smpi)
# =============================================================================
#SBATCH --job-name=dtwin-build
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=c3/logs/%x-%j.out

set -euo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
J=${SLURM_CPUS_PER_TASK:-8}
echo "== node $(hostname), $(date), $J cores"
gcc --version | head -1; mpicc --version | head -1; cmake --version | head -1; python3 --version

# --- 1. SimGrid with Fortran ---------------------------------------------------
if [ ! -x "$SIMGRID_ROOT/bin/smpif90" ]; then
    echo "== SimGrid"
    B=third_party/build/simgrid
    mkdir -p "$B"
    cmake -S third_party/src/simgrid-4.1 -B $B -DCMAKE_INSTALL_PREFIX="$SIMGRID_ROOT" \
        -DCMAKE_BUILD_TYPE=Release -Denable_fortran=ON -Denable_python=OFF -Denable_lto=ON \
        -Denable_model-checking=OFF -Denable_compile_optimizations=ON -Denable_documentation=OFF \
        -Denable_smpi=ON -DBoost_ROOT="$BOOST_ROOT" -DBOOST_ROOT="$BOOST_ROOT" \
        -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_Fortran_COMPILER=gfortran > $B.cmake.log 2>&1 \
        || { tail -30 $B.cmake.log; exit 1; }
    cmake --build $B -j "$J" > $B.make.log 2>&1 || { tail -30 $B.make.log; exit 1; }
    cmake --build $B --target install > $B.install.log 2>&1
fi
smpirun --version 2>&1 | head -1
ls "$SIMGRID_ROOT/bin"

# --- 2. route_matrix ---------------------------------------------------------
echo "== route_matrix"
cmake -B build-tools -S tools -DSIMGRID_ROOT="$SIMGRID_ROOT" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=g++ > /dev/null
cmake --build build-tools -j "$J" > /dev/null

# --- 3. Python environment -------------------------------------------------------
echo "== Python"
[ -x .venv/bin/python ] || python3 -m venv .venv
if ! .venv/bin/python -c "import dtwin, numpy, matplotlib" 2>/dev/null; then
    .venv/bin/python -m pip install -q --upgrade pip
    .venv/bin/python -m pip install -q -e ".[figures]"
fi
.venv/bin/python -c "import dtwin, numpy, matplotlib; print('dtwin OK, numpy', numpy.__version__)"

# --- 4. Tracer, timer and native apps with HPC-X ---------------------------------
echo "== make native (HPC-X)"
make native > c3/logs/make-native-$SLURM_JOB_ID.log 2>&1 || { tail -30 c3/logs/make-native-$SLURM_JOB_ID.log; exit 1; }
ls build-native

# --- 5. Sanity checks -------------------------------------------------------------
echo "== comprobaciones"
T=$(mktemp -d)
# 5a. SMPI: compile and simulate a tiny MPI program (C and Fortran)
smpicc -O2 apps/subcomm_test.c -o $T/sub_smpi
smpif90 -O2 apps/subcomm_test_f.f90 -o $T/subf_smpi
for i in 0 1 2 3; do echo host$i; done > $T/hf
cp platform.xml $T/
( cd $T && smpirun -np 4 -platform platform.xml -hostfile hf --cfg=smpi/display-timing:yes ./sub_smpi 2 1024 2 2>&1 \
    | grep -E "subcomm|Simulated" )
( cd $T && smpirun -np 4 -platform platform.xml -hostfile hf ./subf_smpi 2 1024 2 2>&1 | grep -E "subcomm" )
# 5b. Tracer with the real MPI (4 ranks on this node)
mpirun -np 4 --oversubscribe --bind-to none -x LD_PRELOAD=$PWD/build-native/libdtwin_trace.so -x DTWIN_TRACE_DIR=$T/tr \
    build-native/subcomm_test_f 2 1024 2 2>&1 | tail -5
.venv/bin/python -m dtwin check $T/tr/trace.idx
# 5c. OSU benchmarks available
ls "$OSU_DIR" | tr '\n' ' '; echo
rm -rf "$T"
echo "== fase 1 completada $(date)"
