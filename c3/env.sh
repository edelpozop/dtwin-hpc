# =============================================================================
# c3/env.sh – Common environment for the project on the C3 (source it)
# =============================================================================
#   source $DTWIN_ROOT/c3/env.sh   (DTWIN_ROOT defaults to ~/simgrid_smpi)
# Compilers: GCC 12.2 (module gnu12). MPI: NVIDIA HPC-X 2.22 (Open MPI 4.1.7 +
# UCX, tuned for the C3 InfiniBand HDR100), which also ships the OSU
# Micro-Benchmarks. Boost (needed by SimGrid) comes from the site's Spack.
# =============================================================================
export DTWIN_ROOT=${DTWIN_ROOT:-$HOME/simgrid_smpi}   # the repository on the cluster
# The site scripts below are not written for "set -u": relax it while sourcing them
_dtwin_u=$([[ $- == *u* ]] && echo 1 || echo 0); set +u
# Batch jobs run a non-login shell where `module` (Lmod) is not defined yet
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load gnu12/12.2.0 cmake/3.24.2 python/3.12.12 \
    || { echo "env.sh: module load failed" >&2; return 1; }
# The python module sets PYTHONPATH to the system site-packages, which shadows the
# packages of the project's virtual environment (even its pip): drop it.
unset PYTHONPATH

# HPC-X (Open MPI + UCX + OSU benchmarks)
source /opt/ohpc/pub/nvidia/hpcx-2.22/hpcx-init.sh
hpcx_load
export OSU_DIR=$HPCX_OSU_DIR

# Boost 1.77 built with GCC 12.2 (Spack)
export BOOST_ROOT=/opt/ohpc/pub/spack/opt/spack/linux-rocky8-zen3/gcc-12.2.0/boost-1.77.0-kmckb5mt6k2vxm2rhcg7sruly7ik6ayo
# SimGrid's public headers include Boost: make it visible to every compiler call
export CPATH=$BOOST_ROOT/include${CPATH:+:$CPATH}

# SimGrid built in the project (with Fortran, see c3/jobs/build.sbatch)
export SIMGRID_ROOT=$DTWIN_ROOT/third_party/install/simgrid-4.1
export PATH=$SIMGRID_ROOT/bin:$PATH
export LD_LIBRARY_PATH=$SIMGRID_ROOT/lib:${LD_LIBRARY_PATH:-}
# Libraries of the real applications (build_apps.sbatch): OpenBLAS (its module does not
# stay loaded next to HPC-X) and the double-precision FFTW used by QE
export LD_LIBRARY_PATH=/opt/ohpc/pub/libs/gnu12/openblas/0.3.21/lib:$DTWIN_ROOT/third_party/install/fftw-3.3.10/lib:$LD_LIBRARY_PATH

# Large outputs (traces, measurements) on Lustre. ~/lustre points to the
# group's shared directory (/lustre/uc3m_a0/tec_hpc): use a per-user subfolder.
export DTWIN_DATA=$HOME/lustre/$USER/simgrid_smpi_data
mkdir -p "$DTWIN_DATA" 2>/dev/null || true

# Python environment of the project
[ -f "$DTWIN_ROOT/.venv/bin/activate" ] && source "$DTWIN_ROOT/.venv/bin/activate"

[ "$_dtwin_u" = 1 ] && set -u; unset _dtwin_u
