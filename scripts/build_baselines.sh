#!/usr/bin/env bash
# =============================================================================
# build_baselines.sh – Scotch (mapping baseline) and NPB-DT (Vardas et al. benchmark)
# =============================================================================
#   Scotch v7.0.17  -> third_party/install/scotch   (gmap, amk_grf; used by dtwin/scotch.py)
#   NPB 3.4.3 DT    -> build-coral2/npb_dt_C        (class C, built with smpicc)
# Everything stays inside the project; nothing is installed system-wide.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
T=$ROOT/third_party
SIMGRID_ROOT=${SIMGRID_ROOT:-/opt/simgrid-4.1}
export CMAKE_POLICY_VERSION_MINIMUM=3.5

# --- Scotch ---------------------------------------------------------------------
if [ ! -x "$T/install/scotch/bin/gmap" ]; then
    mkdir -p "$T/src"
    [ -d "$T/src/scotch" ] || git clone -q https://gitlab.inria.fr/scotch/scotch.git "$T/src/scotch"
    git -C "$T/src/scotch" fetch -q --depth 1 origin tag v7.0.17
    git -C "$T/src/scotch" checkout -q v7.0.17
    cmake -S "$T/src/scotch" -B "$T/build/scotch" -DCMAKE_INSTALL_PREFIX="$T/install/scotch" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_PTSCOTCH=OFF -DBUILD_LIBESMUMPS=OFF \
        -DBUILD_LIBSCOTCHMETIS=OFF -DBUILD_FORTRAN=OFF -DENABLE_TESTS=OFF
    cmake --build "$T/build/scotch" -j "$(nproc)" --target install
fi

# --- NPB-DT (class C) under SMPI ------------------------------------------------
if [ ! -x "$ROOT/build-coral2/npb_dt_C" ]; then
    mkdir -p "$T/downloads/npb" "$ROOT/build-coral2"
    [ -d "$T/downloads/npb/NPB3.4.3" ] || \
        curl -fsSL https://www.nas.nasa.gov/assets/npb/NPB3.4.3.tar.gz | tar xz -C "$T/downloads/npb"
    N=$T/downloads/npb/NPB3.4.3/NPB3.4-MPI
    sed -e "s|^MPICC = mpicc|MPICC = $SIMGRID_ROOT/bin/smpicc|" \
        -e 's|^CFLAGS\t= -O3|CFLAGS\t= -O2 -std=gnu17|' \
        -e 's|^MPIFC = mpif90|MPIFC = gfortran|' "$N/config/make.def.template" > "$N/config/make.def"
    make -C "$N" -j1 DT CLASS=C       # -j1: the NPB Makefiles race when built in parallel
    cp "$N/bin/dt.C.x" "$ROOT/build-coral2/npb_dt_C"
fi
ls -la "$T/install/scotch/bin/gmap" "$ROOT/build-coral2/npb_dt_C"
