#!/usr/bin/env bash
# =============================================================================
# build_apps.sh – Build GROMACS and Quantum ESPRESSO natively and create inputs
# =============================================================================
# Everything goes into third_party/ (nothing is installed system-wide):
#   GROMACS 2025.3  -> third_party/install/gromacs-2025.3   (gmx_mpi; MPI, no OpenMP/GPU)
#   QE 7.5 (pw.x)   -> third_party/build/qe/bin/pw.x        (MPI, no OpenMP/ScaLAPACK)
#   reference BLAS/LAPACK (QE's submodule) -> third_party/install/lapack
# and creates the inputs used in the report:
#   traces/inputs/gromacs-water/water.tpr   water box, 6 nm, 21 087 atoms, PME
#   traces/inputs/qe-si64/si64.in           64-atom Si supercell, 4 k-points
#
# Requirements: Open MPI (mpicc/mpicxx/mpifort), gfortran, FFTW3, CMake >= 3.18.
# Then trace them with the preloaded tracer (make native), e.g.:
#   LD_PRELOAD=$PWD/build-native/libdtwin_trace.so DTWIN_TRACE_DIR=out \
#     mpirun -np 16 -x LD_PRELOAD -x DTWIN_TRACE_DIR pw.x -nk 2 -in si64.in
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
T=$ROOT/third_party
J=$(nproc)
# CMake 4 rejects projects declaring cmake_minimum_required < 3.5 (LAPACK)
export CMAKE_POLICY_VERSION_MINIMUM=3.5

# --- GROMACS ------------------------------------------------------------------
if [ ! -x "$T/install/gromacs-2025.3/bin/gmx_mpi" ]; then
    mkdir -p "$T/downloads/gromacs" "$T/build/gromacs"
    [ -d "$T/downloads/gromacs/gromacs-2025.3" ] || \
        curl -fsSL https://ftp.gromacs.org/gromacs/gromacs-2025.3.tar.gz | tar xz -C "$T/downloads/gromacs"
    cmake -S "$T/downloads/gromacs/gromacs-2025.3" -B "$T/build/gromacs" \
        -DCMAKE_INSTALL_PREFIX="$T/install/gromacs-2025.3" -DGMX_MPI=ON -DGMX_OPENMP=OFF -DGMX_GPU=OFF \
        -DGMX_FFT_LIBRARY=fftw3 -DGMX_BUILD_OWN_FFTW=OFF -DGMX_SIMD=AVX2_256 -DGMX_INSTALL_LEGACY_API=OFF \
        -DBUILD_TESTING=OFF -DGMX_BUILD_MANUAL=OFF -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx
    cmake --build "$T/build/gromacs" -j "$J" --target install
fi

# --- Quantum ESPRESSO ---------------------------------------------------------
if [ ! -x "$T/build/qe/bin/pw.x" ]; then
    [ -d "$T/src/q-e" ] || git clone --depth 1 --branch qe-7.5 -q https://github.com/QEF/q-e.git "$T/src/q-e"
    git -C "$T/src/q-e" submodule update --init --depth 1 external/lapack
    # Reference BLAS + LAPACK from QE's own submodule (no system BLAS needed)
    cmake -S "$T/src/q-e/external/lapack" -B "$T/build/lapack" -DCMAKE_INSTALL_PREFIX="$T/install/lapack" \
        -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -DCBLAS=OFF -DLAPACKE=OFF -DBUILD_TESTING=OFF
    cmake --build "$T/build/lapack" -j "$J" --target install
    L=$T/install/lapack/lib
    cmake -S "$T/src/q-e" -B "$T/build/qe" -DCMAKE_Fortran_COMPILER=mpifort -DCMAKE_C_COMPILER=mpicc \
        -DQE_ENABLE_MPI=ON -DQE_ENABLE_OPENMP=OFF -DQE_ENABLE_SCALAPACK=OFF -DQE_LAPACK_INTERNAL=OFF \
        -DBLAS_LIBRARIES="$L/libblas.so" -DLAPACK_LIBRARIES="$L/liblapack.so" -DQE_FFTW_VENDOR=FFTW3 \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_RPATH="$L" -DCMAKE_BUILD_RPATH="$L"
    cmake --build "$T/build/qe" -j "$J" --target pw
fi

# --- Inputs ---------------------------------------------------------------------
W=$ROOT/traces/inputs/gromacs-water
if [ ! -f "$W/water.tpr" ]; then
    mkdir -p "$W" && cd "$W"
    source "$T/install/gromacs-2025.3/bin/GMXRC.bash"
    mpirun -np 1 gmx_mpi solvate -cs spc216.gro -box 6 6 6 -o water.gro > solvate.log 2>&1
    N=$(grep -oE "Number of solvent molecules: *[0-9]+" solvate.log | grep -oE "[0-9]+$")
    printf '#include "oplsaa.ff/forcefield.itp"\n#include "oplsaa.ff/spc.itp"\n\n[ system ]\nWater box 6 nm\n\n[ molecules ]\nSOL %s\n' "$N" > topol.top
    cat > md.mdp <<'EOF'
integrator      = md
dt              = 0.002
nsteps          = 200
cutoff-scheme   = Verlet
coulombtype     = PME
rcoulomb        = 1.0
rvdw            = 1.0
fourierspacing  = 0.12
tcoupl          = V-rescale
tc-grps         = System
tau-t           = 0.1
ref-t           = 300
nstcalcenergy   = 100
nstenergy       = 0
nstlog          = 100
nstxout         = 0
gen-vel         = yes
gen-temp        = 300
EOF
    mpirun -np 1 gmx_mpi grompp -f md.mdp -c water.gro -p topol.top -o water.tpr > grompp.log 2>&1
    cd "$ROOT"
fi

Q=$ROOT/traces/inputs/qe-si64
if [ ! -f "$Q/si64.in" ]; then
    mkdir -p "$Q"
    python3 - "$Q" "$T/src/q-e/pseudo" <<'EOF'
import sys
from pathlib import Path
out, pseudo = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
# Diamond-structure Si: 8-atom cubic cell repeated 2x2x2 (64 atoms)
basis = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
         (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)]
pos = [((x + i) / 2, (y + j) / 2, (z + k) / 2)
       for i in range(2) for j in range(2) for k in range(2) for (x, y, z) in basis]
txt = f"""&control
  calculation = 'scf', prefix = 'si64', outdir = './tmp', pseudo_dir = '{pseudo}'
  tprnfor = .false., tstress = .false.
/
&system
  ibrav = 1, celldm(1) = 20.52, nat = {len(pos)}, ntyp = 1, ecutwfc = 15.0
/
&electrons
  electron_maxstep = 5, conv_thr = 1e-8, scf_must_converge = .false., mixing_beta = 0.5
/
ATOMIC_SPECIES
 Si 28.086 Si.bhs
ATOMIC_POSITIONS crystal
""" + "\n".join(f" Si {x:.6f} {y:.6f} {z:.6f}" for x, y, z in pos) + """
K_POINTS automatic
 2 2 2 0 0 0
"""
(out / "si64.in").write_text(txt)
EOF
fi
echo "gmx_mpi: $T/install/gromacs-2025.3/bin/gmx_mpi"
echo "pw.x:    $T/build/qe/bin/pw.x"
