#!/bin/bash
# =============================================================================
# build_apps.sbatch – Block 2: build the real applications on the C3 (HPC-X)
# =============================================================================
#   FFTW 3.3.10 (double, for QE)        -> third_party/install/fftw-3.3.10
#   GROMACS 2025.3 (MPI, own FFTW)      -> third_party/install/gromacs-2025.3 (gmx_mpi)
#   Quantum ESPRESSO 7.5 (pw.x, OpenBLAS, FFTW3, no ScaLAPACK) -> build-apps/pw.x
#   CORAL-2 proxies Quicksilver, AMG, PENNANT (MPI only)       -> build-apps/
# Every app is built independently (a failure does not stop the others) and checked
# with a short run on 8 ranks under the PMPI tracer (LD_PRELOAD) + dtwin check.
# Sources were copied from the laptop (third_party/src, third_party/downloads);
# GROMACS needs CMake >= 3.28 (.venv/bin/cmake, pip).
#   sbatch c3/jobs/build_apps.sbatch
# =============================================================================
#SBATCH --job-name=dtwin-build-apps
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=c3/logs/%x-%j.out

set -uo pipefail
cd "${DTWIN_ROOT:-$HOME/simgrid_smpi}"
source c3/env.sh
J=${SLURM_CPUS_PER_TASK:-8}
TP=$PWD/third_party
OUT=$PWD/build-apps
LOG=$PWD/c3/logs/build-apps-$SLURM_JOB_ID
mkdir -p "$OUT" "$LOG" "$TP/build" "$TP/install"
OB=/opt/ohpc/pub/libs/gnu12/openblas/0.3.21
FFTW=$TP/install/fftw-3.3.10
CMAKE=$PWD/.venv/bin/cmake
TRACER=$PWD/build-native/libdtwin_trace.so
step() { echo "== $1 $(date +%T)"; }
fail() { echo "   FALLO: $1 (ver $LOG)"; }

# --- FFTW (double precision) ------------------------------------------------------
step FFTW
if [ ! -f "$FFTW/lib/libfftw3.so" ]; then
    ( cd "$TP/build" && rm -rf fftw-3.3.10 && tar xzf "$TP/downloads/fftw-3.3.10.tar.gz" && cd fftw-3.3.10 &&
      ./configure --prefix="$FFTW" --enable-shared --enable-avx2 CC=gcc CFLAGS=-O3 > "$LOG/fftw.log" 2>&1 &&
      make -j"$J" >> "$LOG/fftw.log" 2>&1 && make install >> "$LOG/fftw.log" 2>&1 ) || fail FFTW
fi

# --- GROMACS ------------------------------------------------------------------------
step GROMACS
GMX=$TP/install/gromacs-2025.3
if [ ! -x "$GMX/bin/gmx_mpi" ]; then
    ( cd "$TP/build" && rm -rf gromacs-2025.3 && tar xzf "$TP/downloads/gromacs-2025.3.tar.gz" &&
      "$CMAKE" -S gromacs-2025.3 -B gromacs-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$GMX" \
        -DGMX_MPI=ON -DGMX_OPENMP=ON -DGMX_GPU=OFF -DGMX_SIMD=AVX2_256 -DGMX_HWLOC=OFF \
        -DGMX_BUILD_OWN_FFTW=ON -DGMX_BUILD_OWN_FFTW_URL="file://$TP/downloads/fftw-3.3.10.tar.gz" \
        -DGMX_BUILD_OWN_FFTW_MD5=8ccbf6a5ea78a16dbc3e1306e234cc5c \
        -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx > "$LOG/gromacs.log" 2>&1 &&
      "$CMAKE" --build gromacs-build -j"$J" >> "$LOG/gromacs.log" 2>&1 &&
      "$CMAKE" --install gromacs-build >> "$LOG/gromacs.log" 2>&1 ) || fail GROMACS
fi
ln -sf "$GMX/bin/gmx_mpi" "$OUT/gmx_mpi"

# --- Quantum ESPRESSO (pw.x) ---------------------------------------------------------
step QE
if [ ! -x "$OUT/pw.x" ]; then
    ( cd "$TP/src/q-e" && make veryclean > /dev/null 2>&1;
      ./configure MPIF90=mpif90 F90=gfortran CC=mpicc --with-scalapack=no --enable-openmp=no \
        BLAS_LIBS="-L$OB/lib -lopenblas" LAPACK_LIBS="-L$OB/lib -lopenblas" \
        FFT_LIBS="-L$FFTW/lib -lfftw3" CPPFLAGS="-I$FFTW/include" > "$LOG/qe.log" 2>&1 &&
      # configure does not pick FFTW3 from FFT_LIBS: select the backend explicitly
      sed -i -e 's|^DFLAGS *=|DFLAGS = -D__FFTW3 |' -e "s|^IFLAGS *=|IFLAGS = -I$FFTW/include |" make.inc &&
      grep -E "^(DFLAGS|IFLAGS|FFT_LIBS)" make.inc >> "$LOG/qe.log" &&
      make -j"$J" pw >> "$LOG/qe.log" 2>&1 && cp bin/pw.x "$OUT/pw.x" ) || fail QE
fi

# --- CORAL-2 proxies ------------------------------------------------------------------
step Quicksilver
( make -C "$TP/src/Quicksilver/src" clean > /dev/null 2>&1;
  make -C "$TP/src/Quicksilver/src" -j"$J" CXX=mpicxx CXXFLAGS="-O2 -std=c++17 -include cstdint" \
     CPPFLAGS="-DHAVE_MPI -Wno-unused-result" LDFLAGS="" > "$LOG/quicksilver.log" 2>&1 &&
  cp "$TP/src/Quicksilver/src/qs" "$OUT/quicksilver" ) || fail Quicksilver
step AMG
( make -C "$TP/src/AMG" clean > /dev/null 2>&1;
  make -C "$TP/src/AMG" CC=mpicc INCLUDE_CFLAGS="-O2 -std=gnu17 -DTIMER_USE_MPI -DHYPRE_HOPSCOTCH -DHYPRE_BIGINT -Wno-incompatible-pointer-types -Wno-implicit-function-declaration" \
     INCLUDE_LFLAGS="-lm" > "$LOG/amg.log" 2>&1 && cp "$TP/src/AMG/test/amg" "$OUT/amg" ) || fail AMG
step PENNANT
( make -C "$TP/src/PENNANT" clean > /dev/null 2>&1;
  make -C "$TP/src/PENNANT" -j"$J" CXX=mpicxx CXXFLAGS_OPT="-O2" CXXFLAGS_OPENMP="" > "$LOG/pennant.log" 2>&1 &&
  cp "$TP/src/PENNANT/build/pennant" "$OUT/pennant" ) || fail PENNANT
ls -la "$OUT"

# --- Quick checks: 8 ranks under the tracer -------------------------------------------
step comprobaciones
T=$(mktemp -d)
chk() {   # chk <name> <dir> <command...>
    local name=$1 dir=$2; shift 2
    ( cd "$dir" && timeout 600 mpirun -np 8 --oversubscribe --bind-to none -x OMP_NUM_THREADS=1 \
        -x LD_PRELOAD="$TRACER" -x DTWIN_TRACE_DIR="$T/$name" -x DTWIN_HOST_SPEED=12.909e9 "$@" \
        > "$T/$name.out" 2>&1 ) && .venv/bin/python -m dtwin check "$T/$name/trace.idx" 2>&1 | tail -1 \
        | sed "s/^/   $name: /" || { echo "   $name: FALLO"; tail -5 "$T/$name.out"; }
}
mkdir -p "$T/gmx" "$T/qe"
cp inputs/gromacs/benchMEM.tpr "$T/gmx/"
chk gromacs "$T/gmx" "$OUT/gmx_mpi" mdrun -s benchMEM.tpr -nsteps 20 -ntomp 1 -noconfout -resethway -g md.log
cp inputs/qe/* "$T/qe/"
sed 's/nbnd = 800/nbnd = 64/; s/electron_maxstep = 2/electron_maxstep = 1/; s/ecutwfc = 25.0/ecutwfc = 10.0/; s/ecutrho = 200.0/ecutrho = 40.0/' \
    inputs/qe/ausurf.in > "$T/qe/small.in"
chk qe "$T/qe" "$OUT/pw.x" -nk 2 -in small.in
chk quicksilver "$PWD" "$OUT/quicksilver" -i "$TP/src/Quicksilver/Examples/CORAL2_Benchmark/Problem1/Coral2_P1.inp" -X 16 -Y 16 -Z 16 -x 16 -y 16 -z 16 -I 2 -J 2 -K 2 -n 10000
chk amg "$PWD" "$OUT/amg" -n 32 32 32 -P 2 2 2 -problem 1
chk pennant "$PWD" "$OUT/pennant" "$TP/src/PENNANT/test/sedovsmall/sedovsmall.pnt"
rm -rf "$T"
echo "== end $(date)"
