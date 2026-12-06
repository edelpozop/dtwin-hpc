#!/usr/bin/env bash
# =============================================================================
# build_coral2.sh – Fetch and build CORAL-2 proxy apps under SMPI
# =============================================================================
# Clones LLNL's Quicksilver, AMG and PENNANT into third_party/src (once) and
# builds each one twice with the SMPI compilers:
#   <app>          plain binary, for `smpirun -trace-ti` captures
#   <app>_traced   linked with the dtwin PMPI tracer (tools/pmpi_tracer)
# MPI-only builds (no OpenMP/GPU). Sources are never modified: compatibility
# with GCC 16 is obtained through compiler flags.
#
# Usage:  ./scripts/build_coral2.sh        (SIMGRID_ROOT defaults to /opt/simgrid-4.1)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
SIMGRID_ROOT=${SIMGRID_ROOT:-/opt/simgrid-4.1}
SMPICC=$SIMGRID_ROOT/bin/smpicc
SMPICXX=$SIMGRID_ROOT/bin/smpicxx
SRC=$ROOT/third_party/src
OUT=$ROOT/build-coral2
mkdir -p "$SRC" "$OUT"

for r in Quicksilver AMG PENNANT; do
    [ -d "$SRC/$r" ] || git clone --depth 1 -q "https://github.com/LLNL/$r.git" "$SRC/$r"
done

# Tracer object, built with the SMPI C compiler
"$SMPICC" -O2 -c "$ROOT/tools/pmpi_tracer/dtwin_trace.c" -o "$OUT/dtwin_trace.o"
TRACED_LDFLAGS="$OUT/dtwin_trace.o -Wl,-Bsymbolic-functions"

# --- Quicksilver (C++, Monte Carlo particle transport) ------------------------
echo "== Quicksilver"
QS_FLAGS=(CXX="$SMPICXX" CXXFLAGS="-O2 -std=c++17 -include cstdint" CPPFLAGS="-DHAVE_MPI -Wno-unused-result")
make -C "$SRC/Quicksilver/src" -j"$(nproc)" "${QS_FLAGS[@]}" LDFLAGS="" > "$OUT/quicksilver.log" 2>&1
cp "$SRC/Quicksilver/src/qs" "$OUT/quicksilver"
"$SMPICXX" -o "$OUT/quicksilver_traced" "$SRC"/Quicksilver/src/*.o $TRACED_LDFLAGS

# --- AMG (C, algebraic multigrid from hypre) ----------------------------------
echo "== AMG"
AMG_CFLAGS="-O2 -std=gnu17 -DTIMER_USE_MPI -DHYPRE_HOPSCOTCH -DHYPRE_BIGINT"
AMG_CFLAGS+=" -Wno-incompatible-pointer-types -Wno-implicit-function-declaration"
make -C "$SRC/AMG" CC="$SMPICC" INCLUDE_CFLAGS="$AMG_CFLAGS" INCLUDE_LFLAGS="-lm" > "$OUT/amg.log" 2>&1
cp "$SRC/AMG/test/amg" "$OUT/amg"
A=$SRC/AMG
"$SMPICC" -o "$OUT/amg_traced" "$A/test/amg.o" $TRACED_LDFLAGS -L"$A/parcsr_ls" -L"$A/parcsr_mv" -L"$A/IJ_mv" \
    -L"$A/seq_mv" -L"$A/krylov" -L"$A/utilities" -lparcsr_ls -lparcsr_mv -lseq_mv -lIJ_mv -lkrylov \
    -lHYPRE_utilities -lm

# --- PENNANT (C++, unstructured-mesh hydrodynamics) ---------------------------
echo "== PENNANT"
make -C "$SRC/PENNANT" -j"$(nproc)" CXX="$SMPICXX" CXXFLAGS_OPT="-O2" CXXFLAGS_OPENMP="" > "$OUT/pennant.log" 2>&1
cp "$SRC/PENNANT/build/pennant" "$OUT/pennant"
"$SMPICXX" -o "$OUT/pennant_traced" "$SRC"/PENNANT/build/*.o $TRACED_LDFLAGS

ls -la "$OUT" | grep -E "quicksilver|amg|pennant"
