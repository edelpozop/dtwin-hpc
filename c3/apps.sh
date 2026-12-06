# =============================================================================
# c3/apps.sh – how every real application is run on the C3 (sourced by the jobs)
# =============================================================================
#   app_setup <app> <np> <dir>   copies the inputs into <dir> and sets the array CMD
# Apps: gromacs (benchRIB, 2 M atoms), qe (AUSURF112), quicksilver, amg, pennant
# (CORAL-2 proxies, weak scaling: fixed work per rank, 3D decomposition close to a
# cube). Sizes can be tuned with GMX_STEPS, QS_PARTICLES, QS_CELLS, AMG_N,
# PENNANT_ZONES, PENNANT_CYCLES.
# =============================================================================
APPS_ROOT=${DTWIN_ROOT:-$HOME/simgrid_smpi}
APPS_BIN=$APPS_ROOT/build-apps
APPS_IN=$APPS_ROOT/inputs

dims3() {   # dims3 <n>: three factors of n as close as possible to a cube (largest first)
    local n=$1 best="" bd=999999 i j k
    for ((i = 1; i * i * i <= n; i++)); do
        ((n % i)) && continue
        for ((j = i; i * j * j <= n; j++)); do
            (((n / i) % j)) && continue
            k=$((n / i / j))
            local d=$((k - i))
            ((d < bd)) && { bd=$d; best="$k $j $i"; }
        done
    done
    echo "$best"
}

app_setup() {
    local app=$1 np=$2 dir=$3
    mkdir -p "$dir"
    case $app in
    gromacs)
        cp "$APPS_IN/gromacs/benchRIB.tpr" "$dir/"
        # -notunepme: PME tuning changes from run to run (and clashes with -resethway)
        # GMX_ARGS: extra mdrun options. benchRIB (box ~25.5 x 25.5 x 22 nm, minimum cell
        # 2.69 nm) fits at most 9 x 9 x 8 PP domains: with 1024 ranks the automatic 768 PP
        # fails, "-npme 448 -dd 9 8 8" works (512 ranks: automatic 8 x 8 x 6 + 128 PME)
        read -r -a gmx_extra <<< "${GMX_ARGS:-}"
        CMD=("$APPS_BIN/gmx_mpi" mdrun -s benchRIB.tpr -nsteps "${GMX_STEPS:-2000}" -notunepme -noconfout
             -ntomp 1 -g md.log "${gmx_extra[@]}") ;;
    qe)
        cp "$APPS_IN/qe/ausurf.in" "$APPS_IN/qe/Au.pbe-nd-van.UPF" "$dir/"
        CMD=("$APPS_BIN/pw.x" -nk 2 -in ausurf.in) ;;
    quicksilver)
        read -r I J K <<< "$(dims3 "$np")"
        local c=${QS_CELLS:-16} X Y Z npart=$((np * ${QS_PARTICLES:-200000}))
        X=$((c * I)); Y=$((c * J)); Z=$((c * K))
        # QS_GLOBAL="X Y Z": fixed global mesh (strong scaling) with QS_NPART particles in
        # total; "128 128 128" and 102400000 is the problem of 512 ranks with the defaults
        if [ -n "${QS_GLOBAL:-}" ]; then
            read -r X Y Z <<< "$QS_GLOBAL"; npart=${QS_NPART:-102400000}
        fi
        CMD=("$APPS_BIN/quicksilver" -i "$APPS_ROOT/third_party/src/Quicksilver/Examples/CORAL2_Benchmark/Problem1/Coral2_P1.inp"
             -X "$X" -Y "$Y" -Z "$Z" -x "$X" -y "$Y" -z "$Z" -I "$I" -J "$J" -K "$K" -n "$npart") ;;
    amg)
        read -r I J K <<< "$(dims3 "$np")"
        local n=${AMG_N:-64}
        # AMG_NXYZ="nx ny nz": local grid per rank (e.g. "32 64 64" with 1024 ranks keeps
        # the global 512^3 of 512 ranks with -n 64)
        read -r -a nxyz <<< "${AMG_NXYZ:-$n $n $n}"
        CMD=("$APPS_BIN/amg" -problem 1 -n "${nxyz[@]}" -P "$I" "$J" "$K") ;;
    pennant)
        local side
        side=$(awk -v z=$((np * ${PENNANT_ZONES:-40000})) 'BEGIN{s = int(sqrt(z) / 16 + 0.5) * 16; print s}')
        cat > "$dir/sedov.pnt" <<PNT
cstop   ${PENNANT_CYCLES:-1000}
tstop   1.0
meshtype rect
meshparams $side $side 1.125 1.125
subregion 0.0 0.025  0.0 0.025
rinitsub 1.0
einitsub 5027.7
bcx     0.0 1.125
bcy     0.0 1.125
ssmin   0.1
q1      0.1
q2      1.0
dtinit  2.5e-6
dtreport 100
chunksize 512
PNT
        CMD=("$APPS_BIN/pennant" sedov.pnt) ;;
    *) echo "app_setup: unknown application $app" >&2; return 1 ;;
    esac
}
