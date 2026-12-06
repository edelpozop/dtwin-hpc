/**
 * mpi_timer – measures the MPI_Init -> MPI_Finalize time of an MPI program.
 * ------------------------------------------------------------------------
 * Minimal PMPI library (LD_PRELOAD) that only intercepts initialization and
 * finalization, so its overhead is negligible. It gives the native reference
 * a TI replay should reproduce: the replay of a dtwin trace also spans from
 * MPI_Init to MPI_Finalize. Rank 0 prints the maximum over all ranks:
 *   mpi_timer: init->finalize = <seconds> s
 * C and Fortran (gfortran / Open MPI) entry points.
 */
#include <mpi.h>
#include <stdio.h>
#include <time.h>

static double t0;

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int MPI_Init(int* argc, char*** argv)
{
    int r = PMPI_Init(argc, argv);
    t0    = now();
    return r;
}

int MPI_Init_thread(int* argc, char*** argv, int req, int* prov)
{
    int r = PMPI_Init_thread(argc, argv, req, prov);
    t0    = now();
    return r;
}

int MPI_Finalize(void)
{
    double dt = now() - t0, mx = 0;
    int me;
    PMPI_Comm_rank(MPI_COMM_WORLD, &me);
    PMPI_Reduce(&dt, &mx, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (me == 0)
        fprintf(stderr, "mpi_timer: init->finalize = %.6f s\n", mx);
    return PMPI_Finalize();
}

void mpi_init_(MPI_Fint* ierr) { *ierr = MPI_Init(NULL, NULL); }

void mpi_init_thread_(MPI_Fint* req, MPI_Fint* prov, MPI_Fint* ierr)
{
    int p;
    *ierr = MPI_Init_thread(NULL, NULL, *req, &p);
    *prov = p;
}

void mpi_finalize_(MPI_Fint* ierr) { *ierr = MPI_Finalize(); }
