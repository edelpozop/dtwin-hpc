/**
 * subcomm_test – Collectives on sub-communicators (QE / GROMACS-like structure).
 * ------------------------------------------------------------------------------
 * MPI_COMM_WORLD is split into groups (like QE "pools" or GROMACS PP/PME ranks).
 * Each iteration:
 *   - every group does an MPI_Alltoall (FFT transpose inside the group),
 *     an MPI_Allreduce and an MPI_Bcast on its own sub-communicator;
 *   - group leaders exchange data point-to-point on MPI_COMM_WORLD, receiving
 *     with MPI_ANY_SOURCE;
 *   - everybody joins a global MPI_Allreduce.
 * Used to show that SMPI time-independent traces lose the communicator of each
 * collective, and to validate the dtwin PMPI tracer.
 *
 * Usage:  subcomm_test [groups=2] [block_doubles=16384] [iters=5]
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int groups = argc > 1 ? atoi(argv[1]) : 2;
    const int blk    = argc > 2 ? atoi(argv[2]) : 16384;
    const int iters  = argc > 3 ? atoi(argv[3]) : 5;

    /* Contiguous groups: ranks [0, size/groups) form group 0, and so on */
    const int color = rank / (size / groups);
    MPI_Comm group;
    MPI_Comm_split(MPI_COMM_WORLD, color, rank, &group);
    int grank, gsize;
    MPI_Comm_rank(group, &grank);
    MPI_Comm_size(group, &gsize);

    double* a = malloc(sizeof(double) * (size_t)blk * gsize);
    double* b = malloc(sizeof(double) * (size_t)blk * gsize);
    for (long i = 0; i < (long)blk * gsize; i++) a[i] = rank + 1e-3 * i;
    double local = rank, sum = 0, global = 0;

    for (int it = 0; it < iters; it++) {
        for (long i = 0; i < (long)blk * gsize; i++) a[i] = a[i] * 0.5 + 1.0;  /* local work */
        MPI_Alltoall(a, blk, MPI_DOUBLE, b, blk, MPI_DOUBLE, group);
        MPI_Allreduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, group);
        MPI_Bcast(b, blk, MPI_DOUBLE, 0, group);

        /* Group leaders: each sends to leader 0, which receives with MPI_ANY_SOURCE */
        if (grank == 0) {
            if (rank == 0) {
                for (int g = 1; g < groups; g++) {
                    MPI_Status st;
                    MPI_Recv(b, blk, MPI_DOUBLE, MPI_ANY_SOURCE, 7, MPI_COMM_WORLD, &st);
                }
            } else {
                MPI_Send(a, blk, MPI_DOUBLE, 0, 7, MPI_COMM_WORLD);
            }
        }
        MPI_Allreduce(&sum, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    if (rank == 0)
        printf("subcomm_test np=%d groups=%d blk=%d iters=%d global=%g\n", size, groups, blk, iters, global);
    free(a);
    free(b);
    MPI_Comm_free(&group);
    MPI_Finalize();
    return 0;
}
