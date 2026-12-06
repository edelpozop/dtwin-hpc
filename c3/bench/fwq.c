/* =============================================================================
 * fwq.c – Fixed Work Quantum: how much of a node's CPU time is stolen ("noise")
 * =============================================================================
 * Every rank repeats a fixed piece of work (a quantum of ~Q microseconds when
 * undisturbed) N times and measures each repetition. A repetition longer than the
 * fastest one was interrupted (OS, daemons, interrupts, other ranks): the excess is a
 * "detour". With -b k, all ranks call MPI_Barrier every k quanta, so the time also
 * shows how detours add up when everyone waits for the slowest rank (as in an
 * application that synchronises often).
 *   mpirun -np P fwq [-q us] [-n quanta] [-b k] > out.txt
 * Output: one line per rank "rank host quanta min_us total_excess_s n>10us n>100us
 * n>1ms n>4ms max_us", then on rank 0 the total time and the ideal time
 * (N * min quantum) of the run.
 * ===========================================================================*/
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static volatile double sink;

static void work(long iters)
{
    double x = 1.0;
    for (long i = 0; i < iters; i++)
        x = x * 1.0000001 + 1e-9;
    sink = x;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double q_us = 100;
    long n = 100000, b = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-q")) q_us = atof(argv[i + 1]);
        if (!strcmp(argv[i], "-n")) n = atol(argv[i + 1]);
        if (!strcmp(argv[i], "-b")) b = atol(argv[i + 1]);
    }
    /* calibrate the loop count of one quantum (best of several tries) */
    long iters = 1000;
    for (;;) {
        double best = 1e9;
        for (int k = 0; k < 20; k++) {
            double t0 = now();
            work(iters);
            double dt = now() - t0;
            if (dt < best) best = dt;
        }
        if (best > 0.2 * q_us * 1e-6) {
            iters = (long)(iters * q_us * 1e-6 / best);
            break;
        }
        iters *= 4;
    }
    /* every rank uses the same loop count (the slowest calibration) */
    MPI_Allreduce(MPI_IN_PLACE, &iters, 1, MPI_LONG, MPI_MIN, MPI_COMM_WORLD);
    float* d = malloc(n * sizeof(float));
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = now();
    for (long i = 0; i < n; i++) {
        double t0 = now();
        work(iters);
        d[i] = (float)(now() - t0);
        if (b > 0 && (i + 1) % b == 0)
            MPI_Barrier(MPI_COMM_WORLD);
    }
    double t_total = now() - t_start;
    double mn = 1e9, mx = 0, excess = 0;
    long c10 = 0, c100 = 0, c1m = 0, c4m = 0;
    for (long i = 0; i < n; i++) {
        if (d[i] < mn) mn = d[i];
        if (d[i] > mx) mx = d[i];
    }
    for (long i = 0; i < n; i++) {
        double e = d[i] - mn;
        excess += e;
        c10 += e > 10e-6;
        c100 += e > 100e-6;
        c1m += e > 1e-3;
        c4m += e > 4e-3;
    }
    char host[64];
    gethostname(host, sizeof host);
    char line[256];
    snprintf(line, sizeof line, "%d %s %ld %.2f %.6f %ld %ld %ld %ld %.1f\n", rank, host, n, mn * 1e6, excess,
             c10, c100, c1m, c4m, (mx - mn) * 1e6);
    /* rank 0 prints every line in order */
    if (rank == 0) {
        printf("# rank host quanta min_us total_excess_s n>10us n>100us n>1ms n>4ms max_excess_us\n");
        fputs(line, stdout);
        for (int r = 1; r < size; r++) {
            MPI_Recv(line, sizeof line, MPI_CHAR, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            fputs(line, stdout);
        }
    } else {
        MPI_Send(line, sizeof line, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
    }
    double tmin;
    MPI_Reduce(&mn, &tmin, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("# total %.4f s, ideal %.4f s (quanta %ld x %.2f us), barrier every %ld\n", t_total, n * tmin, n,
               tmin * 1e6, b);
    free(d);
    MPI_Finalize();
    return 0;
}
