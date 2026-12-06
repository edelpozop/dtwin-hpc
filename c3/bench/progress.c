/* =============================================================================
 * progress.c – Why are QE's barriers slow on a full node? Two small experiments
 * =============================================================================
 * Mode "coll" (P ranks, the QE layout): the ranks multiple of 4 are split in two
 * communicators of P/8 ranks with stride 4 (as QE's diagonalisation group with -nk 2)
 * and time MPI_Barrier and small MPI_Allreduce (8 B, 1 KB) on them. Meanwhile the
 * other 3/4 of the ranks either
 *   -o poll    wait inside MPI (MPI_Barrier on MPI_COMM_WORLD, busy polling: QE's Bcast)
 *   -o compute run a compute loop without MPI calls for -d seconds
 *   -o sleep   sleep for -d seconds (idle cores)
 * Output (rank 0): mean microseconds per call (slowest rank of the group).
 * Mode "overlap" (2 ranks on 2 nodes): rank 0 MPI_Isend's S bytes to rank 1, both
 * compute C seconds without MPI calls, then MPI_Wait. With asynchronous progress the
 * time is max(C, transfer); without it, C + transfer (the transfer waits for Wait).
 *   mpirun -np P progress coll -o poll|compute|sleep [-n calls] [-d seconds]
 *   mpirun -np 2 progress overlap
 * Mode "loop" (QE's pattern): the group repeats n times {compute -s us (cpu: register
 * loop; mem: streaming over a 64 MB array per rank), MPI_Barrier, MPI_Allreduce 16 KB}
 * while the others poll in MPI or compute (-o). Output: time per iteration beyond the
 * compute (wait + communication), mean over the group.
 *   mpirun -np P progress loop -o poll|compute -k cpu|mem [-n 10000] [-s 2700]
 * Mode "halo" (AMG's pattern): the P ranks form a 3D grid (MPI_Dims_create) and repeat
 * n times {MPI_Irecv from the 6 neighbours, MPI_Isend to them (-b bytes), compute -s us
 * (memory-bound), MPI_Waitall}. Output: mean microseconds per MPI_Isend and MPI_Irecv
 * call (CPU cost of the call itself, as the tracer's statistics measure it inside the
 * application) and per MPI_Waitall. Gives DTWIN_CALL_COST by node occupancy without the
 * application.
 *   mpirun -np P progress halo [-n 20000] [-b 40] [-s 200]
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

static void spin(double secs)   /* compute without MPI calls */
{
    double t0 = now(), x = 1.0;
    while (now() - t0 < secs)
        for (int i = 0; i < 1000; i++)
            x = x * 1.0000001 + 1e-9;
    sink = x;
}

static double maxall(double v, MPI_Comm c)
{
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, c);
    return v;
}

static void coll(int argc, char** argv)
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const char* other = "poll";
    long n = 2000;
    double d = 10;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-o")) other = argv[i + 1];
        if (!strcmp(argv[i], "-n")) n = atol(argv[i + 1]);
        if (!strcmp(argv[i], "-d")) d = atof(argv[i + 1]);
    }
    int ortho = rank % 4 == 0;
    MPI_Comm g;
    MPI_Comm_split(MPI_COMM_WORLD, ortho ? rank / (size / 2) : MPI_UNDEFINED, rank, &g);
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = now(), res[3] = {0, 0, 0};
    if (ortho) {
        char buf[1024], out[1024];
        memset(buf, 1, sizeof buf);
        int sz[2] = {8, 1024};
        MPI_Barrier(g);
        double t0 = now();
        for (long i = 0; i < n; i++)
            MPI_Barrier(g);
        res[0] = now() - t0;
        for (int k = 0; k < 2; k++) {
            MPI_Barrier(g);
            t0 = now();
            for (long i = 0; i < n; i++)
                MPI_Allreduce(buf, out, sz[k], MPI_BYTE, MPI_BOR, g);
            res[k + 1] = now() - t0;
        }
        for (int k = 0; k < 3; k++)
            res[k] = maxall(res[k], g);
    } else if (!strcmp(other, "compute")) {
        spin(d);
    } else if (!strcmp(other, "sleep")) {
        usleep((useconds_t)(d * 1e6));
    }
    double t_ortho = now() - t_start;
    MPI_Barrier(MPI_COMM_WORLD);   /* "poll": the others wait here from the start */
    MPI_Bcast(res, 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t_max_ortho = ortho ? t_ortho : 0;
    MPI_Allreduce(MPI_IN_PLACE, &t_max_ortho, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0)
        printf("coll P=%d others=%s n=%ld: barrier %.1f us  allreduce8B %.1f us  allreduce1KB %.1f us"
               "  (group time %.2f s%s)\n",
               size, other, n, res[0] / n * 1e6, res[1] / n * 1e6, res[2] / n * 1e6, t_max_ortho,
               strcmp(other, "poll") && t_max_ortho > d ? ", LONGER THAN -d: others were polling at the end" : "");
}

static double* g_arr;
static void stream(double secs)   /* memory-bound compute without MPI calls */
{
    const long N = 8L << 20;   /* 64 MB of doubles */
    if (!g_arr) {
        g_arr = malloc(N * sizeof(double));
        for (long i = 0; i < N; i++) g_arr[i] = 1.0;
    }
    static long pos = 0;
    double t0 = now(), x = 0;
    while (now() - t0 < secs) {
        for (long i = 0; i < 4096; i++) x += g_arr[(pos + i) % N];
        pos = (pos + 4096) % N;
    }
    sink = x;
}

static void loop(int argc, char** argv)
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const char *other = "poll", *kind = "cpu";
    long n = 10000;
    double seg = 2700e-6;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-o")) other = argv[i + 1];
        if (!strcmp(argv[i], "-k")) kind = argv[i + 1];
        if (!strcmp(argv[i], "-n")) n = atol(argv[i + 1]);
        if (!strcmp(argv[i], "-s")) seg = atof(argv[i + 1]) * 1e-6;
    }
    int ortho = rank % 4 == 0, mem = !strcmp(kind, "mem");
    MPI_Comm g;
    MPI_Comm_split(MPI_COMM_WORLD, ortho ? rank / (size / 2) : MPI_UNDEFINED, rank, &g);
    if (mem) stream(0);   /* allocate and touch the array before timing */
    double d = 1.6 * n * seg + 5, res[2] = {0, 0};
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = now();
    if (ortho) {
        static char buf[16384], out[16384];
        double ta = 0;
        for (long i = 0; i < n; i++) {
            if (mem) stream(seg); else spin(seg);
            double t1 = now();
            MPI_Barrier(g);
            double t2 = now();
            MPI_Allreduce(buf, out, sizeof buf, MPI_BYTE, MPI_BOR, g);
            res[0] += t2 - t1;
            ta += now() - t2;
        }
        res[1] = ta;
        MPI_Allreduce(MPI_IN_PLACE, res, 2, MPI_DOUBLE, MPI_SUM, g);
        int gs;
        MPI_Comm_size(g, &gs);
        res[0] /= gs; res[1] /= gs;
    } else if (!strcmp(other, "compute")) {
        if (mem) stream(d); else spin(d);
    }
    double t_g = ortho ? now() - t_start : 0;
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Bcast(res, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &t_g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (rank == 0)
        printf("loop P=%d others=%s kind=%s n=%ld seg=%.0f us: group time %.2f s (compute %.2f s)"
               "  barrier wait %.1f us/iter  allreduce16KB %.1f us/iter%s\n",
               size, other, kind, n, seg * 1e6, t_g, n * seg, res[0] / n * 1e6, res[1] / n * 1e6,
               strcmp(other, "poll") && t_g > d ? "  (others stopped computing before the end)" : "");
}

static void halo(int argc, char** argv)
{
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    long n = 20000, b = 40;
    double seg = 200e-6;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-n")) n = atol(argv[i + 1]);
        if (!strcmp(argv[i], "-b")) b = atol(argv[i + 1]);
        if (!strcmp(argv[i], "-s")) seg = atof(argv[i + 1]) * 1e-6;
    }
    int dims[3] = {0, 0, 0}, per[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, per, 0, &cart);
    int nb[6], k = 0;
    for (int d = 0; d < 3; d++) {
        int lo, hi;
        MPI_Cart_shift(cart, d, 1, &lo, &hi);
        nb[k++] = lo;
        nb[k++] = hi;
    }
    char* sb = calloc(6, b);
    char* rb = calloc(6, b);
    MPI_Request req[12];
    stream(0);
    double ts = 0, tr = 0, tw = 0;
    long cs = 0, cr = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = now();
    for (long it = 0; it < n; it++) {
        int q = 0;
        for (int j = 0; j < 6; j++) {
            if (nb[j] == MPI_PROC_NULL) continue;
            double t0 = now();
            MPI_Irecv(rb + j * b, (int)b, MPI_BYTE, nb[j], 0, cart, &req[q++]);
            tr += now() - t0;
            cr++;
        }
        for (int j = 0; j < 6; j++) {
            if (nb[j] == MPI_PROC_NULL) continue;
            double t0 = now();
            MPI_Isend(sb + j * b, (int)b, MPI_BYTE, nb[j], 0, cart, &req[q++]);
            ts += now() - t0;
            cs++;
        }
        stream(seg);
        double t0 = now();
        MPI_Waitall(q, req, MPI_STATUSES_IGNORE);
        tw += now() - t0;
    }
    double t_total = now() - t_start;
    double v[4] = {cs ? ts / cs : 0, cr ? tr / cr : 0, tw / n, t_total};
    MPI_Allreduce(MPI_IN_PLACE, v, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0)
        printf("halo P=%d grid %dx%dx%d n=%ld bytes=%ld compute=%.0f us: Isend %.2f us  Irecv %.2f us  "
               "Waitall %.1f us  (iteration %.1f us, compute %.0f us)\n",
               size, dims[0], dims[1], dims[2], n, b, seg * 1e6, v[0] / size * 1e6, v[1] / size * 1e6,
               v[2] / size * 1e6, v[3] / size / n * 1e6, seg * 1e6);
    free(sb);
    free(rb);
}

static void overlap(void)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    long sizes[] = {65536, 1 << 20, 8 << 20};
    char* buf = malloc(8 << 20);
    memset(buf, 1, 8 << 20);
    for (int s = 0; s < 3; s++) {
        long S = sizes[s];
        double best[2] = {1e9, 1e9};
        for (int rep = 0; rep < 5; rep++) {   /* transfer alone */
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = now();
            if (rank == 0) MPI_Send(buf, S, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
            else MPI_Recv(buf, S, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Barrier(MPI_COMM_WORLD);
            double t = now() - t0;
            if (t < best[0]) best[0] = t;
        }
        double c = best[0] > 2e-3 ? 2 * best[0] : 4e-3;   /* compute > transfer */
        for (int rep = 0; rep < 5; rep++) {   /* transfer + compute without MPI calls */
            MPI_Request r;
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = now();
            if (rank == 0) MPI_Isend(buf, S, MPI_BYTE, 1, 0, MPI_COMM_WORLD, &r);
            else MPI_Irecv(buf, S, MPI_BYTE, 0, 0, MPI_COMM_WORLD, &r);
            spin(c);
            MPI_Wait(&r, MPI_STATUS_IGNORE);
            MPI_Barrier(MPI_COMM_WORLD);
            double t = now() - t0;
            if (t < best[1]) best[1] = t;
        }
        if (rank == 0)
            printf("overlap %8ld B: transfer %.3f ms, compute %.3f ms, both %.3f ms -> "
                   "async progress hides %.0f %% of the transfer\n",
                   S, best[0] * 1e3, c * 1e3, best[1] * 1e3, 100 * (1 - (best[1] - c) / best[0]));
    }
    free(buf);
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    if (argc > 1 && !strcmp(argv[1], "overlap")) overlap();
    else if (argc > 1 && !strcmp(argv[1], "loop")) loop(argc, argv);
    else if (argc > 1 && !strcmp(argv[1], "halo")) halo(argc, argv);
    else coll(argc, argv);
    MPI_Finalize();
    return 0;
}
