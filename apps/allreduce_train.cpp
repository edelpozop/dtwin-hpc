/**
 * allreduce_train – Data-parallel training (collective pattern).
 * --------------------------------------------------------------
 * Mimics a distributed training loop: local computation (forward/backward)
 * followed by an MPI_Allreduce of the gradients. Typical of AI workloads on HPC.
 *
 * Usage:  allreduce_train [grad_doubles=262144] [iters=10] [flops_per_iter_scale=1]
 */
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int n     = argc > 1 ? std::atoi(argv[1]) : 262144;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 10;
    const int scale = argc > 3 ? std::atoi(argv[3]) : 1;

    std::vector<double> w(n, 0.01), g(n), gsum(n);
    double t0 = MPI_Wtime();
    for (int it = 0; it < iters; ++it) {
        for (int s = 0; s < scale; ++s)
            for (int i = 0; i < n; ++i) g[i] = w[i] * 0.999 + 1e-6 * (rank + i % 7);
        MPI_Allreduce(g.data(), gsum.data(), n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for (int i = 0; i < n; ++i) w[i] -= 1e-3 * gsum[i] / size;
    }
    double t1 = MPI_Wtime();
    if (rank == 0)
        std::printf("allreduce_train np=%d n=%d iters=%d time=%.6f s w0=%g\n", size, n, iters, t1 - t0, w[0]);
    MPI_Finalize();
    return 0;
}
