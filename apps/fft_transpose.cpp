/**
 * fft_transpose – Global transpose with MPI_Alltoall (all-to-all pattern).
 * -----------------------------------------------------------------------
 * Represents distributed 3D FFTs (e.g. in Quantum ESPRESSO or GROMACS-PME):
 * local computation followed by a global transpose. It stresses the bisection
 * bandwidth of the network; mapping matters less than for stencil, but
 * congestion does matter.
 *
 * Usage:  fft_transpose [doubles_per_pair=4096] [iters=10]
 */
#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int blk   = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 10;

    std::vector<double> a(static_cast<size_t>(blk) * size), b(a.size());
    for (size_t i = 0; i < a.size(); ++i) a[i] = rank + 1e-3 * i;

    double t0 = MPI_Wtime();
    for (int it = 0; it < iters; ++it) {
        // Local "FFT": approximate O(n log n) work
        for (size_t i = 0; i < a.size(); ++i) a[i] = std::sin(a[i]) * 0.5 + std::cos(0.5 * a[i]);
        MPI_Alltoall(a.data(), blk, MPI_DOUBLE, b.data(), blk, MPI_DOUBLE, MPI_COMM_WORLD);
        a.swap(b);
    }
    double t1 = MPI_Wtime();
    if (rank == 0)
        std::printf("fft_transpose np=%d blk=%d iters=%d time=%.6f s\n", size, blk, iters, t1 - t0);
    MPI_Finalize();
    return 0;
}
