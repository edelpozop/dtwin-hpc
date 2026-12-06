/**
 * stencil2d – 2D Jacobi with halo exchange (neighbourhood pattern).
 * -----------------------------------------------------------------
 * Represents CFD / finite-difference codes: each rank exchanges its borders
 * with 4 neighbours (N/S/E/W) on a logical Px x Py grid.
 * This is the case where topology-aware mapping has the largest impact:
 * logical neighbours should be physically close.
 *
 * Usage:  stencil2d [N_local=256] [iters=20]
 *   N_local : side of the local subdomain (doubles)
 *   iters   : number of iterations
 *
 * Note: uses MPI_COMM_WORLD with hand-computed neighbours (no MPI_Cart_create)
 * so that SMPI TI traces can be replayed with smpireplaymain.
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

    const int n     = argc > 1 ? std::atoi(argv[1]) : 256;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 20;

    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    const int px = dims[0], py = dims[1];
    const int cx = rank % px, cy = rank / px;
    auto id = [&](int x, int y) { return ((y + py) % py) * px + ((x + px) % px); };
    // Periodic neighbours: 0=W, 1=E, 2=N, 3=S
    const int nb[4] = {id(cx - 1, cy), id(cx + 1, cy), id(cx, cy - 1), id(cx, cy + 1)};

    const int w = n + 2;
    std::vector<double> u(w * w, 1.0), v(w * w, 0.0);
    std::vector<double> sbuf[4], rbuf[4];
    for (int k = 0; k < 4; ++k) { sbuf[k].resize(n); rbuf[k].resize(n); }

    double t0 = MPI_Wtime();
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < n; ++i) {
            sbuf[0][i] = u[(i + 1) * w + 1];
            sbuf[1][i] = u[(i + 1) * w + n];
            sbuf[2][i] = u[1 * w + i + 1];
            sbuf[3][i] = u[n * w + i + 1];
        }
        MPI_Request req[8];
        for (int k = 0; k < 4; ++k) {
            MPI_Irecv(rbuf[k].data(), n, MPI_DOUBLE, nb[k], k ^ 1, MPI_COMM_WORLD, &req[k]);
            MPI_Isend(sbuf[k].data(), n, MPI_DOUBLE, nb[k], k, MPI_COMM_WORLD, &req[4 + k]);
        }
        MPI_Waitall(8, req, MPI_STATUSES_IGNORE);
        for (int i = 0; i < n; ++i) {
            u[(i + 1) * w + 0]     = rbuf[0][i];
            u[(i + 1) * w + n + 1] = rbuf[1][i];
            u[0 * w + i + 1]       = rbuf[2][i];
            u[(n + 1) * w + i + 1] = rbuf[3][i];
        }
        for (int y = 1; y <= n; ++y)
            for (int x = 1; x <= n; ++x)
                v[y * w + x] = 0.25 * (u[y * w + x - 1] + u[y * w + x + 1] + u[(y - 1) * w + x] + u[(y + 1) * w + x]);
        u.swap(v);
    }
    double local = u[w + 1], global = 0;
    MPI_Reduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    if (rank == 0)
        std::printf("stencil2d grid=%dx%d n=%d iters=%d time=%.6f s check=%g\n", px, py, n, iters, t1 - t0, global);
    MPI_Finalize();
    return 0;
}
