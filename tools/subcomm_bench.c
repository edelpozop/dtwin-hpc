/* subcomm_bench.c – Latency of small collectives on sub-communicators
 *
 * Splits MPI_COMM_WORLD into groups of G ranks taken every STRIDE ranks (QE's 64-rank
 * groups take every 4th rank of a 256-rank pool: G=64 STRIDE=4) and times allreduce and bcast of each size on them, iterations
 * separated by nothing (back to back, like QE's inner loops). Prints, for rank 0, the
 * mean time per call in microseconds:
 *   op,size_bytes,group,stride,us
 *   mpirun -np 256 ./subcomm_bench 64 1000 4    (group of 64, 1000 iterations, stride 4)
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int g     = argc > 1 ? atoi(argv[1]) : 64;
  int iters  = argc > 2 ? atoi(argv[2]) : 1000;
  int stride = argc > 3 ? atoi(argv[3]) : 1;
  MPI_Comm sub;
  MPI_Comm_split(MPI_COMM_WORLD, (rank / (g * stride)) * stride + rank % stride, rank, &sub);
  static double buf[1 << 15], out[1 << 15];
  const int sizes[] = {8, 128, 1024, 16384, 65536, 262144};
  for (int op = 0; op < 2; op++) {
    for (int s = 0; s < 6; s++) {
      int n = sizes[s] / 8;
      for (int w = 0; w < 2; w++) {   /* w = 0: warm-up */
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int i = 0; i < iters; i++) {
          if (op == 0)
            MPI_Allreduce(buf, out, n, MPI_DOUBLE, MPI_SUM, sub);
          else
            MPI_Bcast(buf, n, MPI_DOUBLE, 0, sub);
        }
        double t = (MPI_Wtime() - t0) / iters, tmax;
        MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (w == 1 && rank == 0)
          printf("%s,%d,%d,%d,%.3f\n", op == 0 ? "allreduce" : "bcast", sizes[s], g, stride, tmax * 1e6);
      }
    }
  }
  MPI_Comm_free(&sub);
  MPI_Finalize();
  return 0;
}
