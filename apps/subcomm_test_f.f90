! subcomm_test_f – Fortran version of apps/subcomm_test.c
! ---------------------------------------------------------
! Same structure (sub-communicator collectives + leader point-to-point with
! MPI_ANY_SOURCE + a global allreduce), written with the `use mpi` interface
! that Quantum ESPRESSO uses. Checks that the dtwin PMPI tracer also captures
! Fortran codes.
!
! Usage:  subcomm_test_f [groups=2] [block_doubles=16384] [iters=5]
program subcomm_test_f
  use mpi
  implicit none
  integer :: ierr, rank, nprocs, groups, blk, iters, color, grp, grank, gsize, it, g
  integer :: st(MPI_STATUS_SIZE)
  character(len=32) :: arg
  double precision, allocatable :: a(:), b(:)
  double precision :: local, gsum, global

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, nprocs, ierr)

  groups = 2; blk = 16384; iters = 5
  if (command_argument_count() >= 1) then
     call get_command_argument(1, arg); read(arg, *) groups
  end if
  if (command_argument_count() >= 2) then
     call get_command_argument(2, arg); read(arg, *) blk
  end if
  if (command_argument_count() >= 3) then
     call get_command_argument(3, arg); read(arg, *) iters
  end if

  ! Contiguous groups, as in the C version
  color = rank / (nprocs / groups)
  call MPI_Comm_split(MPI_COMM_WORLD, color, rank, grp, ierr)
  call MPI_Comm_rank(grp, grank, ierr)
  call MPI_Comm_size(grp, gsize, ierr)

  allocate(a(blk * gsize), b(blk * gsize))
  a = rank
  local = rank
  global = 0

  do it = 1, iters
     a = a * 0.5d0 + 1.0d0                       ! local work
     call MPI_Alltoall(a, blk, MPI_DOUBLE_PRECISION, b, blk, MPI_DOUBLE_PRECISION, grp, ierr)
     call MPI_Allreduce(local, gsum, 1, MPI_DOUBLE_PRECISION, MPI_SUM, grp, ierr)
     call MPI_Bcast(b, blk, MPI_DOUBLE_PRECISION, 0, grp, ierr)
     if (grank == 0) then
        if (rank == 0) then
           do g = 1, groups - 1
              call MPI_Recv(b, blk, MPI_DOUBLE_PRECISION, MPI_ANY_SOURCE, 7, MPI_COMM_WORLD, st, ierr)
           end do
        else
           call MPI_Send(a, blk, MPI_DOUBLE_PRECISION, 0, 7, MPI_COMM_WORLD, ierr)
        end if
     end if
     call MPI_Allreduce(gsum, global, 1, MPI_DOUBLE_PRECISION, MPI_SUM, MPI_COMM_WORLD, ierr)
  end do

  if (rank == 0) print '(a,i0,a,i0,a,f0.1)', 'subcomm_test_f np=', nprocs, ' groups=', groups, ' global=', global
  call MPI_Comm_free(grp, ierr)
  call MPI_Finalize(ierr)
end program subcomm_test_f
