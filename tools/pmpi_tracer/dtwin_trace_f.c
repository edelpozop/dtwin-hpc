/**
 * dtwin_trace_f – Fortran (mpif.h / `use mpi`) entry points of the dtwin tracer.
 * -----------------------------------------------------------------------------
 * Open MPI's Fortran bindings call PMPI_* directly, so a C-only PMPI tracer
 * never sees the MPI calls of Fortran codes such as Quantum ESPRESSO. This file
 * defines the Fortran symbols (gfortran mangling: lower case + "_"), converts
 * Fortran handles to C, and forwards to the C wrappers in dtwin_trace.c, which
 * record the call and then invoke PMPI.
 *
 * The Fortran sentinels (MPI_IN_PLACE, MPI_BOTTOM, MPI_STATUS(ES)_IGNORE) are
 * addresses of common blocks; the names below are Open MPI's (declared weak so
 * that the file still links with other MPI implementations, where those
 * sentinels are simply not recognised). Tested with Open MPI 5.0 + gfortran.
 *
 * `use mpi_f08` is not covered (it uses different symbols).
 */
#include <mpi.h>
#include <stdlib.h>

extern int mpi_fortran_in_place_ __attribute__((weak));
extern int mpi_fortran_bottom_ __attribute__((weak));
extern int mpi_fortran_status_ignore_ __attribute__((weak));
extern int mpi_fortran_statuses_ignore_ __attribute__((weak));

static void* B(void* p)
{
    if (&mpi_fortran_in_place_ && p == (void*)&mpi_fortran_in_place_)
        return MPI_IN_PLACE;
    if (&mpi_fortran_bottom_ && p == (void*)&mpi_fortran_bottom_)
        return MPI_BOTTOM;
    return p;
}

static void put_status(MPI_Fint* f, MPI_Status* c)
{
    if (&mpi_fortran_status_ignore_ && f == (MPI_Fint*)&mpi_fortran_status_ignore_)
        return;
    MPI_Status_c2f(c, f);
}

static int statuses_ignored(MPI_Fint* f)
{
    return &mpi_fortran_statuses_ignore_ && f == (MPI_Fint*)&mpi_fortran_statuses_ignore_;
}

#define C(c) MPI_Comm_f2c(*(c))
#define T(t) MPI_Type_f2c(*(t))
#define O(o) MPI_Op_f2c(*(o))

/* ---- environment ---------------------------------------------------------- */
void mpi_init_(MPI_Fint* ierr) { *ierr = MPI_Init(NULL, NULL); }

void mpi_init_thread_(MPI_Fint* req, MPI_Fint* prov, MPI_Fint* ierr)
{
    int p;
    *ierr = MPI_Init_thread(NULL, NULL, *req, &p);
    *prov = p;
}

void mpi_finalize_(MPI_Fint* ierr) { *ierr = MPI_Finalize(); }

double mpi_wtime_(void) { return MPI_Wtime(); }

/* ---- communicators -------------------------------------------------------- */
void mpi_comm_split_(MPI_Fint* comm, MPI_Fint* color, MPI_Fint* key, MPI_Fint* out, MPI_Fint* ierr)
{
    MPI_Comm c;
    *ierr = MPI_Comm_split(C(comm), *color, *key, &c);
    *out  = MPI_Comm_c2f(c);
}

void mpi_comm_dup_(MPI_Fint* comm, MPI_Fint* out, MPI_Fint* ierr)
{
    MPI_Comm c;
    *ierr = MPI_Comm_dup(C(comm), &c);
    *out  = MPI_Comm_c2f(c);
}

void mpi_comm_create_(MPI_Fint* comm, MPI_Fint* group, MPI_Fint* out, MPI_Fint* ierr)
{
    MPI_Comm c;
    *ierr = MPI_Comm_create(C(comm), MPI_Group_f2c(*group), &c);
    *out  = MPI_Comm_c2f(c);
}

void mpi_cart_create_(MPI_Fint* comm, MPI_Fint* ndims, MPI_Fint* dims, MPI_Fint* periods, MPI_Fint* reorder,
                      MPI_Fint* out, MPI_Fint* ierr)
{
    int n = *ndims;
    int* d = malloc(n * sizeof(int));
    int* p = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) {
        d[i] = dims[i];
        p[i] = periods[i] != 0;   /* Fortran LOGICAL */
    }
    MPI_Comm c;
    *ierr = MPI_Cart_create(C(comm), n, d, p, *reorder != 0, &c);
    *out  = MPI_Comm_c2f(c);
    free(d);
    free(p);
}

void mpi_cart_sub_(MPI_Fint* comm, MPI_Fint* remain, MPI_Fint* out, MPI_Fint* ierr)
{
    int n;
    MPI_Cartdim_get(C(comm), &n);
    int* r = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++)
        r[i] = remain[i] != 0;
    MPI_Comm c;
    *ierr = MPI_Cart_sub(C(comm), r, &c);
    *out  = MPI_Comm_c2f(c);
    free(r);
}

/* ---- point-to-point --------------------------------------------------------- */
void mpi_send_(void* buf, MPI_Fint* count, MPI_Fint* dt, MPI_Fint* dst, MPI_Fint* tag, MPI_Fint* comm,
               MPI_Fint* ierr)
{
    *ierr = MPI_Send(B(buf), *count, T(dt), *dst, *tag, C(comm));
}

void mpi_recv_(void* buf, MPI_Fint* count, MPI_Fint* dt, MPI_Fint* src, MPI_Fint* tag, MPI_Fint* comm,
               MPI_Fint* status, MPI_Fint* ierr)
{
    MPI_Status s;
    *ierr = MPI_Recv(B(buf), *count, T(dt), *src, *tag, C(comm), &s);
    put_status(status, &s);
}

void mpi_isend_(void* buf, MPI_Fint* count, MPI_Fint* dt, MPI_Fint* dst, MPI_Fint* tag, MPI_Fint* comm,
                MPI_Fint* req, MPI_Fint* ierr)
{
    MPI_Request r;
    *ierr = MPI_Isend(B(buf), *count, T(dt), *dst, *tag, C(comm), &r);
    *req  = MPI_Request_c2f(r);
}

void mpi_irecv_(void* buf, MPI_Fint* count, MPI_Fint* dt, MPI_Fint* src, MPI_Fint* tag, MPI_Fint* comm,
                MPI_Fint* req, MPI_Fint* ierr)
{
    MPI_Request r;
    *ierr = MPI_Irecv(B(buf), *count, T(dt), *src, *tag, C(comm), &r);
    *req  = MPI_Request_c2f(r);
}

void mpi_wait_(MPI_Fint* req, MPI_Fint* status, MPI_Fint* ierr)
{
    MPI_Request r = MPI_Request_f2c(*req);
    MPI_Status s;
    *ierr = MPI_Wait(&r, &s);
    *req  = MPI_Request_c2f(r);
    put_status(status, &s);
}

void mpi_waitall_(MPI_Fint* n, MPI_Fint* reqs, MPI_Fint* statuses, MPI_Fint* ierr)
{
    MPI_Request* r = malloc(*n * sizeof *r);
    MPI_Status* s  = malloc(*n * sizeof *s);
    for (int i = 0; i < *n; i++)
        r[i] = MPI_Request_f2c(reqs[i]);
    *ierr = MPI_Waitall(*n, r, s);
    for (int i = 0; i < *n; i++) {
        reqs[i] = MPI_Request_c2f(r[i]);
        if (!statuses_ignored(statuses))
            MPI_Status_c2f(&s[i], statuses + i * MPI_F_STATUS_SIZE);
    }
    free(r);
    free(s);
}

void mpi_waitany_(MPI_Fint* n, MPI_Fint* reqs, MPI_Fint* index, MPI_Fint* status, MPI_Fint* ierr)
{
    MPI_Request* r = malloc(*n * sizeof *r);
    for (int i = 0; i < *n; i++)
        r[i] = MPI_Request_f2c(reqs[i]);
    MPI_Status s;
    int idx;
    *ierr = MPI_Waitany(*n, r, &idx, &s);
    for (int i = 0; i < *n; i++)
        reqs[i] = MPI_Request_c2f(r[i]);
    *index = idx == MPI_UNDEFINED ? MPI_UNDEFINED : idx + 1;   /* Fortran is 1-based */
    put_status(status, &s);
    free(r);
}

void mpi_test_(MPI_Fint* req, MPI_Fint* flag, MPI_Fint* status, MPI_Fint* ierr)
{
    MPI_Request r = MPI_Request_f2c(*req);
    MPI_Status s;
    int f;
    *ierr = MPI_Test(&r, &f, &s);
    *req  = MPI_Request_c2f(r);
    *flag = f;
    if (f)
        put_status(status, &s);
}

void mpi_sendrecv_(void* sbuf, MPI_Fint* scount, MPI_Fint* sdt, MPI_Fint* dst, MPI_Fint* stag, void* rbuf,
                   MPI_Fint* rcount, MPI_Fint* rdt, MPI_Fint* src, MPI_Fint* rtag, MPI_Fint* comm, MPI_Fint* status,
                   MPI_Fint* ierr)
{
    MPI_Status s;
    *ierr = MPI_Sendrecv(B(sbuf), *scount, T(sdt), *dst, *stag, B(rbuf), *rcount, T(rdt), *src, *rtag, C(comm), &s);
    put_status(status, &s);
}

/* ---- collectives ------------------------------------------------------------ */
void mpi_barrier_(MPI_Fint* comm, MPI_Fint* ierr) { *ierr = MPI_Barrier(C(comm)); }

void mpi_bcast_(void* buf, MPI_Fint* count, MPI_Fint* dt, MPI_Fint* root, MPI_Fint* comm, MPI_Fint* ierr)
{
    *ierr = MPI_Bcast(B(buf), *count, T(dt), *root, C(comm));
}

void mpi_reduce_(void* s, void* r, MPI_Fint* count, MPI_Fint* dt, MPI_Fint* op, MPI_Fint* root, MPI_Fint* comm,
                 MPI_Fint* ierr)
{
    *ierr = MPI_Reduce(B(s), B(r), *count, T(dt), O(op), *root, C(comm));
}

void mpi_allreduce_(void* s, void* r, MPI_Fint* count, MPI_Fint* dt, MPI_Fint* op, MPI_Fint* comm, MPI_Fint* ierr)
{
    *ierr = MPI_Allreduce(B(s), B(r), *count, T(dt), O(op), C(comm));
}

void mpi_alltoall_(void* s, MPI_Fint* sc, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rdt, MPI_Fint* comm,
                   MPI_Fint* ierr)
{
    *ierr = MPI_Alltoall(B(s), *sc, T(sdt), B(r), *rc, T(rdt), C(comm));
}

void mpi_alltoallv_(void* s, MPI_Fint* sc, MPI_Fint* sd, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rd,
                    MPI_Fint* rdt, MPI_Fint* comm, MPI_Fint* ierr)
{
    /* MPI_Fint is int with Open MPI/gfortran defaults, so the arrays are passed as is */
    *ierr = MPI_Alltoallv(B(s), sc, sd, T(sdt), B(r), rc, rd, T(rdt), C(comm));
}

void mpi_allgather_(void* s, MPI_Fint* sc, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rdt, MPI_Fint* comm,
                    MPI_Fint* ierr)
{
    *ierr = MPI_Allgather(B(s), *sc, T(sdt), B(r), *rc, T(rdt), C(comm));
}

void mpi_allgatherv_(void* s, MPI_Fint* sc, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rd, MPI_Fint* rdt,
                     MPI_Fint* comm, MPI_Fint* ierr)
{
    *ierr = MPI_Allgatherv(B(s), *sc, T(sdt), B(r), rc, rd, T(rdt), C(comm));
}

void mpi_gather_(void* s, MPI_Fint* sc, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rdt, MPI_Fint* root,
                 MPI_Fint* comm, MPI_Fint* ierr)
{
    *ierr = MPI_Gather(B(s), *sc, T(sdt), B(r), *rc, T(rdt), *root, C(comm));
}

void mpi_gatherv_(void* s, MPI_Fint* sc, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rd, MPI_Fint* rdt,
                  MPI_Fint* root, MPI_Fint* comm, MPI_Fint* ierr)
{
    *ierr = MPI_Gatherv(B(s), *sc, T(sdt), B(r), rc, rd, T(rdt), *root, C(comm));
}

void mpi_scatter_(void* s, MPI_Fint* sc, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rdt, MPI_Fint* root,
                  MPI_Fint* comm, MPI_Fint* ierr)
{
    *ierr = MPI_Scatter(B(s), *sc, T(sdt), B(r), *rc, T(rdt), *root, C(comm));
}

void mpi_scatterv_(void* s, MPI_Fint* sc, MPI_Fint* sd, MPI_Fint* sdt, void* r, MPI_Fint* rc, MPI_Fint* rdt,
                   MPI_Fint* root, MPI_Fint* comm, MPI_Fint* ierr)
{
    *ierr = MPI_Scatterv(B(s), sc, sd, T(sdt), B(r), *rc, T(rdt), *root, C(comm));
}
