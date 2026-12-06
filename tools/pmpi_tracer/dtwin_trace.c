/**
 * dtwin_trace – PMPI tracer that writes SimGrid time-independent (TI) traces.
 * ---------------------------------------------------------------------------
 * Route B of the workload-profiling phase: run the real application with a
 * native MPI (e.g. Open MPI on a cluster), intercept MPI calls through the
 * standard PMPI profiling interface, and write one TI trace file per rank that
 * smpirun -replay can consume.
 *
 * What it solves compared with `smpirun -trace-ti`:
 *   - Collectives on sub-communicators (QE pools, GROMACS PME ranks...) are
 *     expanded into point-to-point messages between WORLD ranks using standard
 *     algorithms, because the TI format has no communicator field and the
 *     SimGrid replay runs every collective on MPI_COMM_WORLD.
 *   - Point-to-point calls on sub-communicators are translated to WORLD ranks,
 *     and their tags are made unique per communicator.
 *   - Receives with MPI_ANY_SOURCE / MPI_ANY_TAG are patched with the actual
 *     source and tag once they complete.
 *   - Every non-blocking request is closed with an exact "wait src dst tag".
 *
 * Collectives on MPI_COMM_WORLD are written as native TI collectives, so the
 * replay uses SMPI's own collective algorithms for them.
 *
 * Environment variables:
 *   DTWIN_TRACE_DIR   output directory (default: dtwin_trace)
 *   DTWIN_HOST_SPEED  flop/s used to turn measured compute time into flops
 *                     (default 1e9). Use the same value as smpi/host-speed to
 *                     compare with SMPI captures.
 *   DTWIN_POLL        "keep" (default) or "drop": do not record as computation
 *                     the time after a failed MPI_Test* (busy-wait polling).
 *   DTWIN_CLOCK       "wall" (default: right for OpenMP/hybrid ranks) or
 *                     "cpu" (per-thread CPU time, as SMPI measures it).
 *   DTWIN_COMPACT     "1": do not expand collectives on sub-communicators (nor the
 *                     v-variants) into point-to-point lines; write one compact line
 *                     per call instead ("x_bcast", "x_alltoall", ...), plus one
 *                     "x_comm <id> <n> <world ranks>" line the first time a
 *                     communicator is used. tools/dtwin_replay expands them at replay
 *                     time with the same algorithms, and dtwin.traces.expand_compact
 *                     rewrites such a trace into the plain form. Needed for codes
 *                     like QE, whose expanded traces reach hundreds of GB at scale.
 *   DTWIN_STATS       "1": also write the real time spent in each MPI function and
 *                     between calls to <dir>/mpistats/rank-N.txt ("only": these
 *                     statistics without the trace).
 *
 * Output: <dir>/rank-<r>.txt and <dir>/trace.idx (absolute paths, one per rank).
 *
 * Requests that are already complete when MPI_Isend / MPI_Irecv / MPI_Start return
 * (Open MPI + UCX returns a shared, completed request for small eager sends, so the
 * same handle shows up for many live requests) are resolved right away (source and
 * size of receives), but their "wait" line is written when the application waits for,
 * tests or frees the handle (oldest first per handle), as for any other request: a wait
 * at creation would encode a timing accident of the traced run and can deadlock the
 * replay. Persistent requests (MPI_Send_init / MPI_Recv_init + MPI_Start*) are
 * written as one isend / irecv per start. A request freed with MPI_Request_free gets
 * its wait when it is freed.
 *
 * Limitations: C bindings only (Fortran codes need the Fortran symbols too);
 * no one-sided communication; MPI_Test* that do not complete are
 * not recorded; collectives not listed below are not traced (a warning lists
 * how many unsupported communicators were seen).
 *
 * Build: link this file with the application (or as an LD_PRELOAD library).
 * Inside SMPI, compile it together with the application using smpicc.
 */
#define _GNU_SOURCE
#include <mpi.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define BYTE_TYPE 6                 /* SMPI datatype id of MPI_BYTE: sizes are in bytes */
#define USER_TAG_STRIDE 100000      /* tag' = comm_id * stride + tag on sub-communicators */
#define COLL_TAG_BASE (1 << 29)     /* tags of expanded collectives start here */
#define RING_THRESHOLD 65536        /* allreduce on sub-comms: ring above, tree below */

/* ------------------------------------------------------------------------- */
/* Line buffer: lines are kept in memory so that receives can be patched      */
/* ------------------------------------------------------------------------- */
static char** lines;
static size_t nlines, caplines;

/* Append an already allocated line (for lines longer than emit's buffer) */
static size_t emit_owned(char* line)
{
    if (nlines == caplines) {
        caplines = caplines ? 2 * caplines : 4096;
        lines    = realloc(lines, caplines * sizeof *lines);
    }
    lines[nlines] = line;
    return nlines++;
}

static size_t emit(const char* fmt, ...)
{
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (nlines == caplines) {
        caplines = caplines ? 2 * caplines : 4096;
        lines    = realloc(lines, caplines * sizeof *lines);
    }
    lines[nlines] = strdup(tmp);
    return nlines++;
}

static void patch(size_t idx, const char* fmt, ...)
{
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    free(lines[idx]);
    lines[idx] = strdup(tmp);
}

/* ------------------------------------------------------------------------- */
/* Compute time between MPI calls                                             */
/* ------------------------------------------------------------------------- */
static int me = -1, wsize;
static double speed = 1e9;
static double last_exit;
static int tracing;

/* Real (host) time. The raw syscall is used because SMPI's smpi_helpers.h
 * redefines clock_gettime() to return *simulated* time, which would make the
 * tracer measure the wrong thing when it is tested inside SMPI. */
static clockid_t clk = CLOCK_MONOTONIC;   /* DTWIN_CLOCK=cpu -> per-thread CPU time */

static double now(void)
{
    struct timespec ts;
    syscall(SYS_clock_gettime, clk, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* Busy-wait loops (MPI_Test* polling until a message arrives) would otherwise be
 * recorded as computation, freezing the wait time of the traced run into the
 * trace. With DTWIN_POLL=drop, the time after a failed test is not recorded. */
static int polling, drop_poll;

/* DTWIN_STATS=1: also add up the real time spent in each MPI function and between
 * calls, written to <dir>/mpistats/rank-N.txt at MPI_Finalize ("only": write these
 * statistics but not the trace). It shows where the run time goes when the replay
 * misses it. */
static int stats, stats_only;
static const char* cur_fn;      /* MPI function being executed (NULL outside) */
static double t_enter, t_compute;
typedef struct { const char* fn; long n; double t; } fnstat;
static fnstat fstats[128];
static int nfstats;

static void enter_(const char* fn)
{
    if (!tracing) {
        cur_fn = NULL;
        return;
    }
    double t = now(), dt = t - last_exit;
    if (dt > 0 && !(polling && drop_poll))
        emit("%d compute %.6g", me, dt * speed);
    polling = 0;
    if (stats) {
        if (dt > 0)
            t_compute += dt;
        cur_fn  = fn;
        t_enter = t;
    }
}
#define enter() enter_(__func__)

static void leave(void)
{
    last_exit = now();
    if (!cur_fn)
        return;
    int i = 0;
    while (i < nfstats && fstats[i].fn != cur_fn)
        i++;
    if (i == nfstats && nfstats < 128)
        fstats[nfstats++].fn = cur_fn;
    if (i < 128) {
        fstats[i].n++;
        fstats[i].t += last_exit - t_enter;
    }
    cur_fn = NULL;
}

/* ------------------------------------------------------------------------- */
/* Communicator info, cached as an MPI attribute                              */
/* ------------------------------------------------------------------------- */
typedef struct {
    int id;        /* identifier agreed by all members (0 = MPI_COMM_WORLD) */
    int n;         /* communicator size */
    int* w;        /* w[i] = WORLD rank of local rank i */
    int seq;       /* collective counter (same on every member) */
    int worldlike; /* same ranks in the same order as MPI_COMM_WORLD (e.g. a dup) */
    int announced; /* compact mode: "x_comm" line already written by this rank */
} cinfo;

static int keyval = MPI_KEYVAL_INVALID;
static cinfo world;
static int comm_counter;    /* local counter used to agree on new ids */
static int unknown_comms;   /* communicators created by calls we do not intercept */

static int del_fn(MPI_Comm c, int k, void* v, void* extra)
{
    (void)c; (void)k; (void)extra;
    cinfo* ci = v;
    free(ci->w);
    free(ci);
    return MPI_SUCCESS;
}

static cinfo* build(MPI_Comm c, int id)
{
    cinfo* ci = calloc(1, sizeof *ci);
    MPI_Group g, wg;
    PMPI_Comm_size(c, &ci->n);
    PMPI_Comm_group(c, &g);
    PMPI_Comm_group(MPI_COMM_WORLD, &wg);
    int* loc = malloc(ci->n * sizeof(int));
    ci->w    = malloc(ci->n * sizeof(int));
    for (int i = 0; i < ci->n; i++)
        loc[i] = i;
    PMPI_Group_translate_ranks(g, ci->n, loc, wg, ci->w);
    PMPI_Group_free(&g);
    PMPI_Group_free(&wg);
    free(loc);
    ci->id        = id;
    ci->worldlike = ci->n == wsize;
    for (int i = 0; ci->worldlike && i < ci->n; i++)
        ci->worldlike = ci->w[i] == i;
    return ci;
}

/* Called right after any communicator-creating call (collective on newcomm). */
static void register_comm(MPI_Comm nc)
{
    if (nc == MPI_COMM_NULL)
        return;
    int mine = ++comm_counter, agreed;
    PMPI_Allreduce(&mine, &agreed, 1, MPI_INT, MPI_MAX, nc);
    comm_counter = agreed;
    PMPI_Comm_set_attr(nc, keyval, build(nc, agreed));
}

static cinfo* info(MPI_Comm c)
{
    if (c == MPI_COMM_WORLD)
        return &world;
    void* v;
    int flag;
    PMPI_Comm_get_attr(c, keyval, &v, &flag);
    if (flag)
        return v;
    /* Unknown communicator: map ranks, but its id is not agreed (tags may clash) */
    unknown_comms++;
    cinfo* ci = build(c, 9000 + unknown_comms);
    PMPI_Comm_set_attr(c, keyval, ci);
    return ci;
}

static int utag(const cinfo* ci, int tag) { return ci->id == 0 ? tag : ci->id * USER_TAG_STRIDE + tag; }

/* Collectives on WORLD or on a copy of it (libraries such as hypre dup
 * MPI_COMM_WORLD) are written as native TI collectives; the rest are expanded. */
static int native(const cinfo* ci) { return ci->id == 0 || ci->worldlike; }

static int ctag(cinfo* ci) { return COLL_TAG_BASE + (ci->id % 512) * 1000000 + (ci->seq++ % 1000000); }

/* ------------------------------------------------------------------------- */
/* Compact mode (DTWIN_COMPACT=1): one line per collective on a sub-comm      */
/* ------------------------------------------------------------------------- */
static int compact;

/* Variable-length lines: open_memstream buffer, emitted with xend() */
static FILE* xbeg(char** buf, size_t* len) { return open_memstream(buf, len); }
static void xend(FILE* f, char** buf)
{
    fclose(f);
    emit_owned(*buf);
}

/* Members of a communicator (WORLD ranks, in local rank order), once per rank */
static void announce(cinfo* ci)
{
    if (ci->announced || ci->id == 0)
        return;
    char* buf;
    size_t len;
    FILE* f = xbeg(&buf, &len);
    fprintf(f, "%d x_comm %d %d", me, ci->id, ci->n);
    for (int i = 0; i < ci->n; i++)
        fprintf(f, " %d", ci->w[i]);
    xend(f, &buf);
    ci->announced = 1;
}

/* "<me> x_<op> <comm> <tag> <args...>" followed by up to two vectors of n longs */
static void xline(cinfo* ci, const char* op, int tag, const char* args, const long* v1, const long* v2)
{
    announce(ci);
    char* buf;
    size_t len;
    FILE* f = xbeg(&buf, &len);
    fprintf(f, "%d x_%s %d %d%s%s", me, op, ci->id, tag, *args ? " " : "", args);
    for (int k = 0; v1 && k < ci->n; k++)
        fprintf(f, " %ld", v1[k]);
    for (int k = 0; v2 && k < ci->n; k++)
        fprintf(f, " %ld", v2[k]);
    xend(f, &buf);
}

static long bytes_of(int count, MPI_Datatype dt)
{
    int s;
    PMPI_Type_size(dt, &s);
    return (long)count * s;
}

/* Bytes actually received (status count), falling back to the posted size */
static long recv_bytes_st(const MPI_Status* st, long posted)
{
    int n;
    if (PMPI_Get_count(st, MPI_BYTE, &n) == MPI_SUCCESS && n != MPI_UNDEFINED && n >= 0)
        return n;
    return posted;
}

static long recv_bytes(const MPI_Status* st, int count, MPI_Datatype dt)
{
    return recv_bytes_st(st, bytes_of(count, dt));
}

/* ------------------------------------------------------------------------- */
/* Request tracking                                                           */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint64_t key;
    int used, is_recv;
    int wild;         /* receive posted with MPI_ANY_SOURCE / MPI_ANY_TAG */
    int null;         /* MPI_PROC_NULL peer: nothing is recorded */
    size_t line;      /* irecv line to patch */
    long bytes;
    int peer, tag;    /* WORLD peer and translated tag (sends) */
    cinfo* ci;
} rinfo;

static rinfo* reqs;
static int nreqs, capreqs;

static uint64_t rkey(MPI_Request r)
{
    uint64_t k = 0;
    memcpy(&k, &r, sizeof r < sizeof k ? sizeof r : sizeof k);
    return k;
}

static void drop_line(size_t idx)
{
    free(lines[idx]);
    lines[idx] = NULL;   /* skipped when the trace is written */
}

static int stale_requests;

static void track(MPI_Request r, rinfo ri)
{
    ri.key  = rkey(r);
    ri.used = 1;
    /* MPI may reuse the handle of a request we never saw complete (freed,
     * cancelled...). The old entry is stale: forget it, and drop its receive
     * line if its source was never resolved. */
    for (int i = 0; i < nreqs; i++)
        if (reqs[i].used && reqs[i].key == ri.key) {
            if (reqs[i].is_recv && reqs[i].wild)
                drop_line(reqs[i].line);
            reqs[i].used = 0;
            stale_requests++;
        }
    for (int i = 0; i < nreqs; i++)
        if (!reqs[i].used) {
            reqs[i] = ri;
            return;
        }
    if (nreqs == capreqs) {
        capreqs = capreqs ? 2 * capreqs : 64;
        reqs    = realloc(reqs, capreqs * sizeof *reqs);
    }
    reqs[nreqs++] = ri;
}

static rinfo* find(uint64_t key)
{
    for (int i = 0; i < nreqs; i++)
        if (reqs[i].used && reqs[i].key == key)
            return &reqs[i];
    return NULL;
}

/* Requests MPI completed on creation (UCX finishes small eager sends, and sends or
 * receives whose peer was already there, inside MPI_Isend/MPI_Irecv). Their wait line
 * is kept here and written when the application really waits for (or tests, or
 * frees) the handle, not at creation: writing it at creation turns a timing accident
 * of the traced run into a synchronization, and a replay with other timings can
 * deadlock on it (e.g. a 67 KB isend that SMPI sends by rendezvous). UCX may return
 * the same handle for many completed requests, so entries are taken oldest first. */
typedef struct {
    uint64_t key, seq;
    char txt[64];
} dinfo;
static dinfo* dreqs;
static int ndreqs, capdreqs;
static uint64_t dseq;

static void defer(uint64_t key, const char* txt)
{
    if (ndreqs == capdreqs) {
        capdreqs = capdreqs ? 2 * capdreqs : 64;
        dreqs    = realloc(dreqs, capdreqs * sizeof *dreqs);
    }
    dinfo* d = &dreqs[ndreqs++];
    d->key   = key;
    d->seq   = dseq++;
    snprintf(d->txt, sizeof d->txt, "%s", txt);
}

/* Write the wait of the oldest deferred request with handle `key`, if any */
static int undefer(uint64_t key)
{
    int best = -1;
    for (int i = 0; i < ndreqs; i++)
        if (dreqs[i].key == key && (best < 0 || dreqs[i].seq < dreqs[best].seq))
            best = i;
    if (best < 0)
        return 0;
    emit("%s", dreqs[best].txt);
    dreqs[best] = dreqs[--ndreqs];
    return 1;
}

/* Request with key `key` completed with status `st`: patch and write the wait */
static void complete(uint64_t key, const MPI_Status* st)
{
    rinfo* ri = find(key);
    if (!ri) {
        undefer(key);
        return;
    }
    int cancelled = 0;
    PMPI_Test_cancelled(st, &cancelled);
    if (ri->null || cancelled) {        /* nothing was transferred */
        if (!ri->null)
            drop_line(ri->line);
    } else if (ri->is_recv) {
        int src = ri->ci->w[st->MPI_SOURCE];
        int tag = utag(ri->ci, st->MPI_TAG);
        patch(ri->line, "%d irecv %d %d %ld %d", me, src, tag, recv_bytes_st(st, ri->bytes), BYTE_TYPE);
        emit("%d wait %d %d %d", me, src, me, tag);
    } else {
        emit("%d wait %d %d %d", me, me, ri->peer, ri->tag);
    }
    ri->used = 0;
}

/* Track a new request, or (if MPI already completed it) resolve it at once and
 * defer its wait until the application waits for it */
static int immediate_closed;

static void track_or_close(MPI_Request r, rinfo ri)
{
    if (!ri.null && r != MPI_REQUEST_NULL) {
        int flag = 0;
        MPI_Status st;
        if (PMPI_Request_get_status(r, &flag, &st) == MPI_SUCCESS && flag) {
            int cancelled = 0;
            PMPI_Test_cancelled(&st, &cancelled);
            char txt[64];
            if (cancelled) {
                drop_line(ri.line);
            } else if (ri.is_recv) {
                int src = ri.ci->w[st.MPI_SOURCE];
                int tag = utag(ri.ci, st.MPI_TAG);
                patch(ri.line, "%d irecv %d %d %ld %d", me, src, tag, recv_bytes_st(&st, ri.bytes), BYTE_TYPE);
                snprintf(txt, sizeof txt, "%d wait %d %d %d", me, src, me, tag);
                defer(rkey(r), txt);
            } else {
                snprintf(txt, sizeof txt, "%d wait %d %d %d", me, me, ri.peer, ri.tag);
                defer(rkey(r), txt);
            }
            immediate_closed++;
            return;
        }
    }
    track(r, ri);
}

/* ------------------------------------------------------------------------- */
/* Persistent requests: parameters kept per handle, one isend/irecv per start */
/* ------------------------------------------------------------------------- */
typedef struct {
    uint64_t key;
    int used, is_recv, peer, tag;   /* communicator-local peer and user tag */
    long bytes;
    cinfo* ci;
} pinfo;
static pinfo* preqs;
static int npreqs, cappreqs;

static pinfo* pfind(uint64_t key)
{
    for (int i = 0; i < npreqs; i++)
        if (preqs[i].used && preqs[i].key == key)
            return &preqs[i];
    return NULL;
}

static void padd(MPI_Request r, pinfo pi)
{
    pi.key  = rkey(r);
    pi.used = 1;
    pinfo* old = pfind(pi.key);
    if (old)
        old->used = 0;
    for (int i = 0; i < npreqs; i++)
        if (!preqs[i].used) {
            preqs[i] = pi;
            return;
        }
    if (npreqs == cappreqs) {
        cappreqs = cappreqs ? 2 * cappreqs : 64;
        preqs    = realloc(preqs, cappreqs * sizeof *preqs);
    }
    preqs[npreqs++] = pi;
}

/* ------------------------------------------------------------------------- */
/* Virtual point-to-point used to expand collectives on sub-communicators    */
/* ------------------------------------------------------------------------- */
typedef struct { int peer, tag, recv; } vreq;
static vreq pend[4096];
static int npend;

static void v_isend(int peer_w, int tag, long b)
{
    emit("%d isend %d %d %ld %d", me, peer_w, tag, b, BYTE_TYPE);
    pend[npend++] = (vreq){peer_w, tag, 0};
}

static void v_irecv(int peer_w, int tag, long b)
{
    emit("%d irecv %d %d %ld %d", me, peer_w, tag, b, BYTE_TYPE);
    pend[npend++] = (vreq){peer_w, tag, 1};
}

static void v_waitall(void)
{
    for (int i = 0; i < npend; i++)
        if (pend[i].recv)
            emit("%d wait %d %d %d", me, pend[i].peer, me, pend[i].tag);
        else
            emit("%d wait %d %d %d", me, me, pend[i].peer, pend[i].tag);
    npend = 0;
}

static int expanded_colls;

/* Binomial-tree broadcast from local root (MPICH algorithm) */
static void x_bcast(cinfo* ci, int r, int root, long b, int tag)
{
    int n = ci->n, vr = (r - root + n) % n, mask = 1;
    while (mask < n) {
        if (vr & mask) {
            v_irecv(ci->w[(vr - mask + root) % n], tag, b);
            v_waitall();
            break;
        }
        mask <<= 1;
    }
    mask >>= 1;
    while (mask > 0) {
        if (vr + mask < n)
            v_isend(ci->w[(vr + mask + root) % n], tag, b);
        mask >>= 1;
    }
    v_waitall();
}

/* Binomial-tree reduce to local root */
static void x_reduce(cinfo* ci, int r, int root, long b, int tag)
{
    int n = ci->n, vr = (r - root + n) % n;
    for (int mask = 1; mask < n; mask <<= 1) {
        if (vr & mask) {
            v_isend(ci->w[(vr - mask + root) % n], tag, b);
            v_waitall();
            return;
        }
        if (vr + mask < n) {
            v_irecv(ci->w[(vr + mask + root) % n], tag, b);
            v_waitall();
        }
    }
}

/* Ring: n-1 steps sending `b` bytes to the right neighbour */
static void x_ring(cinfo* ci, int r, long b, int steps, int tag)
{
    int n = ci->n;
    for (int k = 0; k < steps; k++) {
        v_irecv(ci->w[(r - 1 + n) % n], tag, b);
        v_isend(ci->w[(r + 1) % n], tag, b);
        v_waitall();
    }
}

static void x_allreduce(cinfo* ci, int r, long b, int tag)
{
    if (ci->n == 1)
        return;
    if (b >= RING_THRESHOLD) {           /* ring reduce-scatter + ring allgather */
        long chunk = (b + ci->n - 1) / ci->n;
        x_ring(ci, r, chunk, 2 * (ci->n - 1), tag);
    } else {                             /* binomial reduce + binomial bcast */
        x_reduce(ci, r, 0, b, tag);
        x_bcast(ci, r, 0, b, tag);
    }
}

/* Pairwise exchange; sb(k)/rb(k) give the bytes for peer offset k */
static void x_pairwise(cinfo* ci, int r, const long* sb, const long* rb, int tag)
{
    int n = ci->n;
    for (int k = 1; k < n; k++) {
        int dst = (r + k) % n, src = (r - k + n) % n;
        v_irecv(ci->w[src], tag, rb[src]);
        v_isend(ci->w[dst], tag, sb[dst]);
        v_waitall();
    }
}

/* ------------------------------------------------------------------------- */
/* Initialization and finalization                                            */
/* ------------------------------------------------------------------------- */
static void start(void)
{
    PMPI_Comm_rank(MPI_COMM_WORLD, &me);
    PMPI_Comm_size(MPI_COMM_WORLD, &wsize);
    const char* s = getenv("DTWIN_HOST_SPEED");
    if (s)
        speed = atof(s);
    s = getenv("DTWIN_POLL");
    drop_poll = s && strcmp(s, "drop") == 0;
    s = getenv("DTWIN_CLOCK");
    if (s && strcmp(s, "cpu") == 0)
        clk = CLOCK_THREAD_CPUTIME_ID;
    s          = getenv("DTWIN_STATS");
    stats      = s && (strcmp(s, "1") == 0 || strcmp(s, "only") == 0);
    stats_only = s && strcmp(s, "only") == 0;
    s       = getenv("DTWIN_COMPACT");
    compact = s && strcmp(s, "1") == 0;
    PMPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, del_fn, &keyval, NULL);
    world.id = 0;
    world.n  = wsize;
    world.w  = malloc(wsize * sizeof(int));
    for (int i = 0; i < wsize; i++)
        world.w[i] = i;
    emit("%d init", me);
    tracing = 1;
    leave();
}

int MPI_Init(int* argc, char*** argv)
{
    int ret = PMPI_Init(argc, argv);
    start();
    return ret;
}

int MPI_Init_thread(int* argc, char*** argv, int required, int* provided)
{
    int ret = PMPI_Init_thread(argc, argv, required, provided);
    start();
    return ret;
}

/* mkdir -p: create every missing component of the output directory */
static void mkdir_p(const char* dir)
{
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char* c = tmp + 1; *c; c++)
        if (*c == '/') {
            *c = 0;
            mkdir(tmp, 0755);
            *c = '/';
        }
    mkdir(tmp, 0755);
}

int MPI_Finalize(void)
{
    enter();
    /* completed requests the application never waited for: close them before the end */
    while (ndreqs > 0)
        undefer(dreqs[0].key);
    emit("%d finalize", me);
    tracing = 0;
    /* Receives never completed (cancelled or abandoned): a wildcard one cannot be
     * replayed, so it is removed; one with a known source is kept. */
    int abandoned = 0;
    for (int i = 0; i < nreqs; i++)
        if (reqs[i].used && reqs[i].is_recv && !reqs[i].null && reqs[i].wild) {
            drop_line(reqs[i].line);
            abandoned++;
        }
    const char* dir = getenv("DTWIN_TRACE_DIR");
    if (!dir)
        dir = "dtwin_trace";
    mkdir_p(dir);
    char path[PATH_MAX], absdir[PATH_MAX];
    snprintf(path, sizeof path, "%s/rank-%d.txt", dir, me);
    FILE* f = stats_only ? NULL : fopen(path, "w");
    if (!f) {
        if (!stats_only)
            fprintf(stderr, "dtwin_trace: cannot write %s: %s\n", path, strerror(errno));
    } else {
        for (size_t i = 0; i < nlines; i++)
            if (lines[i])
                fprintf(f, "%s\n", lines[i]);
        fclose(f);
    }
    if (stats) {
        char sdir[PATH_MAX];
        snprintf(sdir, sizeof sdir, "%s/mpistats", dir);
        mkdir_p(sdir);
        snprintf(path, sizeof path, "%s/rank-%d.txt", sdir, me);
        FILE* g = fopen(path, "w");
        if (g) {
            fprintf(g, "compute 0 %.6f\n", t_compute);
            for (int i = 0; i < nfstats; i++)
                fprintf(g, "%s %ld %.6f\n", fstats[i].fn, fstats[i].n, fstats[i].t);
            fclose(g);
        }
    }
    int unk = 0, exp = 0, aband = 0, stale = 0;
    PMPI_Reduce(&unknown_comms, &unk, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    PMPI_Reduce(&expanded_colls, &exp, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    PMPI_Reduce(&abandoned, &aband, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    PMPI_Reduce(&stale_requests, &stale, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    int imm = 0;
    PMPI_Reduce(&immediate_closed, &imm, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (me == 0) {
        if (!realpath(dir, absdir))
            snprintf(absdir, sizeof absdir, "%s", dir);
        snprintf(path, sizeof path, "%s/trace.idx", dir);
        FILE* idx = stats_only ? NULL : fopen(path, "w");
        for (int r = 0; idx && r < wsize; r++)
            fprintf(idx, "%s/rank-%d.txt\n", absdir, r);
        if (idx)
            fclose(idx);
        fprintf(stderr, "dtwin_trace: %d ranks traced into %s (%d collective calls expanded to p2p", wsize, absdir, exp);
        if (aband || stale || imm)
            fprintf(stderr, ", %d abandoned wildcard receives, %d reused request handles dropped and %d requests complete on creation", aband, stale, imm);
        if (unk)
            fprintf(stderr, ", WARNING: %d unregistered communicators, tags may clash", unk);
        fprintf(stderr, ")\n");
    }
    return PMPI_Finalize();
}

/* MPI_Wtime is a measurement boundary: inside SMPI it yields to other simulated
 * ranks, so the compute interval must be closed before and reopened after it. */
double MPI_Wtime(void)
{
    enter();
    double t = PMPI_Wtime();
    leave();
    return t;
}

#ifdef SMPI_H
/* Only when the tracer is tested inside SMPI: the application's gettimeofday()
 * and clock_gettime() are redirected to SMPI helpers that may yield to other
 * simulated ranks, exactly like MPI_Wtime. They are measurement boundaries too.
 * (Natively these calls do not yield and are not intercepted.) */
#include <dlfcn.h>
#include <sys/time.h>

int smpi_gettimeofday(struct timeval* tv, struct timezone* tz)
{
    static int (*real)(struct timeval*, struct timezone*);
    if (!real)
        real = (int (*)(struct timeval*, struct timezone*))dlsym(RTLD_NEXT, "smpi_gettimeofday");
    enter();
    int r = real(tv, tz);
    leave();
    return r;
}

int smpi_clock_gettime(clockid_t id, struct timespec* tp)
{
    static int (*real)(clockid_t, struct timespec*);
    if (!real)
        real = (int (*)(clockid_t, struct timespec*))dlsym(RTLD_NEXT, "smpi_clock_gettime");
    enter();
    int r = real(id, tp);
    leave();
    return r;
}
#endif

/* ------------------------------------------------------------------------- */
/* Communicator creation                                                      */
/* ------------------------------------------------------------------------- */
int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm* out)
{
    enter();
    int ret = PMPI_Comm_split(comm, color, key, out);
    register_comm(*out);
    leave();
    return ret;
}

int MPI_Comm_dup(MPI_Comm comm, MPI_Comm* out)
{
    enter();
    int ret = PMPI_Comm_dup(comm, out);
    register_comm(*out);
    leave();
    return ret;
}

int MPI_Comm_create(MPI_Comm comm, MPI_Group group, MPI_Comm* out)
{
    enter();
    int ret = PMPI_Comm_create(comm, group, out);
    register_comm(*out);
    leave();
    return ret;
}

int MPI_Cart_create(MPI_Comm comm, int ndims, const int* dims, const int* periods, int reorder, MPI_Comm* out)
{
    enter();
    int ret = PMPI_Cart_create(comm, ndims, dims, periods, reorder, out);
    register_comm(*out);
    leave();
    return ret;
}

int MPI_Cart_sub(MPI_Comm comm, const int* remain_dims, MPI_Comm* out)
{
    enter();
    int ret = PMPI_Cart_sub(comm, remain_dims, out);
    register_comm(*out);
    leave();
    return ret;
}

/* ------------------------------------------------------------------------- */
/* Point-to-point                                                             */
/* ------------------------------------------------------------------------- */
int MPI_Send(const void* buf, int count, MPI_Datatype dt, int dst, int tag, MPI_Comm comm)
{
    enter();
    cinfo* ci = info(comm);
    if (dst != MPI_PROC_NULL)
        emit("%d send %d %d %ld %d", me, ci->w[dst], utag(ci, tag), bytes_of(count, dt), BYTE_TYPE);
    int ret = PMPI_Send(buf, count, dt, dst, tag, comm);
    leave();
    return ret;
}

int MPI_Recv(void* buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Status* status)
{
    enter();
    MPI_Status st;
    int ret   = PMPI_Recv(buf, count, dt, src, tag, comm, &st);
    cinfo* ci = info(comm);
    if (st.MPI_SOURCE != MPI_PROC_NULL)
        emit("%d recv %d %d %ld %d", me, ci->w[st.MPI_SOURCE], utag(ci, st.MPI_TAG), recv_bytes(&st, count, dt),
             BYTE_TYPE);
    if (status != MPI_STATUS_IGNORE)
        *status = st;
    leave();
    return ret;
}

int MPI_Isend(const void* buf, int count, MPI_Datatype dt, int dst, int tag, MPI_Comm comm, MPI_Request* req)
{
    enter();
    cinfo* ci = info(comm);
    rinfo ri  = {0};
    ri.tag    = utag(ci, tag);
    ri.null   = dst == MPI_PROC_NULL;
    ri.peer   = ri.null ? -1 : ci->w[dst];
    ri.bytes  = bytes_of(count, dt);
    ri.ci     = ci;
    if (!ri.null)
        ri.line = emit("%d isend %d %d %ld %d", me, ri.peer, ri.tag, ri.bytes, BYTE_TYPE);
    int ret = PMPI_Isend(buf, count, dt, dst, tag, comm, req);
    track_or_close(*req, ri);
    leave();
    return ret;
}

int MPI_Irecv(void* buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Request* req)
{
    enter();
    cinfo* ci  = info(comm);
    rinfo ri   = {0};
    ri.is_recv = 1;
    ri.bytes   = bytes_of(count, dt);
    ri.ci      = ci;
    ri.null    = src == MPI_PROC_NULL;
    ri.wild    = src == MPI_ANY_SOURCE || tag == MPI_ANY_TAG;
    /* Provisional line; source, tag and size are patched on completion */
    if (!ri.null)
        ri.line = emit("%d irecv %d %d %ld %d", me, src == MPI_ANY_SOURCE ? -1 : ci->w[src],
                       tag == MPI_ANY_TAG ? -1 : utag(ci, tag), ri.bytes, BYTE_TYPE);
    int ret = PMPI_Irecv(buf, count, dt, src, tag, comm, req);
    track_or_close(*req, ri);
    leave();
    return ret;
}

int MPI_Send_init(const void* buf, int count, MPI_Datatype dt, int dst, int tag, MPI_Comm comm, MPI_Request* req)
{
    int ret  = PMPI_Send_init(buf, count, dt, dst, tag, comm, req);
    pinfo pi = {0};
    pi.peer = dst; pi.tag = tag; pi.bytes = bytes_of(count, dt); pi.ci = info(comm);
    padd(*req, pi);
    return ret;
}

int MPI_Recv_init(void* buf, int count, MPI_Datatype dt, int src, int tag, MPI_Comm comm, MPI_Request* req)
{
    int ret  = PMPI_Recv_init(buf, count, dt, src, tag, comm, req);
    pinfo pi = {0};
    pi.is_recv = 1; pi.peer = src; pi.tag = tag; pi.bytes = bytes_of(count, dt); pi.ci = info(comm);
    padd(*req, pi);
    return ret;
}

/* One start of a persistent request: written as the equivalent isend / irecv */
static void start_one(MPI_Request* req)
{
    pinfo* pi = pfind(rkey(*req));
    if (!pi)
        return;                      /* not created through Send_init / Recv_init */
    cinfo* ci = pi->ci;
    rinfo ri  = {0};
    ri.ci     = ci;
    ri.bytes  = pi->bytes;
    ri.null   = pi->peer == MPI_PROC_NULL;
    if (pi->is_recv) {
        ri.is_recv = 1;
        ri.wild    = pi->peer == MPI_ANY_SOURCE || pi->tag == MPI_ANY_TAG;
        if (!ri.null)
            ri.line = emit("%d irecv %d %d %ld %d", me, pi->peer == MPI_ANY_SOURCE ? -1 : ci->w[pi->peer],
                           pi->tag == MPI_ANY_TAG ? -1 : utag(ci, pi->tag), ri.bytes, BYTE_TYPE);
    } else {
        ri.tag  = utag(ci, pi->tag);
        ri.peer = ri.null ? -1 : ci->w[pi->peer];
        if (!ri.null)
            ri.line = emit("%d isend %d %d %ld %d", me, ri.peer, ri.tag, ri.bytes, BYTE_TYPE);
    }
    track_or_close(*req, ri);
}

int MPI_Start(MPI_Request* req)
{
    enter();
    int ret = PMPI_Start(req);
    start_one(req);
    leave();
    return ret;
}

int MPI_Startall(int n, MPI_Request reqv[])
{
    enter();
    int ret = PMPI_Startall(n, reqv);
    for (int i = 0; i < n; i++)
        start_one(&reqv[i]);
    leave();
    return ret;
}

int MPI_Wait(MPI_Request* req, MPI_Status* status)
{
    enter();
    uint64_t k = rkey(*req);
    MPI_Status st;
    int ret = PMPI_Wait(req, &st);
    complete(k, &st);
    if (status != MPI_STATUS_IGNORE)
        *status = st;
    leave();
    return ret;
}

int MPI_Waitall(int n, MPI_Request reqv[], MPI_Status stv[])
{
    enter();
    uint64_t* k     = malloc(n * sizeof *k);
    MPI_Status* st  = malloc(n * sizeof *st);
    for (int i = 0; i < n; i++)
        k[i] = rkey(reqv[i]);
    int ret = PMPI_Waitall(n, reqv, st);
    for (int i = 0; i < n; i++) {
        complete(k[i], &st[i]);
        if (stv != MPI_STATUSES_IGNORE)
            stv[i] = st[i];
    }
    free(k);
    free(st);
    leave();
    return ret;
}

int MPI_Waitany(int n, MPI_Request reqv[], int* index, MPI_Status* status)
{
    enter();
    uint64_t* k = malloc(n * sizeof *k);
    for (int i = 0; i < n; i++)
        k[i] = rkey(reqv[i]);
    MPI_Status st;
    int ret = PMPI_Waitany(n, reqv, index, &st);
    if (*index != MPI_UNDEFINED)
        complete(k[*index], &st);
    if (status != MPI_STATUS_IGNORE)
        *status = st;
    free(k);
    leave();
    return ret;
}

int MPI_Test(MPI_Request* req, int* flag, MPI_Status* status)
{
    enter();
    uint64_t k = rkey(*req);
    MPI_Status st;
    int ret = PMPI_Test(req, flag, &st);
    if (*flag)
        complete(k, &st);
    polling = !*flag;
    if (status != MPI_STATUS_IGNORE)
        *status = st;
    leave();
    return ret;
}

int MPI_Testall(int n, MPI_Request reqv[], int* flag, MPI_Status stv[])
{
    enter();
    uint64_t* k    = malloc(n * sizeof *k);
    MPI_Status* st = malloc(n * sizeof *st);
    for (int i = 0; i < n; i++)
        k[i] = rkey(reqv[i]);
    int ret = PMPI_Testall(n, reqv, flag, st);
    polling = !*flag;
    if (*flag)
        for (int i = 0; i < n; i++) {
            complete(k[i], &st[i]);
            if (stv != MPI_STATUSES_IGNORE)
                stv[i] = st[i];
        }
    free(k);
    free(st);
    leave();
    return ret;
}

int MPI_Testany(int n, MPI_Request reqv[], int* index, int* flag, MPI_Status* status)
{
    enter();
    uint64_t* k = malloc(n * sizeof *k);
    for (int i = 0; i < n; i++)
        k[i] = rkey(reqv[i]);
    MPI_Status st;
    int ret = PMPI_Testany(n, reqv, index, flag, &st);
    polling = !*flag;
    if (*flag && *index != MPI_UNDEFINED)
        complete(k[*index], &st);
    if (status != MPI_STATUS_IGNORE)
        *status = st;
    free(k);
    leave();
    return ret;
}

/* Shared by Waitsome / Testsome: complete the requests reported in idx[] */
static int some(int which, int n, MPI_Request reqv[], int* outcount, int idx[], MPI_Status stv[])
{
    enter();
    uint64_t* k    = malloc(n * sizeof *k);
    MPI_Status* st = malloc(n * sizeof *st);
    for (int i = 0; i < n; i++)
        k[i] = rkey(reqv[i]);
    int ret = which ? PMPI_Waitsome(n, reqv, outcount, idx, st) : PMPI_Testsome(n, reqv, outcount, idx, st);
    polling = !which && (*outcount == 0 || *outcount == MPI_UNDEFINED);
    for (int j = 0; *outcount != MPI_UNDEFINED && j < *outcount; j++) {
        complete(k[idx[j]], &st[j]);
        if (stv != MPI_STATUSES_IGNORE)
            stv[j] = st[j];
    }
    free(k);
    free(st);
    leave();
    return ret;
}

int MPI_Waitsome(int n, MPI_Request reqv[], int* outcount, int idx[], MPI_Status stv[])
{
    return some(1, n, reqv, outcount, idx, stv);
}

int MPI_Testsome(int n, MPI_Request reqv[], int* outcount, int idx[], MPI_Status stv[])
{
    return some(0, n, reqv, outcount, idx, stv);
}

/* A freed request completes on its own: we never see its status. */
int MPI_Request_free(MPI_Request* req)
{
    uint64_t k = rkey(*req);
    rinfo* ri  = find(k);
    if (ri) {
        if (ri->is_recv && ri->wild && !ri->null)
            drop_line(ri->line);   /* source never known */
        else if (!ri->null)        /* it completes on its own: close it here */
            emit("%d wait %d %d %d", me, ri->is_recv ? ri->peer : me, ri->is_recv ? me : ri->peer, ri->tag);
        ri->used = 0;
    } else {
        undefer(k);
    }
    pinfo* pi = pfind(k);
    if (pi)
        pi->used = 0;
    return PMPI_Request_free(req);
}

int MPI_Sendrecv(const void* sbuf, int scount, MPI_Datatype sdt, int dst, int stag, void* rbuf, int rcount,
                 MPI_Datatype rdt, int src, int rtag, MPI_Comm comm, MPI_Status* status)
{
    enter();
    MPI_Status st;
    int ret   = PMPI_Sendrecv(sbuf, scount, sdt, dst, stag, rbuf, rcount, rdt, src, rtag, comm, &st);
    cinfo* ci = info(comm);
    int has_r = st.MPI_SOURCE != MPI_PROC_NULL, has_s = dst != MPI_PROC_NULL;
    int rsrc = has_r ? ci->w[st.MPI_SOURCE] : -1, rt = utag(ci, st.MPI_TAG);
    int sdst = has_s ? ci->w[dst] : -1, st2 = utag(ci, stag);
    if (has_r)
        emit("%d irecv %d %d %ld %d", me, rsrc, rt, recv_bytes(&st, rcount, rdt), BYTE_TYPE);
    if (has_s)
        emit("%d isend %d %d %ld %d", me, sdst, st2, bytes_of(scount, sdt), BYTE_TYPE);
    if (has_r)
        emit("%d wait %d %d %d", me, rsrc, me, rt);
    if (has_s)
        emit("%d wait %d %d %d", me, me, sdst, st2);
    if (status != MPI_STATUS_IGNORE)
        *status = st;
    leave();
    return ret;
}

/* ------------------------------------------------------------------------- */
/* Collectives: native TI line on WORLD, expansion on sub-communicators       */
/* ------------------------------------------------------------------------- */
#define LOCAL_RANK(comm) ({ int _r; PMPI_Comm_rank(comm, &_r); _r; })

int MPI_Barrier(MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Barrier(comm);
    cinfo* ci = info(comm);
    if (native(ci)) {
        emit("%d barrier", me);
    } else if (compact) {
        xline(ci, "barrier", ctag(ci), "", NULL, NULL);
        expanded_colls++;
    } else {
        int r = LOCAL_RANK(comm), n = ci->n, tag = ctag(ci);
        for (int k = 1; k < n; k <<= 1) {   /* dissemination barrier */
            v_irecv(ci->w[(r - k + n) % n], tag, 1);
            v_isend(ci->w[(r + k) % n], tag, 1);
            v_waitall();
        }
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Bcast(void* buf, int count, MPI_Datatype dt, int root, MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Bcast(buf, count, dt, root, comm);
    cinfo* ci = info(comm);
    long b    = bytes_of(count, dt);
    if (native(ci)) {
        emit("%d bcast %ld %d %d", me, b, root, BYTE_TYPE);
    } else if (compact) {
        char a[64];
        snprintf(a, sizeof a, "%d %ld", root, b);
        xline(ci, "bcast", ctag(ci), a, NULL, NULL);
        expanded_colls++;
    } else {
        x_bcast(ci, LOCAL_RANK(comm), root, b, ctag(ci));
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Reduce(const void* sbuf, void* rbuf, int count, MPI_Datatype dt, MPI_Op op, int root, MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Reduce(sbuf, rbuf, count, dt, op, root, comm);
    cinfo* ci = info(comm);
    long b    = bytes_of(count, dt);
    if (native(ci)) {
        emit("%d reduce %ld %d %d %d", me, b, count, root, BYTE_TYPE);
    } else if (compact) {
        char a[64];
        snprintf(a, sizeof a, "%d %ld", root, b);
        xline(ci, "reduce", ctag(ci), a, NULL, NULL);
        expanded_colls++;
    } else {
        x_reduce(ci, LOCAL_RANK(comm), root, b, ctag(ci));
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Allreduce(const void* sbuf, void* rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Allreduce(sbuf, rbuf, count, dt, op, comm);
    cinfo* ci = info(comm);
    long b    = bytes_of(count, dt);
    if (native(ci)) {
        emit("%d allreduce %ld %d %d", me, b, count, BYTE_TYPE);
    } else if (compact) {
        char a[32];
        snprintf(a, sizeof a, "%ld", b);
        xline(ci, "allreduce", ctag(ci), a, NULL, NULL);
        expanded_colls++;
    } else {
        x_allreduce(ci, LOCAL_RANK(comm), b, ctag(ci));
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Alltoall(const void* sbuf, int scount, MPI_Datatype sdt, void* rbuf, int rcount, MPI_Datatype rdt,
                 MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Alltoall(sbuf, scount, sdt, rbuf, rcount, rdt, comm);
    cinfo* ci = info(comm);
    long sb = bytes_of(scount, sdt), rb = bytes_of(rcount, rdt);
    if (native(ci)) {
        emit("%d alltoall %ld %ld %d %d", me, sb, rb, BYTE_TYPE, BYTE_TYPE);
    } else if (compact) {
        char a[64];
        snprintf(a, sizeof a, "%ld %ld", sb, rb);
        xline(ci, "alltoall", ctag(ci), a, NULL, NULL);
        expanded_colls++;
    } else {
        long* s = malloc(ci->n * sizeof(long));
        long* r = malloc(ci->n * sizeof(long));
        for (int i = 0; i < ci->n; i++) {
            s[i] = sb;
            r[i] = rb;
        }
        x_pairwise(ci, LOCAL_RANK(comm), s, r, ctag(ci));
        free(s);
        free(r);
        expanded_colls++;
    }
    leave();
    return ret;
}

/* Prefix reductions. Expansion: recursive doubling (rank r sends to r+k and
 * receives from r-k for k = 1, 2, 4, ...). */
static int scan_common(const char* name, const void* sbuf, void* rbuf, int count, MPI_Datatype dt, MPI_Op op,
                       MPI_Comm comm, int exclusive)
{
    enter();
    int ret   = exclusive ? PMPI_Exscan(sbuf, rbuf, count, dt, op, comm) : PMPI_Scan(sbuf, rbuf, count, dt, op, comm);
    cinfo* ci = info(comm);
    long b    = bytes_of(count, dt);
    if (native(ci)) {
        emit("%d %s %ld %d %d", me, name, b, count, BYTE_TYPE);
    } else if (compact) {
        char a[32];
        snprintf(a, sizeof a, "%ld", b);
        xline(ci, "scan", ctag(ci), a, NULL, NULL);   /* scan and exscan expand alike */
        expanded_colls++;
    } else {
        int r = LOCAL_RANK(comm), n = ci->n, tag = ctag(ci);
        for (int k = 1; k < n; k <<= 1) {
            if (r - k >= 0)
                v_irecv(ci->w[r - k], tag, b);
            if (r + k < n)
                v_isend(ci->w[r + k], tag, b);
            v_waitall();
        }
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Scan(const void* sbuf, void* rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm)
{
    return scan_common("scan", sbuf, rbuf, count, dt, op, comm, 0);
}

int MPI_Exscan(const void* sbuf, void* rbuf, int count, MPI_Datatype dt, MPI_Op op, MPI_Comm comm)
{
    return scan_common("exscan", sbuf, rbuf, count, dt, op, comm, 1);
}

/* v-variants are always expanded (also on WORLD) */
int MPI_Alltoallv(const void* sbuf, const int* scounts, const int* sdispls, MPI_Datatype sdt, void* rbuf,
                  const int* rcounts, const int* rdispls, MPI_Datatype rdt, MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Alltoallv(sbuf, scounts, sdispls, sdt, rbuf, rcounts, rdispls, rdt, comm);
    cinfo* ci = info(comm);
    long* s   = malloc(ci->n * sizeof(long));
    long* r   = malloc(ci->n * sizeof(long));
    for (int i = 0; i < ci->n; i++) {
        s[i] = bytes_of(scounts[i], sdt);
        r[i] = bytes_of(rcounts[i], rdt);
    }
    if (compact)
        xline(ci, "alltoallv", ctag(ci), "", s, r);
    else
        x_pairwise(ci, LOCAL_RANK(comm), s, r, ctag(ci));
    free(s);
    free(r);
    expanded_colls++;
    leave();
    return ret;
}

int MPI_Allgather(const void* sbuf, int scount, MPI_Datatype sdt, void* rbuf, int rcount, MPI_Datatype rdt,
                  MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Allgather(sbuf, scount, sdt, rbuf, rcount, rdt, comm);
    cinfo* ci = info(comm);
    long sb = bytes_of(scount, sdt), rb = bytes_of(rcount, rdt);
    if (native(ci)) {
        emit("%d allgather %ld %ld %d %d", me, sb, rb, BYTE_TYPE, BYTE_TYPE);
    } else if (compact) {
        char a[32];
        snprintf(a, sizeof a, "%ld", sb);
        xline(ci, "allgather", ctag(ci), a, NULL, NULL);
        expanded_colls++;
    } else {
        x_ring(ci, LOCAL_RANK(comm), sb, ci->n - 1, ctag(ci));
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Allgatherv(const void* sbuf, int scount, MPI_Datatype sdt, void* rbuf, const int* rcounts,
                   const int* displs, MPI_Datatype rdt, MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Allgatherv(sbuf, scount, sdt, rbuf, rcounts, displs, rdt, comm);
    cinfo* ci = info(comm);
    int r = LOCAL_RANK(comm), n = ci->n, tag = ctag(ci);
    if (compact) {
        long* rc = malloc(n * sizeof(long));
        for (int i = 0; i < n; i++)
            rc[i] = bytes_of(rcounts[i], rdt);
        xline(ci, "allgatherv", tag, "", rc, NULL);
        free(rc);
        n = 1;                               /* skip the expansion below */
    }
    for (int k = 0; k < n - 1; k++) {        /* ring: pass block (r-k) to the right */
        int sblk = (r - k + n) % n, rblk = (r - k - 1 + n) % n;
        v_irecv(ci->w[(r - 1 + n) % n], tag, bytes_of(rcounts[rblk], rdt));
        v_isend(ci->w[(r + 1) % n], tag, bytes_of(rcounts[sblk], rdt));
        v_waitall();
    }
    expanded_colls++;
    leave();
    return ret;
}

int MPI_Gather(const void* sbuf, int scount, MPI_Datatype sdt, void* rbuf, int rcount, MPI_Datatype rdt, int root,
               MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Gather(sbuf, scount, sdt, rbuf, rcount, rdt, root, comm);
    cinfo* ci = info(comm);
    long sb = bytes_of(scount, sdt), rb = bytes_of(rcount, rdt);
    int r = LOCAL_RANK(comm);
    if (native(ci)) {
        emit("%d gather %ld %ld %d %d %d", me, sb, rb, root, BYTE_TYPE, BYTE_TYPE);
    } else if (compact) {
        char a[96];
        snprintf(a, sizeof a, "%d %ld %ld", root, sb, rb);
        xline(ci, "gather", ctag(ci), a, NULL, NULL);
        expanded_colls++;
    } else {
        int tag = ctag(ci);
        if (r == root) {
            for (int i = 0; i < ci->n; i++)
                if (i != root)
                    v_irecv(ci->w[i], tag, rb);
        } else {
            v_isend(ci->w[root], tag, sb);
        }
        v_waitall();
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Gatherv(const void* sbuf, int scount, MPI_Datatype sdt, void* rbuf, const int* rcounts, const int* displs,
                MPI_Datatype rdt, int root, MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Gatherv(sbuf, scount, sdt, rbuf, rcounts, displs, rdt, root, comm);
    cinfo* ci = info(comm);
    int r = LOCAL_RANK(comm), tag = ctag(ci);
    if (compact) {                           /* root: receive sizes; others: send size */
        char a[64];
        snprintf(a, sizeof a, "%d %ld", root, r == root ? 0L : bytes_of(scount, sdt));
        long* rc = NULL;
        if (r == root) {
            rc = malloc(ci->n * sizeof(long));
            for (int i = 0; i < ci->n; i++)
                rc[i] = bytes_of(rcounts[i], rdt);
        }
        xline(ci, "gatherv", tag, a, rc, NULL);
        free(rc);
    } else if (r == root) {
        for (int i = 0; i < ci->n; i++)
            if (i != root)
                v_irecv(ci->w[i], tag, bytes_of(rcounts[i], rdt));
    } else {
        v_isend(ci->w[root], tag, bytes_of(scount, sdt));
    }
    v_waitall();
    expanded_colls++;
    leave();
    return ret;
}

int MPI_Scatter(const void* sbuf, int scount, MPI_Datatype sdt, void* rbuf, int rcount, MPI_Datatype rdt, int root,
                MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Scatter(sbuf, scount, sdt, rbuf, rcount, rdt, root, comm);
    cinfo* ci = info(comm);
    int r = LOCAL_RANK(comm);
    /* On non-root ranks the send arguments are not significant: use the receive size */
    long sb = r == root ? bytes_of(scount, sdt) : bytes_of(rcount, rdt), rb = bytes_of(rcount, rdt);
    if (native(ci)) {
        emit("%d scatter %ld %ld %d %d %d", me, sb, rb, root, BYTE_TYPE, BYTE_TYPE);
    } else if (compact) {
        char a[96];
        snprintf(a, sizeof a, "%d %ld %ld", root, sb, rb);
        xline(ci, "scatter", ctag(ci), a, NULL, NULL);
        expanded_colls++;
    } else {
        int tag = ctag(ci);
        if (r == root) {
            for (int i = 0; i < ci->n; i++)
                if (i != root)
                    v_isend(ci->w[i], tag, sb);
        } else {
            v_irecv(ci->w[root], tag, rb);
        }
        v_waitall();
        expanded_colls++;
    }
    leave();
    return ret;
}

int MPI_Scatterv(const void* sbuf, const int* scounts, const int* displs, MPI_Datatype sdt, void* rbuf, int rcount,
                 MPI_Datatype rdt, int root, MPI_Comm comm)
{
    enter();
    int ret   = PMPI_Scatterv(sbuf, scounts, displs, sdt, rbuf, rcount, rdt, root, comm);
    cinfo* ci = info(comm);
    int r = LOCAL_RANK(comm), tag = ctag(ci);
    if (compact) {                           /* root: send sizes; others: receive size */
        char a[64];
        snprintf(a, sizeof a, "%d %ld", root, r == root ? 0L : bytes_of(rcount, rdt));
        long* sc = NULL;
        if (r == root) {
            sc = malloc(ci->n * sizeof(long));
            for (int i = 0; i < ci->n; i++)
                sc[i] = bytes_of(scounts[i], sdt);
        }
        xline(ci, "scatterv", tag, a, sc, NULL);
        free(sc);
    } else if (r == root) {
        for (int i = 0; i < ci->n; i++)
            if (i != root)
                v_isend(ci->w[i], tag, bytes_of(scounts[i], sdt));
    } else {
        v_irecv(ci->w[root], tag, bytes_of(rcount, rdt));
    }
    v_waitall();
    expanded_colls++;
    leave();
    return ret;
}
