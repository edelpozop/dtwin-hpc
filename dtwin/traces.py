"""T1.1 – Trace capture and communication profile extraction.

An SMPI *TI trace* (Time-Independent) records, per rank, the sequence of MPI
operations with their volumes (not times) and the computation in flops. It is
hardware-independent, so it can be re-simulated on any platform and with any
mapping through ``smpireplaymain`` — this is what makes each RL episode cheap.

The *communication profile* is built from the trace: NxN matrices of bytes
and messages between ranks + flops per rank.

Collectives are converted into logical point-to-point traffic with an
approximate model (the actual traffic depends on the algorithm SMPI picks):
  bcast/scatter      root -> everyone else
  reduce/gather      everyone else -> root
  allreduce          2*S/n to every other rank (ring/Rabenseifner volume)
  alltoall(v)        one block to each destination
  allgather(v)       own block to every other rank
  reducescatter      recvcounts[j] to rank j
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .platforms import flat, write_hostfile

# Size in bytes of each datatype, by its SMPI id (src/smpi/mpi/smpi_datatype.cpp)
DT_SIZES = {
    0: 8, 1: 4, 2: 1, 3: 2, 4: 8, 5: 4, 6: 1, 7: 8, 8: 1, 9: 1, 10: 2, 11: 4, 12: 8, 13: 8,
    14: 16, 15: 4, 16: 1, 17: 1, 18: 2, 19: 4, 20: 8, 21: 1, 22: 2, 23: 4, 24: 8, 25: 8,
    26: 16, 27: 32, 28: 8, 29: 8, 30: 8, 31: 16, 32: 16, 33: 8, 34: 8,
}
DEFAULT_DT = 8  # SMPI uses MPI_DOUBLE when the trace gives no type


@dataclass
class Trace:
    index: Path              # index file (one trace path per rank)
    nprocs: int

    @property
    def rank_files(self) -> list[Path]:
        return [Path(l) for l in self.index.read_text().split()]

    @classmethod
    def load(cls, index: str | Path) -> "Trace":
        index = Path(index).resolve()
        files = index.read_text().split()
        return cls(index, len(files))


def _absolutize_index(index: Path, base: Path) -> None:
    lines = [str((base / l).resolve()) for l in index.read_text().split()]
    index.write_text("\n".join(lines) + "\n")


def _speed_flops(host_speed: str) -> float:
    """Parse an SMPI speed string ("7.5Gf", "2e9") into flop/s."""
    units = {"f": 1, "kf": 1e3, "Mf": 1e6, "Gf": 1e9, "Tf": 1e12}
    for u in ("Tf", "Gf", "Mf", "kf", "f"):
        if host_speed.endswith(u):
            return float(host_speed[: -len(u)]) * units[u]
    return float(host_speed)


def capture(app: str, nprocs: int, out_dir: str | Path, app_args: list[str] | tuple = (),
            platform: str | Path | None = None, extra_cfg: list[str] | tuple = (),
            host_speed: str = "auto", method: str = "smpi", poll: str = "keep",
            timeout: float = 3600) -> Trace:
    """Run ``app`` under SMPI and return its TI trace.

    method="smpi": SMPI's own ``-trace-ti``. Collectives lose their
        communicator: traces of apps that use sub-communicators are wrong
        (they are replayed as collectives on MPI_COMM_WORLD).
    method="pmpi": run ``<app>_traced``, the app linked with the dtwin PMPI
        tracer (tools/pmpi_tracer), which expands sub-communicator collectives
        into point-to-point messages between WORLD ranks.

    If no platform is given, a flat cluster with ``nprocs`` nodes is used: the
    trace volumes do not depend on the platform (except for apps whose control
    flow depends on timing).

    ``host_speed`` is the speed (flop/s) of the machine running the capture:
    it converts the measured CPU time into trace flops. "auto" runs a small
    benchmark (smpi method only; pmpi needs an explicit value); SMPI's default
    value (20 kf/s) yields traces with practically no computation. For
    calibration (T1.3) it should be set explicitly, e.g. "8Gf".

    ``poll`` (pmpi only): "drop" does not record as computation the time spent
    in busy-wait loops of failed MPI_Test* calls (see the tracer).
    """
    if method not in ("smpi", "pmpi"):
        raise ValueError(method)
    if method == "pmpi" and host_speed == "auto":
        host_speed = "7.5Gf"
    config.check_simgrid()
    binary = config.app_binary(app + "_traced" if method == "pmpi" else app)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    if platform is None:
        spec = flat(nprocs)
        platform = spec.write(out_dir / "capture_platform.xml")
        hosts = spec.hosts
    else:
        from .topology import load_topology
        hosts = load_topology(platform).hosts[:nprocs]
    hostfile = write_hostfile(hosts, out_dir / "capture_hostfile.txt")

    index = out_dir / "trace.idx"
    cmd = [str(config.SMPIRUN), "-np", str(nprocs), "-platform", str(platform), "-hostfile", str(hostfile),
           "--cfg=smpi/display-timing:yes", f"--cfg=smpi/host-speed:{host_speed}", *extra_cfg]
    env = None
    if method == "smpi":
        cmd += ["-trace-ti", "--cfg=tracing/filename:trace.idx"]
    else:
        import os
        env = {**os.environ, "DTWIN_TRACE_DIR": str(out_dir / "ranks"),
               "DTWIN_HOST_SPEED": repr(_speed_flops(host_speed)), "DTWIN_CLOCK": "cpu",
               "DTWIN_POLL": poll}
    cmd += [str(binary), *map(str, app_args)]
    res = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, timeout=timeout, env=env)
    (out_dir / "capture.log").write_text(res.stdout + res.stderr)
    if method == "pmpi" and (out_dir / "ranks" / "trace.idx").exists():
        shutil.move(out_dir / "ranks" / "trace.idx", index)
    if res.returncode != 0 or not index.exists():
        raise RuntimeError(f"Trace capture failed (code {res.returncode}). See {out_dir / 'capture.log'}")
    _absolutize_index(index, out_dir)
    return Trace(index, nprocs)


def online_time(app: str, nprocs: int, platform: str | Path, hosts: list[str], app_args=(),
                host_speed: str = "7.5Gf", extra_cfg=(), timeout: float = 3600) -> float:
    """Simulated time of a full (online) SMPI run of ``app``: the reference that
    a trace replay should reproduce."""
    import re
    import tempfile
    with tempfile.TemporaryDirectory(prefix="dtwin-online-") as tmp:
        hf = write_hostfile(list(hosts), Path(tmp) / "hostfile")
        cmd = [str(config.SMPIRUN), "-np", str(nprocs), "-platform", str(Path(platform).resolve()),
               "-hostfile", str(hf), "--cfg=smpi/display-timing:yes", f"--cfg=smpi/host-speed:{host_speed}",
               *extra_cfg, str(config.app_binary(app)), *map(str, app_args)]
        res = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=timeout)
    m = re.search(r"Simulated time: ([0-9.eE+-]+)", res.stdout + res.stderr)
    if res.returncode != 0 or not m:
        raise RuntimeError(f"Online run of {app} failed:\n{(res.stdout + res.stderr)[-2000:]}")
    return float(m.group(1))


WORLD_COLLECTIVES = ("barrier", "bcast", "reduce", "allreduce", "alltoall", "alltoallv", "allgather",
                     "allgatherv", "gather", "gatherv", "scatter", "scatterv", "reducescatter", "scan",
                     "exscan")


def trim_trace(trace: "Trace", out_dir: str | Path, fraction: float) -> "Trace":
    """Keep roughly the first ``fraction`` of a trace, to make replays cheaper.

    1. Each rank is cut where it has done ``fraction`` of its own computation.
    2. All ranks must keep the same collectives on MPI_COMM_WORLD (in TI traces
       native collectives are only those of WORLD; the dtwin tracer expands the
       others into point-to-point): a rank is cut earlier if needed so that every
       rank keeps exactly the minimum number of world collectives.
    3. Point-to-point messages are matched by (source, destination, tag) in order,
       as MPI's non-overtaking rule does; a message is kept only if both its send
       and its receive were kept. Waits of removed requests are removed too.
    The result is checked with ``check_trace`` by the caller.
    """
    from collections import defaultdict
    files = trace.rank_files
    ranks = []
    for f in files:
        with open(f) as fh:
            ranks.append([ln.rstrip("\n") for ln in fh if ln.strip()])

    # 1) per-rank cut at `fraction` of its computation
    cut = []
    for lines in ranks:
        flops = [float(l.split()[2]) if l.split()[1] == "compute" else 0.0 for l in lines]
        total = sum(flops)
        acc, k = 0.0, len(lines) - 1
        for i, x in enumerate(flops):
            acc += x
            if total and acc >= fraction * total:
                k = i + 1
                break
        cut.append(max(1, min(k, len(lines) - 1)))           # never keep the final "finalize"
    # 2) same number of world collectives everywhere
    coll_pos = [[i for i, l in enumerate(lines) if l.split()[1] in WORLD_COLLECTIVES] for lines in ranks]
    c = min(sum(1 for i in pos if i < k) for pos, k in zip(coll_pos, cut))
    for r, pos in enumerate(coll_pos):
        if len(pos) > c:
            cut[r] = min(cut[r], pos[c])                     # stop before the (c+1)-th collective
    # 3) keep only messages whose send and receive both survive
    send_seq, recv_seq = defaultdict(int), defaultdict(int)
    sends, recvs = {}, {}                                    # (src,dst,tag,seq) -> (rank, line)
    for r, lines in enumerate(ranks):
        for i, l in enumerate(lines):
            t = l.split()
            if t[1] in ("send", "isend"):
                key = (r, int(t[2]), int(t[3]))
                sends[key + (send_seq[key],)] = (r, i)
                send_seq[key] += 1
            elif t[1] in ("recv", "irecv"):
                key = (int(t[2]), r, int(t[3]))
                recvs[key + (recv_seq[key],)] = (r, i)
                recv_seq[key] += 1
    drop = [set() for _ in ranks]
    for key in set(sends) | set(recvs):
        s_, r_ = sends.get(key), recvs.get(key)
        s_in = s_ is not None and s_[1] < cut[s_[0]]
        r_in = r_ is not None and r_[1] < cut[r_[0]]
        if not (s_in and r_in):
            if s_ is not None:
                drop[s_[0]].add(s_[1])
            if r_ is not None:
                drop[r_[0]].add(r_[1])
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "ranks").mkdir(parents=True)
    new, kept_flops, all_flops = [], 0.0, 0.0
    for r, lines in enumerate(ranks):
        pending = defaultdict(int)       # (src,dst,tag) of kept non-blocking requests not yet waited
        out = []
        for i, l in enumerate(lines):
            t = l.split()
            if t[1] == "compute":
                all_flops += float(t[2])
            if i >= cut[r] or i in drop[r]:
                continue
            if t[1] == "isend":
                pending[(r, int(t[2]), int(t[3]))] += 1
            elif t[1] == "irecv":
                pending[(int(t[2]), r, int(t[3]))] += 1
            elif t[1] == "wait":
                key = (int(t[2]), int(t[3]), int(t[4]))
                if pending[key] == 0:
                    continue                 # its request was removed
                pending[key] -= 1
            elif t[1] == "compute":
                kept_flops += float(t[2])
            out.append(l)
        out.append(f"{lines[0].split()[0]} finalize")
        p = out_dir / "ranks" / f"rank-{r}.txt"
        p.write_text("\n".join(out) + "\n")
        new.append(str(p))
    index = out_dir / "trace.idx"
    index.write_text("\n".join(new) + "\n")
    (out_dir / "TRIM").write_text(f"source={trace.index}\nfraction={fraction}\nworld_collectives_kept={c}\n"
                                  f"compute_kept={kept_flops / max(all_flops, 1e-30):.3f}\n"
                                  f"messages_dropped={sum(len(d) for d in drop)}\n")
    return Trace(index, trace.nprocs)


def scale_reductions(trace: "Trace", factor: float, out_dir: str | Path | None = None) -> "Trace":
    """Copy of the trace where the computation of every reduction (comp_size of
    allreduce / reduce / reduce_scatter / scan / exscan) is multiplied by `factor`.

    SMPI charges a reduction as comp_size flops at core speed (the tracer writes one flop
    per element), but on a real node it is limited by memory bandwidth and the MPI
    library adds copies the simulation does not see. On the C3 the measured allreduce of
    large messages is matched with a factor of ~45 (experiments/c3_collectives.py,
    dtwin.platforms.C3_REDUCE_FACTOR). The copy is written once next to the trace
    (<trace dir>-red<factor>) and reused."""
    src = Path(trace.index).parent
    out = Path(out_dir) if out_dir else src.with_name(f"{src.name}-red{factor:g}")
    idx = out / "trace.idx"
    if idx.exists() and idx.stat().st_mtime >= Path(trace.index).stat().st_mtime:
        return Trace(idx.resolve(), trace.nprocs)
    out.mkdir(parents=True, exist_ok=True)
    comp_pos = {"allreduce": 3, "reduce": 3, "reducescatter": None, "reduce_scatter": None, "scan": 3, "exscan": 3}
    files = []
    for f in Path(trace.index).read_text().split():
        lines = []
        for ln in Path(f).read_text().splitlines():
            tok = ln.split()
            if len(tok) > 1 and tok[1] in comp_pos:
                pos = comp_pos[tok[1]]
                if pos is None:              # reducescatter <recv_counts...> <comp_size> [dt]
                    pos = next((i for i in range(len(tok) - 1, 1, -1) if "." in tok[i] or i == len(tok) - 2),
                               len(tok) - 1)
                if pos < len(tok):
                    tok[pos] = f"{float(tok[pos]) * factor:.6g}"
                    ln = " ".join(tok)
            lines.append(ln)
        dst = out / Path(f).name
        dst.write_text("\n".join(lines) + "\n")
        files.append(str(dst.resolve()))
    idx.write_text("\n".join(files) + "\n")
    return Trace(idx.resolve(), trace.nprocs)


RING_THRESHOLD = 65536   # as in tools/pmpi_tracer/dtwin_trace.c


def _expand_x(tok: list[str], comms: dict[int, list[list[int]]], nworld: int, a2a_bruck: int = 0) -> list[str]:
    """Plain TI lines for one compact collective line (same algorithms as dtwin_trace.c
    and dtwin_replay.cpp). Disjoint communicators created by the same split share an id
    (each group agrees on it separately); for a given rank the id is unique, so the
    communicator is the one with that id that contains the rank."""
    me, op, cid, tag = int(tok[0]), tok[1][2:], int(tok[2]), int(tok[3])
    w = next(m for m in comms[cid] if me in m) if cid else list(range(nworld))
    n, r = len(w), w.index(me)
    out, pend = [], []
    arg = [int(x) for x in tok[4:]]

    def isend(peer, b):
        out.append(f"{me} isend {w[peer]} {tag} {b} 6")
        pend.append((w[peer], 0))

    def irecv(peer, b):
        out.append(f"{me} irecv {w[peer]} {tag} {b} 6")
        pend.append((w[peer], 1))

    def waitall():
        for peer, rec in pend:
            out.append(f"{me} wait {peer} {me} {tag}" if rec else f"{me} wait {me} {peer} {tag}")
        pend.clear()

    def bcast(root, b):
        vr, mask = (r - root + n) % n, 1
        while mask < n:
            if vr & mask:
                irecv((vr - mask + root) % n, b)
                waitall()
                break
            mask <<= 1
        mask >>= 1
        while mask > 0:
            if vr + mask < n:
                isend((vr + mask + root) % n, b)
            mask >>= 1
        waitall()

    def reduce(root, b):
        vr, mask = (r - root + n) % n, 1
        while mask < n:
            if vr & mask:
                isend((vr - mask + root) % n, b)
                waitall()
                return
            if vr + mask < n:
                irecv((vr + mask + root) % n, b)
                waitall()
            mask <<= 1

    def ring(b, steps):
        for _ in range(steps):
            irecv((r - 1 + n) % n, b)
            isend((r + 1) % n, b)
            waitall()

    def bruck(b):   # as dtwin_replay.cpp (DTWIN_A2A_BRUCK)
        k = 1
        while k < n:
            blocks = (n // (2 * k)) * k + max(0, n % (2 * k) - k)
            irecv((r - k + n) % n, blocks * b)
            isend((r + k) % n, blocks * b)
            waitall()
            k <<= 1

    def pairwise(sb, rb):
        for k in range(1, n):
            dst, src = (r + k) % n, (r - k + n) % n
            irecv(src, rb[src])
            isend(dst, sb[dst])
            waitall()

    if op == "barrier":
        k = 1
        while k < n:
            irecv((r - k + n) % n, 1)
            isend((r + k) % n, 1)
            waitall()
            k <<= 1
    elif op == "bcast":
        bcast(arg[0], arg[1])
    elif op == "reduce":
        reduce(arg[0], arg[1])
    elif op == "allreduce":
        if n > 1:
            if arg[0] >= RING_THRESHOLD:
                ring((arg[0] + n - 1) // n, 2 * (n - 1))
            else:
                reduce(0, arg[0])
                bcast(0, arg[0])
    elif op == "alltoall":
        if arg[0] <= a2a_bruck and arg[0] == arg[1] and n > 1:
            bruck(arg[0])
        else:
            pairwise([arg[0]] * n, [arg[1]] * n)
    elif op == "alltoallv":
        pairwise(arg[:n], arg[n:2 * n])
    elif op == "allgather":
        ring(arg[0], n - 1)
    elif op == "allgatherv":
        for k in range(n - 1):
            sblk, rblk = (r - k + n) % n, (r - k - 1 + n) % n
            irecv((r - 1 + n) % n, arg[rblk])
            isend((r + 1) % n, arg[sblk])
            waitall()
    elif op == "scan":
        k = 1
        while k < n:
            if r - k >= 0:
                irecv(r - k, arg[0])
            if r + k < n:
                isend(r + k, arg[0])
            waitall()
            k <<= 1
    elif op in ("gather", "gatherv", "scatter", "scatterv"):
        root = arg[0]
        if op == "gather":
            sizes, own = [arg[2]] * n, arg[1]
        elif op == "scatter":
            sizes, own = [arg[1]] * n, arg[2]
        else:
            sizes, own = (arg[2:2 + n] if r == root else None), arg[1]
        gather = op.startswith("gather")
        if r == root:
            for i in range(n):
                if i != root:
                    (irecv if gather else isend)(i, sizes[i])
        else:
            (isend if gather else irecv)(root, own)
        waitall()
    else:
        raise ValueError(f"unknown compact action: {tok[1]}")
    return out


def is_compact(trace: "Trace") -> bool:
    """True if the trace has compact collective lines (captured with DTWIN_COMPACT=1)."""
    f = Path(trace.index).read_text().split()[0]
    with open(f) as fh:
        return any(" x_" in ln for ln in fh)


def expand_compact(trace: "Trace", out_dir: str | Path, a2a_bruck: int = 0) -> "Trace":
    """Rewrite a compact trace (x_comm / x_<op> lines) into the plain TI form, with the
    same expansion the tracer would have written without DTWIN_COMPACT. Only for small
    traces: the point of the compact form is that at scale the plain one is huge.
    a2a_bruck: as DTWIN_A2A_BRUCK in dtwin_replay (Bruck for small alltoall blocks)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = Path(trace.index).read_text().split()
    comms: dict[int, list[list[int]]] = {}
    for f in files:                     # communicators announced by any rank
        with open(f) as fh:
            for ln in fh:
                tok = ln.split()
                if len(tok) > 1 and tok[1] == "x_comm":
                    m = [int(x) for x in tok[4:4 + int(tok[3])]]
                    if m not in comms.setdefault(int(tok[2]), []):
                        comms[int(tok[2])].append(m)
    new = []
    for f in files:
        lines = []
        with open(f) as fh:
            for ln in fh:
                tok = ln.split()
                if len(tok) > 1 and tok[1] == "x_comm":
                    continue
                if len(tok) > 1 and tok[1].startswith("x_"):
                    lines += _expand_x(tok, comms, len(files), a2a_bruck)
                else:
                    lines.append(ln.rstrip("\n"))
        dst = out / Path(f).name
        dst.write_text("\n".join(lines) + "\n")
        new.append(str(dst.resolve()))
    (out / "trace.idx").write_text("\n".join(new) + "\n")
    return Trace((out / "trace.idx").resolve(), len(new))


def check_trace(trace: "Trace", limit: int = 10) -> list[str]:
    """Static consistency check of the point-to-point part of a TI trace.

    Matches sends and receives per (source, destination, tag) in order, as MPI's
    non-overtaking rule does, and reports receives smaller than the matched send
    (MPI_ERR_TRUNCATE on replay), unmatched messages, unresolved wildcards and
    actions the SimGrid replay does not know.
    """
    from collections import defaultdict, deque
    known = {"init", "finalize", "compute", "sleep", "send", "isend", "recv", "irecv", "wait", "waitall", "test",
             "sendRecv", "barrier", "bcast", "reduce", "allreduce", "alltoall", "alltoallv", "gather", "gatherv",
             "scatter", "scatterv", "allgather", "allgatherv", "reducescatter", "scan", "exscan", "comm_size",
             "comm_split", "comm_dup", "location"}
    sends = defaultdict(deque)
    recvs = defaultdict(deque)
    issues = []
    for f in trace.rank_files:
        with open(f) as fh:
            for ln, line in enumerate(fh, 1):
                tok = line.split()
                if len(tok) < 2:
                    continue
                r, op, a = int(tok[0]), tok[1], tok[2:]
                if op not in known:
                    issues.append(f"{f.name}:{ln}: action '{op}' unknown to the replay")
                elif op in ("send", "isend"):
                    sends[(r, int(a[0]), int(a[1]))].append((int(a[2]) * _dt(a, 3), f.name, ln))
                elif op in ("recv", "irecv"):
                    if int(a[0]) < 0 or int(a[1]) < 0:
                        issues.append(f"{f.name}:{ln}: unresolved wildcard receive")
                        continue
                    recvs[(int(a[0]), r, int(a[1]))].append((int(a[2]) * _dt(a, 3), f.name, ln))
    for key in sorted(set(sends) | set(recvs)):
        s, rv = sends.get(key, deque()), recvs.get(key, deque())
        for (sb, sf, sl), (rb, rf, rl) in zip(s, rv):
            if rb < sb:
                issues.append(f"{rf}:{rl}: receives {rb} B but {sf}:{sl} sends {sb} B (src,dst,tag)={key}")
        if len(s) != len(rv):
            issues.append(f"(src,dst,tag)={key}: {len(s)} sends against {len(rv)} receives")
    return issues[:limit] if limit else issues


# ---------------------------------------------------------------------------
# Communication profile
# ---------------------------------------------------------------------------
@dataclass
class CommProfile:
    bytes: np.ndarray    # (N, N) bytes sent i -> j
    msgs: np.ndarray     # (N, N) number of messages i -> j
    flops: np.ndarray    # (N,)   compute flops per rank
    ops: dict            # count of MPI operations by type

    @property
    def nprocs(self) -> int:
        return self.bytes.shape[0]

    def symmetric(self) -> np.ndarray:
        """Undirected volume (i<->j), useful as an affinity graph."""
        return self.bytes + self.bytes.T

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, bytes=self.bytes, msgs=self.msgs, flops=self.flops,
                            ops_k=np.array(list(self.ops)), ops_v=np.array(list(self.ops.values())))

    @classmethod
    def load(cls, path: str | Path) -> "CommProfile":
        z = np.load(path)
        return cls(z["bytes"], z["msgs"], z["flops"], dict(zip(map(str, z["ops_k"]), map(int, z["ops_v"]))))

    def summary(self) -> str:
        n = self.nprocs
        tot = self.bytes.sum()
        nnz = int((self.symmetric() > 0).sum() - (np.diag(self.symmetric()) > 0).sum()) // 2
        ops = ", ".join(f"{k}={v}" for k, v in sorted(self.ops.items(), key=lambda kv: -kv[1]))
        return (f"ranks={n}  total_bytes={tot:.3e}  communicating_pairs={nnz}/{n * (n - 1) // 2}  "
                f"total_flops={self.flops.sum():.3e}\n  operations: {ops}")


def _dt(tok: list[str], i: int) -> int:
    return DT_SIZES.get(int(tok[i]), DEFAULT_DT) if i < len(tok) else DEFAULT_DT


def _compact_comms(trace: Trace) -> dict[int, list[list[int]]]:
    """Communicators declared by the x_comm lines of a compact trace (any rank)."""
    comms: dict[int, list[list[int]]] = {}
    for f in trace.rank_files:
        with open(f) as fh:
            for ln in fh:
                if " x_comm " not in ln:
                    continue
                tok = ln.split()
                m = [int(x) for x in tok[4:4 + int(tok[3])]]
                if m not in comms.setdefault(int(tok[2]), []):
                    comms[int(tok[2])].append(m)
    return comms


WORLD_COLLECTIVES = {"bcast", "reduce", "allreduce", "alltoall", "alltoallv", "gather", "gatherv",
                     "allgather", "allgatherv", "scatter", "scatterv", "reducescatter"}


def comm_profile(trace: Trace, a2a_bruck: int = 0, world_collectives: bool = True) -> CommProfile:
    """Bytes and messages between every pair of ranks, compute per rank and operation
    counts. Collectives on MPI_COMM_WORLD are counted as their logical volume (or left
    out with world_collectives=False: their pattern depends on the algorithm, not on the
    application); compact collectives (x_<op> lines) are expanded into the point-to-point
    messages the replay would simulate (same algorithms; a2a_bruck as DTWIN_A2A_BRUCK)."""
    n = trace.nprocs
    B = np.zeros((n, n))
    M = np.zeros((n, n))
    F = np.zeros(n)
    ops: dict[str, int] = {}
    others = np.ones(n, dtype=bool)
    comms = None                     # communicators of the x_ lines, read when first needed

    for f in trace.rank_files:
        with open(f) as fh:
            for line in fh:
                tok = line.split()
                if len(tok) < 2:
                    continue
                r, op, a = int(tok[0]), tok[1], tok[2:]
                ops[op] = ops.get(op, 0) + 1
                if op.startswith("x_"):
                    if op != "x_comm":
                        if comms is None:
                            comms = _compact_comms(trace)
                        for ln in _expand_x(tok, comms, n, a2a_bruck):
                            t = ln.split()
                            if t[1] == "isend":
                                dst = int(t[2]); B[r, dst] += int(t[4]) * _dt(t, 5); M[r, dst] += 1
                    continue
                if not world_collectives and op in WORLD_COLLECTIVES:
                    continue
                others[:] = True
                others[r] = False

                if op == "compute":
                    F[r] += float(a[0])
                elif op in ("send", "isend"):
                    dst = int(a[0]); B[r, dst] += int(a[2]) * _dt(a, 3); M[r, dst] += 1
                elif op == "sendRecv":
                    dst = int(a[1]); B[r, dst] += int(a[0]) * _dt(a, 4); M[r, dst] += 1
                elif op == "bcast":
                    root = int(a[1]) if len(a) > 1 else 0
                    if r != root:
                        B[root, r] += int(a[0]) * _dt(a, 2); M[root, r] += 1
                elif op == "reduce":
                    root = int(a[2]) if len(a) > 2 else 0
                    if r != root:
                        B[r, root] += int(a[0]) * _dt(a, 3); M[r, root] += 1
                elif op == "allreduce":
                    B[r, others] += 2.0 * int(a[0]) * _dt(a, 2) / n; M[r, others] += 1
                elif op == "alltoall":
                    B[r, others] += int(a[0]) * _dt(a, 2); M[r, others] += 1
                elif op == "alltoallv":
                    counts = np.array([int(x) for x in a[1:1 + n]], dtype=float)
                    counts[r] = 0
                    B[r] += counts * _dt(a, 2 + 2 * n); M[r] += counts > 0
                elif op == "gather":
                    root = int(a[2]) if len(a) > 2 else 0
                    if r != root:
                        B[r, root] += int(a[0]) * _dt(a, 3); M[r, root] += 1
                elif op == "gatherv":
                    root = int(a[1 + n]) if len(a) > 1 + n else 0
                    if r != root:
                        B[r, root] += int(a[0]) * _dt(a, 2 + n); M[r, root] += 1
                elif op == "allgather":
                    B[r, others] += int(a[0]) * _dt(a, 2); M[r, others] += 1
                elif op == "allgatherv":
                    B[r, others] += int(a[0]) * _dt(a, 1 + n); M[r, others] += 1
                elif op == "scatter":
                    root = int(a[2]) if len(a) > 2 else 0
                    if r != root:
                        B[root, r] += int(a[1]) * _dt(a, 4); M[root, r] += 1
                elif op == "scatterv":
                    root = int(a[1 + n]) if len(a) > 1 + n else 0
                    if r != root:
                        B[root, r] += int(a[n]) * _dt(a, 3 + n); M[root, r] += 1
                elif op == "reducescatter":
                    counts = np.array([int(x) for x in a[:n]], dtype=float)
                    counts[r] = 0
                    B[r] += counts * _dt(a, n + 1); M[r] += counts > 0
                # init, finalize, wait*, irecv/recv, barrier, test, comm_*: no volume of their own
    return CommProfile(B, M, F, ops)
