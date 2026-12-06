"""Synthetic TI trace generator.

Creates arbitrary workloads (pattern, size, compute/communication intensity)
without building or running any application. It is the basis for training the
RL agent on a broad distribution of jobs and for applying *Domain
Randomization* to the workload.

Patterns: stencil2d, stencil3d, ring, alltoall, allreduce, random (random
graph with mean degree ``degree``).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .traces import Trace

BYTE = 6  # SMPI id of MPI_BYTE: sizes are expressed in bytes


def _grid(n: int, d: int) -> list[int]:
    """Most balanced factorization of n into d dimensions (like MPI_Dims_create)."""
    dims = [1] * d
    rem = n
    f = 2
    factors = []
    while f * f <= rem:
        while rem % f == 0:
            factors.append(f)
            rem //= f
        f += 1
    if rem > 1:
        factors.append(rem)
    for f in sorted(factors, reverse=True):
        dims[int(np.argmin(dims))] *= f
    return sorted(dims, reverse=True)


def neighbors(pattern: str, n: int, degree: int = 4, seed: int = 0) -> list[list[int]]:
    """(Undirected) neighbour graph for the point-to-point patterns."""
    nb: list[set[int]] = [set() for _ in range(n)]
    if pattern in ("stencil2d", "stencil3d"):
        dims = _grid(n, 2 if pattern == "stencil2d" else 3)
        strides = np.cumprod([1] + dims[:-1])
        for r in range(n):
            coord = [(r // strides[k]) % dims[k] for k in range(len(dims))]
            for k in range(len(dims)):
                if dims[k] == 1:
                    continue
                for s in (-1, 1):
                    c = list(coord)
                    c[k] = (c[k] + s) % dims[k]
                    q = int(sum(c[i] * strides[i] for i in range(len(dims))))
                    if q != r:
                        nb[r].add(q)
    elif pattern == "ring":
        for r in range(n):
            nb[r].update({(r + 1) % n, (r - 1) % n} - {r})
    elif pattern == "random":
        rng = np.random.default_rng(seed)
        for _ in range(n * degree // 2):
            a, b = rng.choice(n, size=2, replace=False)
            nb[a].add(int(b))
            nb[b].add(int(a))
    else:
        raise ValueError(f"Unknown point-to-point pattern: {pattern}")
    return [sorted(s) for s in nb]


def synthetic_trace(pattern: str, nprocs: int, out_dir: str | Path, msg_bytes: int = 65536,
                    iters: int = 10, flops: float = 1e8, degree: int = 4, seed: int = 0,
                    flops_jitter: float = 0.0) -> Trace:
    """Write a synthetic TI trace and return the Trace object.

    msg_bytes   : bytes per message (p2p) or per block/vector (collectives)
    flops       : computation per iteration and rank
    flops_jitter: relative deviation of computation across ranks (load imbalance)
    """
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "ranks").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    nb = neighbors(pattern, nprocs, degree, seed) if pattern not in ("alltoall", "allreduce") else None

    files = []
    for r in range(nprocs):
        lines = [f"{r} init"]
        for it in range(iters):
            f = flops * (1 + flops_jitter * rng.standard_normal()) if flops_jitter else flops
            lines.append(f"{r} compute {max(f, 0):.6g}")
            if pattern == "alltoall":
                lines.append(f"{r} alltoall {msg_bytes} {msg_bytes} {BYTE} {BYTE}")
            elif pattern == "allreduce":
                lines.append(f"{r} allreduce {msg_bytes} 0 {BYTE}")
            else:
                for q in nb[r]:
                    lines.append(f"{r} irecv {q} {it} {msg_bytes} {BYTE}")
                for q in nb[r]:
                    lines.append(f"{r} isend {q} {it} {msg_bytes} {BYTE}")
                lines.append(f"{r} waitall {2 * len(nb[r])}")
        lines.append(f"{r} finalize")
        p = out_dir / "ranks" / f"rank-{r}.txt"
        p.write_text("\n".join(lines) + "\n")
        files.append(str(p))

    index = out_dir / "trace.idx"
    index.write_text("\n".join(files) + "\n")
    return Trace(index, nprocs)
