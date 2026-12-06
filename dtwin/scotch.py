"""Scotch-based mappers (the method of Vardas et al., SBAC-PAD 2020 / arXiv 2012.14757).

The communication graph (ranks, edge weight = bytes exchanged) is mapped onto a
target architecture built by Scotch's `amk_grf` from a complete graph of compute
slots whose edge weights are the network distances, restricted to the candidate
slots with `-l`. Scotch's `gmap` then minimizes the sum of edge weight x distance
(i.e. hop-bytes) while balancing load across the candidate slots.

  scotch_linear  candidate slots = the ones Slurm's default (linear) policy picks;
                 Scotch only permutes ranks among them ("Scotch-linear" in Vardas)
  scotch         candidate slots = every free slot; the job may move anywhere
                 ("Scotch" in Vardas). Overloaded slots are repaired afterwards.

Requires the Scotch binaries: scripts/build_baselines.sh installs them in
third_party/install/scotch/bin (or point SCOTCH_BIN elsewhere).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import config
from .topology import Topology

SCOTCH_BIN = Path(os.environ.get("SCOTCH_BIN", config.PROJECT_ROOT / "third_party/install/scotch/bin"))
MAX_TERMINALS = 4096   # complete target graph size limit (O(T^2) edges)
INTRA_NODE = 1         # distance between two slots of the same host
INTER_SCALE = 2        # distance between hosts = INTER_SCALE x hops (so intra-node is always cheaper)


def available() -> bool:
    return (SCOTCH_BIN / "gmap").exists() and (SCOTCH_BIN / "amk_grf").exists()


def _write_graph(path: Path, W: np.ndarray) -> None:
    """Symmetric integer weight matrix -> Scotch .grf (edge weights only)."""
    n = W.shape[0]
    rows = []
    narcs = 0
    for i in range(n):
        nb = np.flatnonzero(W[i])
        nb = nb[nb != i]
        narcs += len(nb)
        rows.append(f"{len(nb)}" + "".join(f"\t{int(W[i, j])}\t{j}" for j in nb))
    path.write_text(f"0\n{n}\t{narcs}\n0\t010\n" + "\n".join(rows) + "\n")


def _source_weights(comm: np.ndarray) -> np.ndarray:
    A = (comm + comm.T).astype(float)
    np.fill_diagonal(A, 0)
    if A.max() <= 0:
        return np.zeros(A.shape, dtype=np.int64)
    W = np.ceil(A / A.max() * 1_000_000).astype(np.int64)   # integer weights in [1, 1e6]
    W[A == 0] = 0
    return W


def _scotch_map(comm: np.ndarray, topo: Topology, slots: np.ndarray, metric: str = "hops") -> np.ndarray:
    """Map ranks onto the given slot list (host index of each slot). Returns slot index per rank."""
    T = len(slots)
    if T > MAX_TERMINALS:
        raise ValueError(f"Scotch: {T} candidate slots exceed the limit ({MAX_TERMINALS})")
    D = topo.distance(metric)
    D = (D + D.T) / 2
    if metric != "hops":
        D = D / D[D > 0].min()
    TD = np.rint(INTER_SCALE * D[np.ix_(slots, slots)]).astype(np.int64)
    TD[(TD < 1)] = 1                              # Scotch needs weights >= 1
    TD[slots[:, None] == slots[None, :]] = INTRA_NODE
    np.fill_diagonal(TD, 0)
    with tempfile.TemporaryDirectory(prefix="dtwin-scotch-") as tmp:
        tmp = Path(tmp)
        _write_graph(tmp / "tgt.grf", TD)
        _write_graph(tmp / "src.grf", _source_weights(comm))
        subprocess.run([str(SCOTCH_BIN / "amk_grf"), "tgt.grf", "tgt.tgt"], cwd=tmp, check=True,
                       capture_output=True)
        subprocess.run([str(SCOTCH_BIN / "gmap"), "src.grf", "tgt.tgt", "out.map", "-Cd"], cwd=tmp,
                       check=True, capture_output=True)
        lines = (tmp / "out.map").read_text().split("\n")
    n = int(lines[0])
    m = np.empty(comm.shape[0], dtype=np.int64)
    for ln in lines[1:1 + n]:
        v, t = ln.split()
        m[int(v)] = int(t)
    return m


def _repair(m_slot: np.ndarray, slots: np.ndarray, topo: Topology, metric: str = "hops") -> np.ndarray:
    """Slot index per rank -> host per rank, moving ranks of over-used slots to the nearest free slot."""
    used = np.zeros(len(slots), dtype=int)
    hosts = np.empty(len(m_slot), dtype=np.int64)
    D = topo.distance(metric)
    pending = []
    for r, s in enumerate(m_slot):
        if used[s] == 0:
            used[s] = 1
            hosts[r] = slots[s]
        else:
            pending.append((r, s))
    for r, s in pending:
        free = np.flatnonzero(used == 0)
        k = free[np.argmin(D[slots[s], slots[free]])]
        used[k] = 1
        hosts[r] = slots[k]
    return hosts


def _slots(capacity: np.ndarray, limit: int | None = None) -> np.ndarray:
    cap = capacity if limit is None else np.minimum(capacity, limit)
    return np.repeat(np.arange(len(cap)), cap)


def scotch_linear(comm, topo, capacity, rng=None, metric: str = "hops") -> np.ndarray:
    n = comm.shape[0]
    slots = _slots(capacity)[:n]
    if len(slots) < n:
        raise ValueError(f"Not enough slots: {n} ranks, {len(slots)} free slots")
    return _repair(_scotch_map(comm, topo, slots, metric), slots, topo, metric)


def scotch_free(comm, topo, capacity, rng=None, metric: str = "hops") -> np.ndarray:
    n = comm.shape[0]
    slots = _slots(capacity, limit=n)
    if len(slots) < n:
        raise ValueError(f"Not enough slots: {n} ranks, {len(slots)} free slots")
    return _repair(_scotch_map(comm, topo, slots, metric), slots, topo, metric)
