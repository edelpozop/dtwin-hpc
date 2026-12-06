"""Reference mappers (baselines) and the hop-bytes cost function.

A *mapping* is a vector ``m`` of length N where ``m[i]`` is the index of the
physical host (in ``Topology.hosts``) that runs MPI rank ``i``.
``capacity[h]`` is the number of free slots on host h (0 = busy with another
job), which allows modelling a fragmented cluster as in production.

Baselines:
  linear       fills the free hosts in order (≈ Slurm's default block policy)
  round_robin  distributes cyclically (≈ distribution=cyclic)
  random       random choice among the free slots
  greedy       topology-aware heuristic: places the most communicating ranks
               first, each on the free host that minimizes hop-bytes
  greedy_swap  greedy + local search by pairwise swaps

These baselines are the yardstick for the RL agent (Phase 2): the agent must
at least beat ``greedy_swap``.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .topology import Topology


def default_capacity(topo: Topology, ranks_per_host: int | None = None) -> np.ndarray:
    if ranks_per_host is None:
        return topo.cores.astype(int).copy()
    return np.full(topo.num_hosts, ranks_per_host, dtype=int)


def fragment(capacity: np.ndarray, occupied_frac: float, rng: np.random.Generator) -> np.ndarray:
    """Randomly mark a fraction of hosts as busy (simulates other jobs)."""
    cap = capacity.copy()
    k = int(round(occupied_frac * len(cap)))
    cap[rng.choice(len(cap), size=k, replace=False)] = 0
    return cap


def hop_bytes(comm: np.ndarray, dist: np.ndarray, m: np.ndarray) -> float:
    """Σ_ij comm[i,j] · dist[m_i, m_j]. Cheap, static proxy of the network cost."""
    return float((comm * dist[np.ix_(m, m)]).sum())


def _check(n: int, capacity: np.ndarray) -> None:
    if capacity.sum() < n:
        raise ValueError(f"Not enough slots: {n} ranks, {capacity.sum()} free slots")


def linear(comm, topo, capacity, rng=None) -> np.ndarray:
    n = comm.shape[0]
    _check(n, capacity)
    slots = np.repeat(np.arange(len(capacity)), capacity)
    return slots[:n].copy()


def round_robin(comm, topo, capacity, rng=None) -> np.ndarray:
    n = comm.shape[0]
    _check(n, capacity)
    cap = capacity.copy()
    free = np.flatnonzero(cap)
    m, k = [], 0
    while len(m) < n:
        h = free[k % len(free)]
        if cap[h] > 0:
            m.append(h)
            cap[h] -= 1
        k += 1
    return np.array(m)


def random(comm, topo, capacity, rng=None) -> np.ndarray:
    n = comm.shape[0]
    _check(n, capacity)
    rng = rng or np.random.default_rng()
    slots = np.repeat(np.arange(len(capacity)), capacity)
    return rng.permutation(slots)[:n]


def greedy(comm, topo, capacity, rng=None, metric: str = "hops") -> np.ndarray:
    n = comm.shape[0]
    _check(n, capacity)
    A = comm + comm.T
    D = topo.distance(metric)
    D = (D + D.T) / 2
    cap = capacity.copy()
    m = np.full(n, -1)
    placed = np.zeros(n, dtype=bool)

    # First rank: the one with the most traffic, on the most "central" free host
    first = int(np.argmax(A.sum(1)))
    free = np.flatnonzero(cap)
    centrality = D[np.ix_(free, free)].sum(1)
    h0 = int(free[np.argmin(centrality)])
    m[first], placed[first] = h0, True
    cap[h0] -= 1

    for _ in range(n - 1):
        # next rank: highest affinity with the ranks already placed (tie-break: total traffic)
        aff = A[:, placed].sum(1) + 1e-9 * A.sum(1)
        aff[placed] = -1
        r = int(np.argmax(aff))
        free = np.flatnonzero(cap > 0)
        cost = D[np.ix_(free, m[placed])] @ A[r, placed]
        h = int(free[np.argmin(cost)])
        m[r], placed[r] = h, True
        cap[h] -= 1
    return m


def swap_refine(m: np.ndarray, comm: np.ndarray, D: np.ndarray, capacity: np.ndarray,
                max_rounds: int = 20) -> np.ndarray:
    """2-opt local search: swaps pairs of ranks (or moves one to a free slot) while hop-bytes decreases."""
    m = m.copy()
    A = comm + comm.T
    np.fill_diagonal(A, 0)
    D = (D + D.T) / 2        # routes may be asymmetric (Dragonfly); the heuristic uses the mean
    n = len(m)
    idx = np.arange(n)
    used = np.bincount(m, minlength=len(capacity))
    C = D[:, m] @ A          # C[h, j] = cost of rank j if it were on host h (everything else fixed)
    eps = 1e-12 * max(A.sum(), 1.0)
    for _ in range(max_rounds):
        improved = False
        for i in range(n):
            ci = C[:, i]
            # 1) move rank i to a host with a free slot
            free = np.flatnonzero(used < capacity)
            if len(free):
                h = free[np.argmin(ci[free])]
                if ci[h] < ci[m[i]] - eps:
                    used[m[i]] -= 1; used[h] += 1; m[i] = h
                    C = D[:, m] @ A
                    improved = True
                    continue
            # 2) swap i with another rank j. Naively adding the changes of i and j
            #    subtracts twice the (i,j) pair term, which does not actually change:
            #    this is corrected by adding 2·A[i,j]·D[m_i,m_j].
            delta = (ci[m] - ci[m[i]]) + (C[m[i], :] - C[m, idx]) + 2 * A[i] * D[m[i], m]
            delta[i] = 0
            j = int(np.argmin(delta))
            if delta[j] < -eps:
                m[i], m[j] = m[j], m[i]
                C = D[:, m] @ A
                improved = True
        if not improved:
            break
    return m


def greedy_swap(comm, topo, capacity, rng=None, metric: str = "hops") -> np.ndarray:
    m = greedy(comm, topo, capacity, rng, metric)
    return swap_refine(m, comm, topo.distance(metric), capacity)


# ---------------------------------------------------------------------------
# Congestion-aware mapping (in the spirit of Hoefler & Snir, ICS 2011)
# ---------------------------------------------------------------------------
# Instead of hop-bytes (sum of bytes x distance), these mappers minimize the
# load of the most loaded network link, load = bytes crossing the link / its
# bandwidth, using the real link-level routes of the platform. Loopback
# (FATPIPE, intra-host) links are not counted.

def _routes(topo: Topology):
    from .topology import load_routes
    if not topo.platform:
        raise ValueError("congestion mappers need Topology.platform (use load_topology)")
    return load_routes(topo.platform)


def link_loads(comm: np.ndarray, m: np.ndarray, routes) -> np.ndarray:
    """Seconds of transfer each link would need for all the job's traffic (bytes / bandwidth)."""
    src, dst = np.nonzero(comm)
    keep = m[src] != m[dst]
    src, dst = src[keep], dst[keep]
    flow, link = routes.incidence(m[src], m[dst])
    load = np.bincount(link, weights=comm[src, dst][flow], minlength=routes.num_links) / routes.bw
    load[routes.fatpipe == 1] = 0.0
    return load


def congestion(comm: np.ndarray, m: np.ndarray, routes) -> float:
    return float(link_loads(comm, m, routes).max())


def _cong_cost(load: np.ndarray) -> float:
    # lexicographic-ish: maximum first, then the sum of squares to break ties smoothly
    return float(load.max()) + 1e-6 * float((load ** 2).sum()) / max(float(load.max()), 1e-30)


def greedy_congestion(comm, topo, capacity, rng=None) -> np.ndarray:
    """Greedy placement (same rank order as `greedy`) choosing for each rank the free host
    that minimizes the maximum link load given the ranks already placed."""
    n = comm.shape[0]
    _check(n, capacity)
    R = _routes(topo)
    A = comm + comm.T
    cap = capacity.copy()
    m = np.full(n, -1)
    placed = np.zeros(n, dtype=bool)
    load = np.zeros(R.num_links)
    shared = R.fatpipe == 0
    inv_bw = np.where(shared, 1.0 / R.bw, 0.0)
    D = topo.distance()
    D = (D + D.T) / 2

    first = int(np.argmax(A.sum(1)))
    free = np.flatnonzero(cap)
    h0 = int(free[np.argmin(D[np.ix_(free, free)].sum(1))])
    m[first], placed[first] = h0, True
    cap[h0] -= 1
    for _ in range(n - 1):
        aff = A[:, placed].sum(1) + 1e-9 * A.sum(1)
        aff[placed] = -1
        r = int(np.argmax(aff))
        partners = np.flatnonzero(placed & (A[r] > 0))
        free = np.flatnonzero(cap > 0)
        best, best_cost, best_add = None, np.inf, None
        for h in free:
            add = np.zeros(R.num_links)
            if len(partners):
                ph = m[partners]
                # r -> partners and partners -> r, each with its own bytes and route
                for src, dst, w in ((np.full(len(ph), h), ph, comm[r, partners]),
                                    (ph, np.full(len(ph), h), comm[partners, r])):
                    sel = (src != dst) & (w > 0)
                    if sel.any():
                        f, l = R.incidence(src[sel], dst[sel])
                        add += np.bincount(l, weights=w[sel][f], minlength=R.num_links)
            new = load + add * inv_bw
            cost = _cong_cost(new) + 1e-9 * float(D[h, m[partners]] @ A[r, partners]) if len(partners) else \
                float(D[h, m[placed]].sum())
            if cost < best_cost:
                best, best_cost, best_add = h, cost, add
        m[r], placed[r] = best, True
        cap[best] -= 1
        if best_add is not None:
            load += best_add * inv_bw
    return m


def congestion_swap(comm, topo, capacity, rng=None, max_rounds: int = 5, max_evals: int = 20000) -> np.ndarray:
    """greedy_congestion followed by a local search (moves to free slots and pairwise swaps)
    that accepts a change only if it lowers the maximum link load."""
    R = _routes(topo)
    m = greedy_congestion(comm, topo, capacity, rng)
    n = len(m)
    used = np.bincount(m, minlength=len(capacity))
    cur = _cong_cost(link_loads(comm, m, R))
    evals = 0
    for _ in range(max_rounds):
        improved = False
        # focus on the ranks that touch the most loaded link
        load = link_loads(comm, m, R)
        hot = int(np.argmax(load))
        src, dst = np.nonzero(comm)
        sel = m[src] != m[dst]
        f, l = R.incidence(m[src[sel]], m[dst[sel]])
        on_hot = np.unique(np.concatenate([src[sel][f[l == hot]], dst[sel][f[l == hot]]]))
        for i in on_hot:
            cands = [("move", h) for h in np.flatnonzero(used < capacity)] + \
                    [("swap", j) for j in range(n) if m[j] != m[i]]
            for kind, x in cands:
                if evals >= max_evals:
                    break
                trial = m.copy()
                if kind == "move":
                    trial[i] = x
                else:
                    trial[i], trial[x] = m[x], m[i]
                c = _cong_cost(link_loads(comm, trial, R))
                evals += 1
                if c < cur - 1e-12:
                    if kind == "move":
                        used[m[i]] -= 1
                        used[x] += 1
                    m, cur, improved = trial, c, True
                    break
        if not improved or evals >= max_evals:
            break
    return m


def _scotch(name):
    def run(comm, topo, capacity, rng=None):
        from . import scotch
        return getattr(scotch, name)(comm, topo, capacity, rng)
    run.__name__ = name
    return run


MAPPERS: dict[str, Callable] = {
    "linear": linear,
    "round_robin": round_robin,
    "random": random,
    "greedy": greedy,
    "greedy_swap": greedy_swap,
    "congestion": greedy_congestion,
    "congestion_swap": congestion_swap,
    "scotch_linear": _scotch("scotch_linear"),
    "scotch": _scotch("scotch_free"),
}


def to_hosts(m: np.ndarray, topo: Topology) -> list[str]:
    return [topo.hosts[h] for h in m]
