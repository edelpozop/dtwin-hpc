"""Physical view of the cluster: distance matrices between hosts.

Runs the C++ tool ``route_matrix`` (tools/) on the platform and caches the
result in ``<platform>.topo.npz``.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Topology:
    hosts: list[str]
    cores: np.ndarray        # (M,) cores per host
    hops: np.ndarray         # (M, M) number of links on the route
    latency: np.ndarray      # (M, M) accumulated route latency (s)
    bandwidth: np.ndarray    # (M, M) bandwidth of the bottleneck link (B/s)
    platform: str = ""        # XML file it was extracted from (needed for link-level routes)

    @property
    def num_hosts(self) -> int:
        return len(self.hosts)

    def distance(self, metric: str = "hops") -> np.ndarray:
        """Per-byte/per-message cost matrix used by the mappers."""
        if metric == "hops":
            return self.hops.astype(float)
        if metric == "latency":
            return self.latency
        if metric == "inv_bw":
            with np.errstate(divide="ignore"):
                d = 1.0 / self.bandwidth
            d[~np.isfinite(d)] = 0.0
            return d
        raise ValueError(metric)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, hosts=np.array(self.hosts), cores=self.cores, hops=self.hops,
                            latency=self.latency, bandwidth=self.bandwidth)

    @classmethod
    def load(cls, path: Path) -> "Topology":
        z = np.load(path)
        return cls([str(h) for h in z["hosts"]], z["cores"], z["hops"], z["latency"], z["bandwidth"])


def _parse(text: str) -> Topology:
    lines = text.splitlines()
    n = int(lines[0])
    hosts, cores = [], []
    for ln in lines[1:1 + n]:
        name, c = ln.split()
        hosts.append(name)
        cores.append(int(c))
    data = np.loadtxt(lines[1 + n:], dtype=float).reshape(-1, 5)
    i, j = data[:, 0].astype(int), data[:, 1].astype(int)
    hops = np.zeros((n, n), dtype=np.int32)
    lat = np.zeros((n, n))
    bw = np.full((n, n), np.inf)
    hops[i, j] = data[:, 2]
    lat[i, j] = data[:, 3]
    bw[i, j] = data[:, 4]
    return Topology(hosts, np.array(cores), hops, lat, bw)


@dataclass
class Routes:
    """Link-level routes: the links used to go from host i to host j."""
    ptr: np.ndarray        # (M*M+1,) CSR pointers; route (i,j) is idx[ptr[i*M+j]:ptr[i*M+j+1]]
    idx: np.ndarray        # link ids
    bw: np.ndarray         # (L,) bandwidth of each link (B/s)
    fatpipe: np.ndarray    # (L,) 1 if the link is not shared (FATPIPE: loopbacks)
    M: int

    def route(self, i: int, j: int) -> np.ndarray:
        k = i * self.M + j
        return self.idx[self.ptr[k]:self.ptr[k + 1]]

    @property
    def num_links(self) -> int:
        return len(self.bw)

    def incidence(self, src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For flows src[f] -> dst[f]: (flow index, link id) of every (flow, link) pair."""
        k = src * self.M + dst
        start, end = self.ptr[k], self.ptr[k + 1]
        lens = end - start
        flow = np.repeat(np.arange(len(k)), lens)
        offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        return flow, self.idx[np.repeat(start, lens) + offs]


def load_routes(platform: str | Path, use_cache: bool = True) -> Routes:
    """Link-level routes of a platform (runs route_matrix with DTWIN_LINKS=1, cached)."""
    import os
    platform = Path(platform).resolve()
    cache = platform.with_suffix(".links.npz")
    if use_cache and cache.exists() and cache.stat().st_mtime >= platform.stat().st_mtime:
        z = np.load(cache)
        return Routes(z["ptr"], z["idx"], z["bw"], z["fatpipe"], int(z["M"]))
    out = subprocess.run([str(config.ROUTE_MATRIX), str(platform), "--log=root.thres:critical"],
                         capture_output=True, text=True, check=True, env={**os.environ, "DTWIN_LINKS": "1"})
    lines = out.stdout.splitlines()
    m = int(lines[0])
    k = next(i for i, ln in enumerate(lines) if ln.startswith("LINKS "))
    nl = int(lines[k].split()[1])
    ld = np.array([ln.split() for ln in lines[k + 1:k + 1 + nl]], dtype=float).reshape(-1, 3)
    lens, idx = [], []
    for ln in lines[k + 1 + nl:k + 1 + nl + m * m]:
        t = ln.split()
        lens.append(int(t[0]))
        idx.extend(int(x) for x in t[1:])
    ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    r = Routes(ptr, np.array(idx, dtype=np.int64), ld[:, 1], ld[:, 2].astype(np.int8), m)
    if use_cache:
        np.savez_compressed(cache, ptr=r.ptr, idx=r.idx, bw=r.bw, fatpipe=r.fatpipe, M=m)
    return r


def load_topology(platform: str | Path, use_cache: bool = True) -> Topology:
    platform = Path(platform).resolve()
    cache = platform.with_suffix(".topo.npz")
    if use_cache and cache.exists() and cache.stat().st_mtime >= platform.stat().st_mtime:
        topo = Topology.load(cache)
        topo.platform = str(platform)
        return topo
    if not config.ROUTE_MATRIX.exists():
        raise FileNotFoundError(f"{config.ROUTE_MATRIX} no existe. Ejecuta `make tools`.")
    out = subprocess.run([str(config.ROUTE_MATRIX), str(platform), "--log=root.thres:critical"],
                         capture_output=True, text=True, check=True)
    topo = _parse(out.stdout)
    topo.platform = str(platform)
    if use_cache:
        topo.save(cache)
    return topo
