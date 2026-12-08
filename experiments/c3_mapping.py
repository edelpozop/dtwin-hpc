#!/usr/bin/env python3
"""Rank-to-core mapping tools (Scotch, TopoMatch) against the default order on the C3.

Mapping tools reorder the ranks of a job on the cores it already has, so that ranks that
exchange more bytes sit closer in the machine. They do not change the number of nodes or
of processes per node, which is what the twin chooses. This script measures what they
gain on the C3, with the same applications and inputs as the 512-process runs.

Steps (STEP=...):
  matrix   bytes exchanged between every pair of ranks, from the trace the twin uses
           (128 processes per node): point-to-point messages and the messages of the
           collectives on sub-communicators (expanded as in the replay). Collectives on
           MPI_COMM_WORLD are left out: they involve every rank whatever the order.
           Writes data/c3_comm_<app>.npz. Runs where the traces are (C3):
             SCRIPT=c3_mapping.py STEP=matrix sbatch c3/jobs/simulate.sbatch
  map      mappings of each placement with Scotch (gmap) and TopoMatch on the same tree
           description of the allocation; writes c3/mappings/<placement>/<mapper>-<app>.txt
           (one line per rank: index of its core in the tree order) and
           data/c3_mapping_metrics.csv (share of bytes between nodes / leaves, weighted cost).
  analyze  measured times of c3/jobs/mapping.sbatch (fase5-map-<placement>-<job>/times.csv)
           -> data/c3_mapping.csv and a summary.

Placements (the cores are those of the default runs; only the order of ranks changes):
  r128    128 per node on 4 nodes of one leaf: tree 4 nodes x 2 sockets x 8 CCDs x 8 cores
  r32l2   32 per node on 16 nodes, 8 on each of two leaves: tree 2 leaves x 8 nodes x
          2 sockets x 2 CCDs x 8 cores (the first 16 cores of each socket, as
          --map-by ppr:16:socket). Four leaves were not possible: in December 2026 only
          three nodes of leaf s3 were in service.
Tree weights follow the measured latencies (same CCD 1, other CCD 2, other socket 7,
other node 16, other leaf 32: the uplinks are oversubscribed 1.9:1).
The default order (identity) puts rank r on core r of the tree.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATOS = ROOT / "data"
MAPS = ROOT / "c3" / "mappings"
MED = Path(os.environ.get("MEAS_ROOT", ROOT / "measurements"))
STEP = os.environ.get("STEP", "map")
APPS = os.environ.get("APPS", "gromacs pennant quicksilver amg").split()
SCOTCH_BIN = Path(os.environ.get("SCOTCH_BIN", ROOT / "third_party/install/scotch/bin"))
TOPOMATCH = Path(os.environ.get("TOPOMATCH", ROOT / "third_party/install/topomatch/bin/mapping"))
A2A_BRUCK = 1024        # as C3_FACTORS["a2a_bruck"]

# (sizes from the root down, weights of each level): leaves of the tree = cores in rank order
TREES = {
    "r128": ([4, 2, 8, 8], [16, 7, 2, 1]),
    "r32l2": ([2, 8, 2, 2, 8], [32, 16, 7, 2, 1]),
}
MAPPERS = ["identity", "scotch", "topomatch"]
# trace of each application: (label, batches) as in experiments/c3_apps.py
TRACE_OF = {"quicksilver": ("r128t", ["h-"])}


def tleaf(name: str) -> str:
    sizes, w = TREES[name]
    return "tleaf " + str(len(sizes)) + "".join(f" {s} {c}" for s, c in zip(sizes, w))


def tree_cost(name: str) -> np.ndarray:
    """Weight of the lowest common level of every pair of leaves."""
    sizes, w = TREES[name]
    n = int(np.prod(sizes))
    C = np.zeros((n, n))
    idx = np.arange(n)
    span = n
    for s, c in zip(sizes, w):
        span //= s
        # pairs in different subtrees of this level that share the parent subtree
        par = idx // (span * s)
        sub = idx // span
        C[(par[:, None] == par[None, :]) & (sub[:, None] != sub[None, :])] = c
    return C


# ---------------------------------------------------------------------------
def step_matrix():
    sys.path.insert(0, str(ROOT / "experiments"))
    import c3_apps as f5   # noqa: E402  (trace lookup, MEAS_ROOT/TRACE_ROOT)
    from dtwin.traces import comm_profile   # noqa: E402
    for app in APPS:
        label, batches = TRACE_OF.get(app, ("r128", None))
        tr = f5.trace(app, label, batches)
        if tr is None:
            print(f"{app}: no trace", flush=True)
            continue
        p = comm_profile(tr, a2a_bruck=A2A_BRUCK, world_collectives=False)
        np.savez_compressed(DATOS / f"c3_comm_{app}.npz", bytes=p.bytes.astype(np.float64),
                            msgs=p.msgs.astype(np.float64))
        print(f"{app}: {tr.index}\n  {p.summary()}", flush=True)


# ---------------------------------------------------------------------------
# Options tried for each tool; the mapping with the lowest weighted cost on the tree is kept
# (the tools' own objective), as a careful user would do. Scotch: strict balance, quality
# strategy, quality with 5 % imbalance (repaired afterwards). TopoMatch: default, and
# without its topology optimization (-d).
SCOTCH_OPTS = [["-b0"], ["-b0", "-cq"], ["-b0.05", "-cq"]]
TOPOMATCH_OPTS = [[], ["-d"]]


def scotch_map(W: np.ndarray, tgt: str, tmp: Path, opts=("-b0",)) -> np.ndarray:
    from dtwin.scotch import _source_weights, _write_graph
    _write_graph(tmp / "src.grf", _source_weights(W))
    (tmp / "tgt.tgt").write_text(tgt + "\n")
    subprocess.run([str(SCOTCH_BIN / "gmap"), "src.grf", "tgt.tgt", "out.map", *opts], cwd=tmp,
                   check=True, capture_output=True)
    lines = (tmp / "out.map").read_text().split("\n")
    m = np.empty(W.shape[0], dtype=np.int64)
    for ln in lines[1:1 + int(lines[0])]:
        v, t = ln.split()
        m[int(v)] = int(t)
    return m


def topomatch_map(W: np.ndarray, tgt: str, tmp: Path, opts=()) -> np.ndarray:
    A = W + W.T
    np.fill_diagonal(A, 0)
    A = np.rint(A / max(A.max(), 1) * 1e6)          # integer affinities in [0, 1e6]
    np.savetxt(tmp / "com.mat", A, fmt="%d")
    (tmp / "tgt.tgt").write_text(tgt + "\n")
    out = subprocess.run([str(TOPOMATCH), "-t", "tgt.tgt", "-c", "com.mat", "-v", "0", *opts], cwd=tmp,
                         check=True, capture_output=True, text=True).stdout
    line = next(l for l in out.splitlines() if l.startswith("TopoMatch:"))
    perm = line.split(":", 1)[1].split(" : ")[0]          # "TopoMatch: 2,1,... : <cost>"
    return np.array([int(x) for x in perm.split(",")], dtype=np.int64)


def repair(m: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Move ranks that share a core to the nearest free core (Scotch may unbalance)."""
    used = np.zeros(len(m), dtype=bool)
    out = m.copy()
    dup = []
    for r, c in enumerate(m):
        if used[c]:
            dup.append(r)
        used[c] = True
    for r in dup:
        free = np.flatnonzero(~used)
        k = free[np.argmin(C[m[r], free])]
        out[r], used[k] = k, True
    return out


def metrics(W: np.ndarray, m: np.ndarray, name: str, C: np.ndarray) -> dict:
    sizes, _ = TREES[name]
    per_node = int(np.prod(sizes[-3:]))                       # sockets x CCDs x cores
    per_leaf = per_node * (sizes[1] if name == "r32l2" else sizes[0])
    A = W + W.T
    node = m // per_node
    leaf = m // per_leaf if name == "r32l2" else np.zeros_like(m)
    tot = A.sum() / 2
    inter_node = A[node[:, None] != node[None, :]].sum() / 2
    inter_leaf = A[leaf[:, None] != leaf[None, :]].sum() / 2
    cost = (A * C[np.ix_(m, m)]).sum() / 2
    return {"inter_node_pct": 100 * inter_node / tot, "inter_leaf_pct": 100 * inter_leaf / tot,
            "cost": cost}


def step_map():
    rows = []
    for name in TREES:
        C = tree_cost(name)
        tgt = tleaf(name)
        (MAPS / name).mkdir(parents=True, exist_ok=True)
        for app in APPS:
            f = DATOS / f"c3_comm_{app}.npz"
            if not f.exists():
                print(f"{app}: no matrix ({f.name})")
                continue
            W = np.load(f)["bytes"]
            n = W.shape[0]
            assert n == C.shape[0], (app, n, C.shape)
            base = None
            for mapper in MAPPERS:
                if mapper == "identity":
                    m, opts = np.arange(n), []
                else:
                    fn, variants = ((scotch_map, SCOTCH_OPTS) if mapper == "scotch"
                                    else (topomatch_map, TOPOMATCH_OPTS))
                    best = None
                    for o in variants:
                        with tempfile.TemporaryDirectory(prefix="dtwin-map-") as tmp:
                            mm = repair(fn(W, tgt, Path(tmp), o), C)
                        c = metrics(W, mm, name, C)["cost"]
                        if best is None or c < best[0]:
                            best = (c, mm, o)
                    _, m, opts = best
                assert sorted(m) == list(range(n)), (app, mapper)
                (MAPS / name / f"{mapper}-{app}.txt").write_text("".join(f"{c}\n" for c in m))
                x = metrics(W, m, name, C)
                base = base or x["cost"]
                rows.append({"placement": name, "app": app, "mapper": mapper, "options": " ".join(opts),
                             "inter_node_pct": round(x["inter_node_pct"], 2),
                             "inter_leaf_pct": round(x["inter_leaf_pct"], 2),
                             "cost_rel": round(x["cost"] / base, 4)})
                print(f"{name:7s} {app:12s} {mapper:10s} {' '.join(opts):10s} between nodes {x['inter_node_pct']:5.1f} %  "
                      f"between leaves {x['inter_leaf_pct']:5.1f} %  cost {x['cost'] / base:.3f}")
    with open(DATOS / "c3_mapping_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
def step_analyze():
    runs = {}
    for d in sorted(MED.glob("fase5-map-*")):
        f = d / "times.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(open(f)):
            if r["time_s"] in ("", "NA"):
                continue
            runs.setdefault((r["placement"], r["app"], r["mapper"]), []).append(float(r["time_s"]))
    if not runs:
        print(f"no runs in {MED}/fase5-map-*")
        return
    rows = []
    for (pl, app) in sorted({(k[0], k[1]) for k in runs}):
        base = runs.get((pl, app, "identity"))
        for mapper in MAPPERS:
            v = runs.get((pl, app, mapper))
            if not v:
                continue
            gain = 100 * (min(v) / min(base) - 1) if base else np.nan
            rows.append({"placement": pl, "app": app, "mapper": mapper, "reps": len(v),
                         "best_s": round(min(v), 3), "mean_s": round(float(np.mean(v)), 3),
                         "vs_identity_pct": round(gain, 1)})
            print(f"{pl:7s} {app:12s} {mapper:10s} best {min(v):8.2f} s  mean {np.mean(v):8.2f} s  "
                  f"({len(v)} reps)  vs default {gain:+6.1f} %")
    with open(DATOS / "c3_mapping.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    {"matrix": step_matrix, "map": step_map, "analyze": step_analyze}[STEP]()
