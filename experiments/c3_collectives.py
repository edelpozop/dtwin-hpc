"""Collectives on C3: OSU measurements against the model.

Reads c3/results/coll-<job> (c3/jobs/coll.sbatch): osu_allreduce (float), osu_alltoall,
osu_bcast and osu_allgather with (256,128) (256,32) (256,8) (1024,128) (1024,32)
processes / processes per node, with the collectives of HPC-X (UCC) and, for allreduce
and alltoall, with Open MPI's (tuned). Simulates every collective in isolation (TI traces
with REPS repetitions separated by barriers) on the c3-uc3m model with C3_FACTORS and each
candidate SMPI algorithm (ALGS), to choose the one that best reproduces UCC.
smpi/coll-selector:ompi is not used: in SMPI 4.1 replay some of the algorithms it selects
(bcast ompi_split_bintree) end with "free(): invalid pointer", like the SMP_*, mvapich2
and arrival_pattern_aware ones.

Outputs: data/c3_collectives.csv, results/tables/c3_collectives.tex.
Usage: .venv/bin/python experiments/c3_collectives.py
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dtwin.platforms import C3_FACTORS, preset  # noqa: E402
from dtwin.simulate import simulate  # noqa: E402
from dtwin.traces import Trace  # noqa: E402
from dtwin.workloads import BYTE  # noqa: E402

DATOS, TABLAS = ROOT / "data", ROOT / "results" / "tables"
for _d in (TABLAS,):
    _d.mkdir(parents=True, exist_ok=True)
MED = sorted((ROOT / "measurements").glob("coll-*"))[-1]
TR = (ROOT / "traces" / "c3coll").resolve()
CONFIGS = [(256, 128), (256, 32), (256, 8), (1024, 128), (1024, 32)]
SIZES = {"allreduce": [4, 64, 1024, 16384, 262144, 4194304], "bcast": [4, 64, 1024, 16384, 262144, 4194304],
         "alltoall": [4, 64, 1024, 16384, 65536], "allgather": [4, 64, 1024, 16384, 65536]}
STACKS = {"allreduce": ["ucc", "tuned"], "alltoall": ["ucc", "tuned"], "bcast": ["ucc"], "allgather": ["ucc"]}
ALGS = {"allreduce": ["redbcast", "rdb", "lr", "rab_rdb", "ompi_ring_segmented", "mvapich2_rs"],
        "alltoall": ["pair", "ring", "bruck"],
        "bcast": ["binomial_tree", "scatter_rdb_allgather", "scatter_LR_allgather", "ompi_pipeline", "flattree"],
        "allgather": ["rdb", "ring", "bruck", "pair"]}
REPS = 3
WORKERS = 16


def osu(coll, stack, np_, r) -> dict[int, float]:
    f = MED / f"{coll}-{stack}-{np_}-{r}.txt"
    out = {}
    if f.exists():
        for ln in f.read_text().splitlines():
            p = ln.split()
            if len(p) >= 2 and p[0].isdigit():
                out[int(p[0])] = float(p[1]) * 1e-6
    return out


def action(coll, rank, size):
    if coll == "allreduce":
        return f"{rank} allreduce {max(size // 4, 1)} {max(size // 4, 1)} 5"   # floats, one flop each
    if coll == "bcast":
        return f"{rank} bcast {size} 0 {BYTE}"
    return f"{rank} {coll} {size} {size} {BYTE} {BYTE}"


FLOAT = 5   # SMPI datatype id of MPI_FLOAT


def trace(coll, np_, size) -> Trace:
    d = TR / f"{coll}-{np_}-{size}"
    idx = d / "trace.idx"
    if not idx.exists():
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for r in range(np_):
            lines = [f"{r} init"] + [x for _ in range(REPS) for x in (action(coll, r, size), f"{r} barrier")]
            p = d / f"rank-{r}.txt"
            p.write_text("\n".join(lines + [f"{r} finalize"]) + "\n")
            files.append(str(p))
        idx.write_text("\n".join(files) + "\n")
    return Trace(idx, np_)


def main():
    DATOS.mkdir(parents=True, exist_ok=True)
    plat = ROOT / "platforms" / "coll-c3-uc3m.xml"
    preset("c3-uc3m").write(plat)
    # time of the barriers alone, to subtract
    jobs, keys = [], []
    for coll, sizes in SIZES.items():
        for np_, r in CONFIGS:
            meas = {st: osu(coll, st, np_, r) for st in STACKS[coll]}
            for s in sizes:
                if not any(s in m for m in meas.values()):
                    continue
                if coll == "alltoall" and np_ == 1024 and s > 16384:
                    continue          # 1024^2 flows of 64 kB: too slow to simulate, and not measured
                for alg in ALGS[coll]:
                    jobs.append((trace(coll, np_, s), np_, r, (f"--cfg=smpi/{coll}:{alg}",)))
                    keys.append((coll, np_, r, s, alg))
    for np_, r in CONFIGS:
        d = TR / f"barrier-{np_}"
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for k in range(np_):
            p = d / f"rank-{k}.txt"
            p.write_text("\n".join([f"{k} init"] + [f"{k} barrier"] * REPS + [f"{k} finalize"]) + "\n")
            files.append(str(p))
        (d / "trace.idx").write_text("\n".join(files) + "\n")
        jobs.append((Trace(d / "trace.idx", np_), np_, r, ()))
        keys.append(("barrier", np_, r, 0, ""))
    print(f"{len(jobs)} simulaciones")
    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(lambda j: simulate(j[0], plat, [f"node-{i // j[2]}" for i in range(j[1])],
                                             extra_cfg=j[3], factors=C3_FACTORS, timeout=900), jobs))
    sim = {k: (x.makespan if x.ok else np.nan) for k, x in zip(keys, res)}
    bad = [k for k, x in zip(keys, res) if not x.ok]
    if bad:
        print(f"{len(bad)} simulations failed or timed out, e.g. {bad[:4]}")
    rows = []
    for (coll, np_, r, s, alg), t in sim.items():
        if coll == "barrier":
            continue
        t = (t - sim[("barrier", np_, r, 0, "")]) / REPS
        rows.append([coll, np_, r, s, alg, t] + [osu(coll, st, np_, r).get(s, np.nan) for st in ("ucc", "tuned")])
    with open(DATOS / "c3_collectives.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["colectiva", "procesos", "procesos_por_nodo", "bytes", "algoritmo", "simulado_s", "ucc_s",
                    "tuned_s"])
        w.writerows(rows)
    report(rows)


def report(rows):
    """Per collective and algorithm: median |relative error| against UCC over all sizes and
    configurations (and against tuned when measured); the best algorithm is highlighted."""
    def rel(sim, med):
        return abs(sim - med) / med
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"Collective & SMPI algorithm & Error vs. UCC & Error vs. tuned & Cases \\", r"\midrule"]
    best = {}
    for coll in SIZES:
        stats = {}
        for alg in ALGS[coll]:
            xs = [x for x in rows if x[0] == coll and x[4] == alg and not np.isnan(x[5])]
            u = [rel(x[5], x[6]) for x in xs if not np.isnan(x[6])]
            t = [rel(x[5], x[7]) for x in xs if not np.isnan(x[7])]
            stats[alg] = (100 * np.median(u) if u else np.nan, 100 * np.median(t) if t else np.nan, len(u))
        best[coll] = min((a for a in stats if not np.isnan(stats[a][0])), key=lambda a: stats[a][0])
        for alg, (u, t, n) in stats.items():
            name = alg.replace("_", r"\_")
            name = f"\\textbf{{{name}}}" if alg == best[coll] else name
            ts = "--" if np.isnan(t) else f"{t:.0f}\\,\\%"
            us = "--" if np.isnan(u) else f"{u:.0f}\\,\\%"
            lines.append(f"{coll} & {name} & {us} & {ts} & {n} \\\\")
            print(f"{coll:<10} {alg:<24} mediana |error| UCC {us:>8}  tuned {ts:>8}  ({n} casos)")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (TABLAS / "c3_collectives.tex").write_text("\n".join(lines).replace("\\,\\%", "\\,\\%") + "\n")
    print("\nbest algorithm per collective:", best)
    for coll, alg in best.items():
        print(f"\n{coll} with {alg}: simulated / UCC (us)")
        for np_, r in CONFIGS:
            xs = sorted((x for x in rows if x[0] == coll and x[4] == alg and x[1] == np_ and x[2] == r),
                        key=lambda x: x[3])
            print(f"  {np_:>5} x{r:<4} " + "  ".join(f"{x[3]}B {x[5] * 1e6:.0f}/{x[6] * 1e6:.0f}" for x in xs))


if __name__ == "__main__":
    main()
