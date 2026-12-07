"""Phase 2b on C3: saturation measurements against the model.

  1. Uplinks between leaves: k pairs from s0 to s4 at once (osu_mbw_mr, 4 MB, 64
     messages in flight per pair; the pairs synchronise every iteration, so the slowest
     one sets the pace). Model variants:
       - aggregated: one link per leaf with the capacity of its 7 cables (c3-uc3m v1);
       - cables, D-mod-K: every cable separately, destination j always through cable
         (position of j in its leaf) mod 7;
       - cables, random: 20 random assignments of destinations to cables, to give the
         possible range without the real routing tables (not available to users).
  2. Memory inside the node: k pairs of processes on one node (osu_mbw_mr, 1 MB), without
     and with one shared link per node (node_mem_bw) for the internal traffic.

Outputs: data/c3_uplinks.csv`, `c3_node_memory.csv, results/tables/c3_uplinks.tex`, `c3_node_memory.tex,
results/figures/c3_uplinks_node.pdf.
Usage: .venv/bin/python experiments/c3_uplinks_node.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from c3_calibration import TR, run, write_trace  # noqa: E402
from dtwin.platforms import C3_CABLES, C3_FACTORS, C3_NODE_MEM_BW, preset  # noqa: E402
from dtwin.workloads import BYTE  # noqa: E402

DATOS, TABLAS, FIGS = ROOT / "data", ROOT / "results" / "tables", ROOT / "results" / "figures"
for _d in (TABLAS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
MED = ROOT / "measurements"
UPLINK = sorted(MED.glob("net-uplink-*"))[-1]
NODE = sorted(MED.glob("net-node-*"))[-1]
WINDOW, ITERS = 64, 3
CROSS_K = [1, 4, 8, 10, 12, 14, 16, 18, 20]
INTRA_K = [1, 2, 4, 8, 16, 32, 64]
SEEDS = range(20)
S0, S4 = 0, 62          # first host of leaves s0 and s4 in the model


def mbw_trace(k: int, size: int, out: Path) -> Trace:  # noqa: F821
    """osu_mbw_mr: rank i (i < k) posts WINDOW isends to i+k, the receiver WINDOW irecvs,
    then a 4-byte ack; a barrier between iterations keeps the pairs in lockstep."""
    ranks = []
    for r in range(2 * k):
        lines = []
        for _ in range(ITERS):
            if r < k:
                lines += [f"{r} isend {r + k} 0 {size} {BYTE}"] * WINDOW + [f"{r} waitall {WINDOW}",
                                                                             f"{r} recv {r + k} 1 4 {BYTE}"]
            else:
                lines += [f"{r} irecv {r - k} 0 {size} {BYTE}"] * WINDOW + [f"{r} waitall {WINDOW}",
                                                                             f"{r} send {r - k} 1 4 {BYTE}"]
            lines.append(f"{r} barrier")
        ranks.append(lines)
    return write_trace(out, ranks)


def measured(dirpath: Path, prefix: str, ks, size: int) -> dict[int, float]:
    out = {}
    for k in ks:
        for ln in (dirpath / f"{prefix}_{k}.txt").read_text().splitlines():
            if ln.startswith(f"{size} ") or ln.startswith(f"{size}\t"):
                out[k] = float(ln.split()[1]) / 1e3
    return out


def platform(name: str, **kw) -> Path:
    tag = "-".join(f"{k}{v}" for k, v in kw.items() if k != "cables") or "base"
    if "cables" in kw:
        tag += "-cables"
    p = ROOT / "platforms" / f"{name}-{tag}.xml"
    preset(name, **kw).write(p)
    return p


def main():
    for d in (DATOS, TABLAS, FIGS):
        d.mkdir(parents=True, exist_ok=True)
    size = 4 << 20
    mc = measured(UPLINK, "cross", CROSS_K, size)
    traces = {k: mbw_trace(k, size, TR / f"mbw-{k}-{size}") for k in CROSS_K}
    variants = {"agregado": platform("c3-uc3m", cables="", node_mem_bw=""),
                "cables D-mod-K": platform("c3-uc3m", cables=C3_CABLES, route_seed=-1)}
    variants.update({f"random {s}": platform("c3-uc3m", cables=C3_CABLES, route_seed=s) for s in SEEDS})
    jobs, keys = [], []
    for vn, p in variants.items():
        for k in CROSS_K:
            hosts = [f"node-{S0 + i}" for i in range(k)] + [f"node-{S4 + i}" for i in range(k)]
            jobs.append((traces[k], p, hosts, (), C3_FACTORS))
            keys.append((vn, k))
    sim = {key: k * WINDOW * ITERS * size / r.makespan / 1e9 for key, r, k in
           zip(keys, run(jobs), [k for _, k in keys])}
    rows = []
    for k in CROSS_K:
        rnd = [sim[(f"random {s}", k)] for s in SEEDS]
        rows.append([k, mc[k], sim[("agregado", k)], sim[("cables D-mod-K", k)], min(rnd), float(np.median(rnd)),
                     max(rnd)])
        print(f"cross k={k:2d} measured {mc[k]:6.1f}  aggregated {rows[-1][2]:6.1f}  D-mod-K {rows[-1][3]:6.1f}  "
              f"random {rows[-1][4]:6.1f}-{rows[-1][6]:6.1f} (median {rows[-1][5]:6.1f})")
    with open(DATOS / "c3_uplinks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pares", "medido", "agregado", "dmodk", "aleatorio_min", "aleatorio_mediana", "aleatorio_max"])
        w.writerows(rows)

    # --- intra-node -----------------------------------------------------------------------
    size_i = 1 << 20
    mi = measured(NODE, "intra", INTRA_K, size_i)
    ivar = {"without shared memory": platform("c3-uc3m", cables="", node_mem_bw=""),
            "with shared memory": platform("c3-uc3m", node_mem_bw=C3_NODE_MEM_BW, cables=C3_CABLES)}
    jobs, keys = [], []
    for vn, p in ivar.items():
        for k in INTRA_K:
            jobs.append((mbw_trace(k, size_i, TR / f"mbw-{k}-{size_i}"), p, ["node-0"] * (2 * k), (), C3_FACTORS))
            keys.append((vn, k))
    isim = {key: key[1] * WINDOW * ITERS * size_i / r.makespan / 1e9 for key, r in zip(keys, run(jobs))}
    irows = []
    for k in INTRA_K:
        irows.append([k, mi[k], isim[("without shared memory", k)], isim[("with shared memory", k)]])
        print(f"intra k={k:2d} measured {mi[k]:6.1f}  without {irows[-1][2]:6.1f}  with {irows[-1][3]:6.1f} GB/s")
    with open(DATOS / "c3_node_memory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pares", "medido", "sin_memoria", "con_memoria"])
        w.writerows(irows)
    tables(rows, irows)
    figure(rows, irows)


def pct(sim, med):
    return f"{100 * (sim - med) / med:+.0f}\\,\\%"


def tables(rows, irows):
    t = [r"\begin{tabular}{rrrrrr}", r"\toprule",
         r"Pairs & Measured & Aggregated & Cables, D-mod-K & Cables, random (min.--max.) & Median \\",
         r"\midrule"]
    for k, m, ag, dm, lo, med, hi in rows:
        t.append(f"{k} & {m:.1f} & {ag:.1f} ({pct(ag, m)}) & {dm:.1f} ({pct(dm, m)}) & {lo:.1f}--{hi:.1f} & "
                 f"{med:.1f} ({pct(med, m)}) \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TABLAS / "c3_uplinks.tex").write_text("\n".join(t).replace("+-", "-") + "\n")
    t = [r"\begin{tabular}{rrrr}", r"\toprule",
         r"Pares & Medido & Sin memoria compartida & Con memoria compartida \\", r"\midrule"]
    for k, m, a, b in irows:
        t.append(f"{k} & {m:.0f} & {a:.0f} ({pct(a, m)}) & {b:.0f} ({pct(b, m)}) \\\\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TABLAS / "c3_node_memory.tex").write_text("\n".join(t) + "\n")


def figure(rows, irows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    k = [r[0] for r in rows]
    a.fill_between(k, [r[4] for r in rows], [r[6] for r in rows], color="C2", alpha=.2,
                   label="cables, random routes (20)")
    a.plot(k, [r[2] for r in rows], "--", color="C0", label="aggregated link")
    a.plot(k, [r[3] for r in rows], "-", color="C2", label="cables, D-mod-K")
    a.plot(k, [r[1] for r in rows], "ko", label="measured")
    a.set_xlabel("pairs from s0 to s4 at once")
    a.set_ylabel("aggregate bandwidth (GB/s)")
    a.set_title("uplinks between leaves (4 MB)", fontsize=9)
    a.grid(alpha=.3)
    a.legend(fontsize=7)
    k = [r[0] for r in irows]
    b.plot(k, [r[2] for r in irows], "--", color="C0", label="without shared memory")
    b.plot(k, [r[3] for r in irows], "-", color="C2", label="with shared memory")
    b.plot(k, [r[1] for r in irows], "ko", label="measured")
    b.set_xscale("log", base=2)
    b.set_yscale("log")
    b.set_xlabel("pairs of processes on one node")
    b.set_ylabel("aggregate bandwidth (GB/s)")
    b.set_title("inside the node (1 MB)", fontsize=9)
    b.grid(alpha=.3)
    b.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "c3_uplinks_node.pdf")


if __name__ == "__main__":
    main()
