#!/usr/bin/env python3
"""c3_barrido.py – Placement sweep with the twin: what it would recommend

For each application (512 ranks) the twin of c3_fase5.py (trace at 128 per node, compute
profile from 128/32/16, EXTRA_FACTORS) predicts the run time of every combination of
  ranks per node  RPNS (default 128 64 32 16 -> 4, 8, 16, 32 nodes)
  placement       compact: nodes in pool order (fills one leaf switch, then the next)
                  spread:  round robin over the leaf switches (as many leaves as possible)
over a pool of nodes that can actually be allocated (POOL, default the cpu nodes that
were up on 2026-12-04: srv01-24,26-30,32-40,101-104,134-145), so that the recommended
configurations can be run on the C3 to check them. For each app it prints the time and
the cost in node-hours (nodes x time) and the configuration with the lowest of each.
  MEAS_ROOT=c3/results TRACE_ROOT=$DTWIN_DATA EXTRA_FACTORS=c3/factores/occ-{app}.json \\
      APPS="pennant amg quicksilver gromacs" .venv/bin/python experiments/c3_barrido.py
Output: data/c3_barrido<OUT_TAG>.csv (app, rpn, nodes, placement, node list,
simulated s, node-hours, wall s of the simulation).
"""
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c3_fase5 as f5  # noqa: E402  (reads MEAS_ROOT, TRACE_ROOT, EXTRA_FACTORS, WORKERS...)

NP = 512
RPNS = [int(x) for x in os.environ.get("RPNS", "128 64 32 16").split()]
PLACEMENTS = os.environ.get("PLACEMENTS", "compact spread").split()
POOL = os.environ.get("POOL", "srv01-24,26-30,32-40,101-104,134-145")
LEAVES = [(1, 22), (23, 40), (101, 122), (123, 145)]   # srv ranges of the 4 cpu leaves


def expand(pool: str) -> list[int]:
    out = []
    for part in pool.removeprefix("srv").split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def choose(pool: list[int], n: int, placement: str) -> list[int]:
    if placement == "compact":
        return pool[:n]
    by_leaf = [[s for s in pool if lo <= s <= hi] for lo, hi in LEAVES]
    out, i = [], 0
    while len(out) < n:
        for leaf in by_leaf:
            if i < len(leaf) and len(out) < n:
                out.append(leaf[i])
        i += 1
    return sorted(out)


def main():
    pool = expand(POOL)
    plat = f5.ROOT / "platforms" / "fase5-c3-uc3m.xml"
    f5.preset("c3-uc3m").write(plat)
    jobs, keys = [], []
    for app in f5.APPS:
        tr = {r: f5.trace(app, f"r{r}") for r in f5.PROFILE}
        if tr[128] is None:
            print(f"{app}: no trace at 128 per node, skipped")
            continue
        comp = {r: f5.mean_compute(t) for r, t in tr.items() if t is not None}
        prof = ";".join(f"{r}:{comp[r] / comp[128]:.4f}" for r in sorted(comp))
        print(f"{app}: perfil {prof}", flush=True)
        base = f5.scale_reductions(tr[128], f5.C3_REDUCE_FACTOR)
        for rpn in RPNS:
            n = NP // rpn
            if n > len(pool):
                print(f"{app} r{rpn}: {n} nodes > {len(pool)} available, skipped")
                continue
            for pl in PLACEMENTS:
                nodes = choose(pool, n, pl)
                hosts = [f"node-{f5.node_index(f'srv{nodes[i // rpn]:02d}')}" for i in range(NP)]
                jobs.append((base, plat, hosts, {**f5.C3_FACTORS, "cpu_occ": prof, **f5.extra_factors(app)}))
                keys.append((app, rpn, n, pl, " ".join(f"srv{s:02d}" for s in nodes)))
    print(f"{len(jobs)} simulaciones", flush=True)
    rows = []
    with ThreadPoolExecutor(f5.WORKERS) as ex:
        futs = {ex.submit(f5.simulate, j[0], j[1], j[2], extra_cfg=(*f5.C3_SMPI_CFG, *f5.EXTRA_CFG),
                          factors=j[3], timeout=f5.SIM_TIMEOUT): k for j, k in zip(jobs, keys)}
        for fu in as_completed(futs):
            x, (app, rpn, n, pl, nodes) = fu.result(), futs[fu]
            t = x.makespan if x.ok else float("nan")
            rows.append([app, rpn, n, pl, nodes, t, n * t / 3600, x.wall])
            print(f"  {app} r{rpn} {n} nodes {pl}: simulated {t:.3f} s, {n * t / 3600:.4f} node-h, "
                  f"wall {x.wall:.0f} s", flush=True)
    rows.sort()
    out = f5.DATOS / f"c3_barrido{f5.OUT_TAG}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["app", "procesos_por_nodo", "nodos", "colocacion", "lista_nodos", "simulado_s",
                    "horas_nodo", "tiempo_simulacion_s"])
        w.writerows(rows)
    print(f"-> {out}")
    for app in sorted({r[0] for r in rows}):
        ok = [r for r in rows if r[0] == app and r[5] == r[5]]
        if ok:
            bt, bc = min(ok, key=lambda r: r[5]), min(ok, key=lambda r: r[6])
            print(f"{app:12s} fastest: r{bt[1]} {bt[3]} {bt[5]:.2f} s | cheapest: r{bc[1]} {bc[3]} "
                  f"{bc[6]:.4f} node-h ({bc[5]:.2f} s)")


if __name__ == "__main__":
    main()
