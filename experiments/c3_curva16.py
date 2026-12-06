"""Fixed allocation on C3: the twin predicts each split of the nodes from one compact trace.

Fixed total problem (that of the 512-process runs; Quicksilver 64^3 with 10.49 M particles)
on NNODES nodes (default 16) with 1, 2, 4, 8, 16, 32 and 64 processes per node (16 ... 1024
processes). Measurements: c3/jobs/curva16.sh run (fase5-c16-n<np>-<job>; run8: fase5-c8-...);
PENNANT and AMG at 512 and 1024 processes come from phase 5 (r32, 16 nodes) and from the
1024-process pilot (p1024-r64, 16 nodes), same total problem.
Traces: c3/jobs/curva16.sh trace (fase5-c16t-n<np>-<job>), captured on the fewest nodes:
np <= 128 on one node (np processes per node), otherwise at 128 per node.
Twin: the trace is replayed on the nodes of the real run with np/NNODES processes per node
and the occupancy compute profile f(n) of the application (512-process traces at 128/32/16
per node, c3_fase5.py), relative to the occupancy of the capture: f(n)/f(n_capture). Below
16 per node the profile was not measured: it is constant unless FIT1/SHAPE are given (see
below).
On the C3:  SCRIPT=c3_curva16.py sbatch ... c3/jobs/simular_parcial.sbatch
Output: data/c3_curva16_sim<OUT_TAG>.csv.
"""
from __future__ import annotations

import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c3_fase5 import (C3_FACTORS, C3_REDUCE_FACTOR, C3_SMPI_CFG, DATOS, EXTRA_CFG, MED,  # noqa: E402
                      ROOT, SIM_TIMEOUT, TRACES, WORKERS, Trace, extra_factors, node_index,
                      preset, scale_reductions, simulate)

APPS = os.environ.get("APPS", "pennant amg gromacs quicksilver").replace(":", " ").split()
NPS = [int(x) for x in os.environ.get("NPS", "16 32 64 128 256 512 1024").replace(":", " ").split()]
OUT_TAG = os.environ.get("OUT_TAG", "")
PLAT = os.environ.get("PLAT", "c3-uc3m")
# NNODES: allocation size (default 16). With NNODES != 16 the runs are fase5-c<NNODES>-n<np>
# (c3/jobs/curva16.sh run8). PREDICT=1: sizes without a run are predicted on PRED_NODES
# (consecutive nodes; placement changes the prediction by < 0.1 %) and written with
# medido_s = nan, so that the twin's choice is fixed before the measurement.
NNODES = int(os.environ.get("NNODES", "16"))
PREDICT = os.environ.get("PREDICT", "0") == "1"
PRED_NODES = os.environ.get("PRED_NODES", "srv01 srv02 srv03 srv04 srv05 srv06 srv07 srv08").split()
# f(n) relative to 128 per node, from the 512-rank traces (c3_fase5.py logs; Quicksilver from
# the 102.4 M-particle traces h-r128t/r32t/r16t, job 65104)
PROFILES = {
    "pennant": {128: 1.00, 32: 1.01, 16: 0.55},
    "amg": {128: 1.00, 32: 0.99, 16: 0.56},
    "gromacs": {128: 1.00, 32: 0.92, 16: 0.79},
    "quicksilver": {128: 1.00, 32: 0.8621, 16: 0.7364},   # 65104: 101.54 / 87.54 / 74.77 s
}
if os.environ.get("QS_PROFILE"):
    PROFILES["quicksilver"] = {int(a): float(b) for a, b in
                               (p.split(":") for p in os.environ["QS_PROFILE"].split(";"))}
# Quicksilver 16-node runs with the old 128^3 / 102.4 M problem: not part of the curve
OLD_QS = {"65070", "65071", "65073"}


def interp(prof: dict, n: float) -> float:
    """Same rule as dtwin_replay: linear in log2(n), constant outside."""
    ks = sorted(prof)
    if n <= ks[0]:
        return prof[ks[0]]
    if n >= ks[-1]:
        return prof[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if n <= b:
            w = (np.log2(n) - np.log2(a)) / (np.log2(b) - np.log2(a))
            return prof[a] + w * (prof[b] - prof[a])
    return prof[ks[-1]]


def run_dirs(app: str, np_: int) -> list[Path]:
    if NNODES != 16:
        return sorted(MED.glob(f"fase5-c{NNODES}-n{np_}-[0-9]*"), reverse=True)
    if app in ("pennant", "amg") and np_ == 512:
        return [d for p in ("d-", "c-", "b-", "") for d in sorted(MED.glob(f"fase5-{p}r32-[0-9]*"), reverse=True)]
    if app in ("pennant", "amg") and np_ == 1024:
        return sorted(MED.glob("fase5-p1024-r64-[0-9]*"), reverse=True)
    return sorted(MED.glob(f"fase5-c16-n{np_}-[0-9]*"), reverse=True)


def measured(app: str, np_: int):
    """(best time, nodes, ranks per node) of the 16-node run, or None."""
    for d in run_dirs(app, np_):
        if app == "quicksilver" and d.name.rsplit("-", 1)[1] in OLD_QS:
            continue
        rows = [r for r in csv.DictReader(open(d / "tiempos.csv"))
                if r["app"] == app and r["tiempo_s"] not in ("", "NA")]
        if rows:
            nodes = d.joinpath("nodes.txt").read_text().split()
            return min(float(r["tiempo_s"]) for r in rows), nodes, int(rows[0]["procesos_por_nodo"]), d.name
    return None


def trace(app: str, np_: int) -> Trace | None:
    for d in sorted(TRACES.glob(f"fase5-c16t-n{np_}-[0-9]*"), reverse=True):
        td = d / f"trace-{app}"
        idx = td / "trace.idx"
        if idx.exists():
            names = [Path(l).name for l in idx.read_text().split()]
            idx.write_text("".join(f"{td / n}\n" for n in names))
            return Trace.load(idx)
    return None


# FIT1=1: add a point f(1) to each profile, fitted on the run with 1 process per node (16
# processes): the n16 trace (captured at 16 per node) is replayed with two factors at 1 per
# node, g = 1 and g = 0.5, and the run time, linear in g, is solved for the measured one;
# f(1) = g * f(16). 2, 4 and 8 per node (interpolated in log2 between 1 and 16) are then
# predictions. Fitted values: data/c3_curva16_f1<OUT_TAG>.csv.
FIT1 = os.environ.get("FIT1", "0") == "1"
# SHAPE=sat (with FIT1): below 16 per node the profile follows memory-bandwidth saturation,
# f(n) = max(f(1), f(16) * n / 16): the compute time per process does not change while the
# node's memory bandwidth suffices and grows with n once it is shared. Only f(1) is fitted;
# n_sat = 16 f(1) / f(16). Default (log): linear in log2(n) between 1 and 16.
SHAPE = os.environ.get("SHAPE", "log")


def fit_f1(app: str, plat) -> float | None:
    prof = PROFILES[app]
    m, tr = measured(app, 16), trace(app, 16)
    if m is None or tr is None:
        return None
    t, nodes, rpn, _ = m
    hosts = [f"node-{node_index(nodes[i // rpn])}" for i in range(16)]
    base = scale_reductions(tr, C3_REDUCE_FACTOR)
    rel16 = {n: f / interp(prof, 16) for n, f in prof.items()}
    s = {}
    for g in (1.0, 0.5):
        occ = ";".join(f"{n}:{v:.4f}" for n, v in sorted({**rel16, 1: g}.items()))
        x = simulate(base, plat, hosts, extra_cfg=(*C3_SMPI_CFG, *EXTRA_CFG), timeout=SIM_TIMEOUT,
                     factors={**C3_FACTORS, "cpu_occ": occ, **extra_factors(app)})
        if not x.ok:
            print(f"{app}: fit of f(1) failed with g={g}")
            return None
        s[g] = x.makespan
    g = 0.5 + 0.5 * (t - s[0.5]) / (s[1.0] - s[0.5])
    f1 = g * interp(prof, 16)
    print(f"{app}: n16 simulated {s[1.0]:.2f} s (g=1), {s[0.5]:.2f} s (g=0.5), measured {t:.2f} s -> "
          f"g={g:.3f}, f(1)={f1:.3f} (relative to 128/node)", flush=True)
    return f1


def main():
    plat = ROOT / "platforms" / f"fase5-{PLAT}.xml"
    preset(PLAT).write(plat)
    if FIT1:
        fits = {}
        with ThreadPoolExecutor(WORKERS) as ex:
            for app, f1 in zip(APPS, ex.map(lambda a: fit_f1(a, plat), APPS)):
                if f1 is not None:
                    prof = {**PROFILES[app], 1: f1}
                    if SHAPE == "sat":
                        f16 = PROFILES[app][16]
                        nsat = 16 * f1 / f16
                        pts = {n: max(f1, f16 * n / 16) for n in (2, 4, 8, 12)}
                        if 1 < nsat < 16:
                            pts[round(nsat, 3)] = f1
                        prof.update(pts)
                        print(f"{app}: n_sat = {nsat:.2f}, perfil " +
                              " ".join(f"{n}:{v:.3f}" for n, v in sorted(prof.items())), flush=True)
                    PROFILES[app] = prof
                    fits[app] = f1
        with open(DATOS / f"c3_curva16_f1{OUT_TAG}.csv", "w", newline="") as f:
            csv.writer(f).writerows([["app", "f1"], *[[a, f"{v:.4f}"] for a, v in fits.items()]])
    jobs, keys = [], []
    for app in APPS:
        prof = PROFILES[app]
        if prof is None:
            print(f"{app}: no profile (QS_PROFILE), skipped")
            continue
        for np_ in NPS:
            m = measured(app, np_)
            tr = trace(app, np_)
            if m is None and PREDICT and tr is not None:
                m = (float("nan"), PRED_NODES, np_ // NNODES, "prediction")
            if m is None or tr is None:
                print(f"{app} n{np_}: no {'measurement' if m is None else 'trace'}, skipped")
                continue
            t, nodes, rpn, src = m
            cap = min(np_, 128)                       # ranks per node of the capture
            rel = {n: f / interp(prof, cap) for n, f in prof.items()}
            occ = ";".join(f"{n}:{rel[n]:.4f}" for n in sorted(rel))
            hosts = [f"node-{node_index(nodes[i // rpn])}" for i in range(np_)]
            print(f"{app} n{np_}: measured {src} ({t:.2f} s, {rpn}/node), capture {cap}/node, "
                  f"factor {interp(rel, rpn):.3f}")
            jobs.append((scale_reductions(tr, C3_REDUCE_FACTOR), plat, hosts,
                         {**C3_FACTORS, "cpu_occ": occ, **extra_factors(app)}))
            keys.append((app, np_, rpn, t, cap))
    print(f"{len(jobs)} simulaciones")
    rows = []
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(simulate, j[0], j[1], j[2], extra_cfg=(*C3_SMPI_CFG, *EXTRA_CFG), factors=j[3],
                          timeout=SIM_TIMEOUT): k for j, k in zip(jobs, keys)}
        for f in as_completed(futs):
            x, (app, np_, rpn, t, cap) = f.result(), futs[f]
            s = x.makespan if x.ok else np.nan
            print(f"  {app} n{np_} ({rpn}/node): " + (f"simulated {s:.3f} s, measured {t:.3f} s, "
                  f"error {100 * (s - t) / t:+.1f} %" if x.ok else "FAILED "
                  + ((x.log.strip().splitlines() or [""])[-1][:100])) + f", wall {x.wall:.0f} s", flush=True)
            rows.append([app, np_, rpn, cap, t, s, x.wall])
    rows.sort()
    with open(DATOS / f"c3_curva16_sim{OUT_TAG}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["app", "procesos", "procesos_por_nodo", "captura_por_nodo", "medido_s", "simulado_s",
                    "tiempo_simulacion_s"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
