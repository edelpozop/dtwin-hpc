"""Phase 5 on C3: real applications at scale, real run against the digital twin.

Data from c3/jobs/fase5.sbatch: GROMACS (benchRIB), QE (AUSURF112), AMG, Quicksilver and
PENNANT with 512 processes in five placements (labels):
  r128   128 processes per node, 4 consecutive nodes                (traced)
  r64     64 per node, 8 consecutive nodes                          (validation)
  r32     32 per node, 16 consecutive nodes                         (traced)
  r16     16 per node, 32 nodes on two leaves                       (traced)
  r32rep  32 per node, 16 nodes spread over the four leaves         (validation)
Each placement is simulated on the C3 model (C3_FACTORS, C3_SMPI_CFG, reductions
x C3_REDUCE_FACTOR) with the same nodes as the real run:
  - "gemelo" (twin): the trace captured at 128 processes per node and the compute
    profile f(n) built from the traces at 128, 32 and 16 (what the twin would do in
    production);
  - "traza propia" (own trace): the trace captured in that same placement, if any
    (separates the network and collective error from the compute error);
and with two networks: c3-uc3m (aggregated uplinks, optimistic bound) and
c3-uc3m-cables (separate cables with D-mod-K routes, pessimistic bound).

There are several batches of runs (label prefixes "", b-, c-, d-, h-; BATCHES selects
them). The measurements of each application come from the most recent batch that has
them; the traces, from the one that has them.

Inputs: <MEAS_ROOT>/fase5-<label>-<job>/ (tiempos.csv, nodes.txt) and the traces in
<TRACE_ROOT>/fase5-<label>-<job>/trace-<app>/. By default MEAS_ROOT = measurements and
TRACE_ROOT = MEAS_ROOT; on the C3 it runs as
  MEAS_ROOT=c3/results TRACE_ROOT=$DTWIN_DATA .venv/bin/python experiments/c3_fase5.py
(GROMACS traces take ~5 GB: they are simulated there, on a compute node).
Outputs: data/c3_fase5<OUT_TAG>.csv, results/tables/c3_fase5.tex.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dtwin.platforms import C3_FACTORS, C3_REDUCE_FACTOR, C3_SMPI_CFG, preset  # noqa: E402
from dtwin.simulate import simulate  # noqa: E402
from dtwin.traces import Trace, scale_reductions  # noqa: E402

DATOS, TABLAS, FIGS = ROOT / "data", ROOT / "results" / "tables", ROOT / "results" / "figures"
for _d in (TABLAS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
import os  # noqa: E402
MED = Path(os.environ.get("MEAS_ROOT", ROOT / "measurements"))
TRACES = Path(os.environ.get("TRACE_ROOT", MED))
APPS = os.environ.get("APPS", "gromacs qe amg quicksilver pennant").split()
OUT_TAG = os.environ.get("OUT_TAG", "")   # suffix of the output files (e.g. "_amg_qe")
LABELS = os.environ.get("LABELS", "r128 r64 r32 r16 r32rep").replace(":", " ").split()
# BATCH=<prefix>: use only the result directories fase5-<prefix><label>-<job> (e.g.
# "p1024-" for the 1024-rank pilot); default the 512-rank batches d-, c-, b-, none.
# The compute occupancy profile (cpu_occ) always comes from the 512-rank traces at
# 128/32/16 ranks per node: the pilot only traced 128 per node.
# BATCHES="h-:": colon- or comma-separated list (sbatch --export splits at commas) of prefixes, newest first ("" = no prefix), e.g. to
# take Quicksilver from the 102.4 M-particle runs (h-, then 64279/64291) and skip b-.
BATCHES = ([os.environ["BATCH"]] if os.environ.get("BATCH")
           else os.environ["BATCHES"].replace(":", ",").split(",") if os.environ.get("BATCHES")
           else ["d-", "c-", "b-", ""])
# Traces of the occupancy profile: from BATCHES when given (e.g. h- for Quicksilver at
# 102.4 M particles), else from the 512-rank batches (also with BATCH=p1024-).
PROFILE_BATCHES = BATCHES if os.environ.get("BATCHES") else ["d-", "c-", "b-", ""]
RUN_LABELS = os.environ.get("RUN_LABELS", " ".join(LABELS)).split()   # placements to simulate
# SIMSTATS=<dir>: every simulation writes the simulated time per operation to
# <dir>/<app>-<placement>-<variant>-<network>/rank-N.txt (dtwin_replay DTWIN_SIMSTATS)
SIMSTATS = os.environ.get("SIMSTATS", "")
# subsets to run (default all): PLATS="c3-uc3m" and VARIANTS="gemelo" give one
# simulation per placement (QE: each replay needs tens of GB)
PLATS = os.environ.get("PLATS", "c3-uc3m c3-uc3m-cables").split()
VARIANTS = os.environ.get("VARIANTS", "gemelo propia").split()
PROFILE = [128, 32, 16]
SPEED = 12.909e9
WORKERS = int(os.environ.get("WORKERS", 10))
SIM_TIMEOUT = float(os.environ.get("SIM_TIMEOUT", 3600))   # seconds per simulation
# extra SimGrid options, e.g. "--cfg=maxmin/concurrency-limit:128" (AMG: same result, 5x faster)
EXTRA_CFG = tuple(os.environ.get("EXTRA_CFG", "").replace("|", " ").split())   # "|" also separates (sbatch --export)
# extra dtwin_replay factors for every simulation, as JSON (keys of dtwin.simulate.FACTOR_ENV),
# e.g. '{"noise": "0:0:0;100:6.55:0.000204"}', or the path of a file with that JSON (sbatch
# --export splits values at commas); "{app}" in the path is replaced by each application
# (c3/factores/occ-{app}.json from experiments/c3_occfactors.py)
_ef = os.environ.get("EXTRA_FACTORS", "").strip()


def extra_factors(app: str) -> dict:
    if not _ef:
        return {}
    if _ef.startswith("{"):
        return json.loads(_ef)
    f = Path(_ef.replace("{app}", app))
    return json.loads(f.read_text()) if f.exists() else {}


def node_index(name: str) -> int:
    """srvNN of the C3 -> node-i of the model (leaves s0 srv01-22, s1 srv23-40,
    s3 srv101-122, s4 srv123-145; srv41-45 are not in the cpu partition)."""
    n = int(name.removeprefix("srv"))
    if 1 <= n <= 40:
        return n - 1
    if 101 <= n <= 122:
        return 40 + n - 101
    if 123 <= n <= 145:
        return 62 + n - 123
    raise ValueError(f"node not in the model: {name}")


def result_dirs(label: str, batches=None) -> list[Path]:
    """Result directories of a placement, newest batch first (BATCHES, by default d-, c-,
    b-, then <label>)."""
    out = []
    for pref in batches or BATCHES:
        out += sorted(MED.glob(f"fase5-{pref}{label}-[0-9]*"), reverse=True)
    return out


def measured():
    """(app, placement) -> best time; placement -> (np, rpn, nodes) of the run used."""
    t, cfg = {}, {}
    for label in LABELS:
        for d in result_dirs(label):
            times = {}
            for r in csv.DictReader(open(d / "tiempos.csv")):
                if r["tiempo_s"] not in ("", "NA"):
                    times.setdefault(r["app"], []).append(float(r["tiempo_s"]))
            nodes = d.joinpath("nodes.txt").read_text().split()
            for app, v in times.items():
                if (app, label) not in t:            # newest batch wins
                    t[(app, label)] = min(v)
                    cfg[(app, label)] = (int(r["procesos"]), int(r["procesos_por_nodo"]), nodes)
    return t, cfg


def trace(app: str, label: str, batches=None) -> Trace | None:
    for d in result_dirs(label, batches):
        td = TRACES / d.name / f"trace-{app}"
        idx = td / "trace.idx"
        if idx.exists():
            names = [Path(l).name for l in idx.read_text().split()]
            if all((td / n).exists() for n in names[:1]):
                idx.write_text("".join(f"{td / n}\n" for n in names))   # absolute paths of this copy
                return Trace.load(idx)
    return None


def mean_compute(tr: Trace) -> float:
    tot = []
    for f in Path(tr.index).read_text().split():
        s = 0.0
        for ln in open(f):
            p = ln.split()
            if len(p) > 2 and p[1] == "compute":
                s += float(p[2])
        tot.append(s)
    return float(np.mean(tot)) / SPEED


def stats_dir(app: str, label: str, variant: str, net: str) -> dict:
    if not SIMSTATS:
        return {}
    d = Path(SIMSTATS) / f"{app}-{label}-{variant}-{net}"
    d.mkdir(parents=True, exist_ok=True)
    return {"simstats": str(d.resolve())}


def main():
    for d in (DATOS, TABLAS, FIGS):
        d.mkdir(parents=True, exist_ok=True)
    meas, cfg = measured()
    plats = {}
    for name in PLATS:
        p = ROOT / "platforms" / f"fase5-{name}.xml"
        preset(name).write(p)
        plats[name] = p
    profiles, jobs, keys = {}, [], []
    for app in APPS:
        tr = {r: trace(app, f"r{r}", PROFILE_BATCHES) for r in PROFILE}
        base_tr = trace(app, "r128")
        if tr[128] is None or base_tr is None:
            print(f"{app}: no trace at 128 per node, skipped")
            continue
        comp = {r: mean_compute(t) for r, t in tr.items() if t is not None}
        profiles[app] = {r: c / comp[128] for r, c in comp.items()}
        prof = ";".join(f"{r}:{profiles[app][r]:.4f}" for r in sorted(profiles[app]))
        print(f"{app}: mean compute per process " +
              "  ".join(f"{r}/node {comp[r]:.2f} s ({profiles[app][r]:.2f})" for r in sorted(comp, reverse=True)))
        base = scale_reductions(base_tr, C3_REDUCE_FACTOR)
        for label in LABELS:
            if (app, label) not in meas or label not in RUN_LABELS:
                continue
            np_, rpn, nodes = cfg[(app, label)]
            hosts = [f"node-{node_index(nodes[i // rpn])}" for i in range(np_)]
            own = trace(app, label)
            for pname, p in plats.items():
                if "gemelo" in VARIANTS:
                    jobs.append((base, p, hosts, {**C3_FACTORS, "cpu_occ": prof, **extra_factors(app),
                                                **stats_dir(app, label, "gemelo", pname)}))
                    keys.append((app, label, "gemelo", pname))
                if own is not None and "propia" in VARIANTS:
                    jobs.append((scale_reductions(own, C3_REDUCE_FACTOR), p, hosts,
                                 {**C3_FACTORS, **extra_factors(app), **stats_dir(app, label, "propia", pname)}))
                    keys.append((app, label, "traza propia", pname))
    print(f"{len(jobs)} simulaciones")
    # each result is printed as soon as it arrives, so a cancelled job keeps them
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(simulate, j[0], j[1], j[2], extra_cfg=(*C3_SMPI_CFG, *EXTRA_CFG), factors=j[3], timeout=SIM_TIMEOUT): k
                for j, k in zip(jobs, keys)}
        for f in as_completed(futs):
            x, (a, l, v, p) = f.result(), futs[f]
            m = meas.get((a, l), np.nan)
            print(f"  {a} {l} {v} {p}: " + (f"simulated {x.makespan:.3f} s, measured {m:.3f} s, "
                  f"error {100 * (x.makespan - m) / m:+.1f} %" if x.ok else "FAILED") + f", wall {x.wall:.0f} s")
        res = [f.result() for f in futs]
    S = {}
    for k, x in zip(keys, res):
        S[k] = x.makespan if x.ok else np.nan
        if not x.ok:
            print("FAILED", k, (x.log.strip().splitlines() or [""])[-1][:100])
    rows = [[a, l, v, p, meas[(a, l)], t, x.wall] for (a, l, v, p), t, x in
            zip(S.keys(), S.values(), res)]
    with open(DATOS / f"c3_fase5{OUT_TAG}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["app", "colocacion", "variante", "red", "medido_s", "simulado_s", "tiempo_simulacion_s"])
        w.writerows(rows)
    report(meas, S, profiles)


def report(meas, S, profiles):
    def e(a, l, v, p):
        s, m = S.get((a, l, v, p), np.nan), meas.get((a, l), np.nan)
        return 100 * (s - m) / m
    t = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Application & Source & " + " & ".join(LABELS).replace("r32rep", "r32 rep.") + r" \\", r"\midrule"]
    for app in APPS:
        if app not in profiles:
            continue
        t.append(f"{app} & measured (s) & " + " & ".join(
            f"{meas[(app, l)]:.1f}" if (app, l) in meas else "--" for l in LABELS) + r" \\")
        for v, p, lab in (("gemelo", "c3-uc3m", "twin, aggregated"), ("gemelo", "c3-uc3m-cables", "twin, cables"),
                          ("traza propia", "c3-uc3m", "own trace")):
            vals = [e(app, l, v, p) for l in LABELS]
            t.append(f" & {lab} & " + " & ".join("--" if np.isnan(x) else f"{x:+.0f}\\,\\%" for x in vals) + r" \\")
        t.append(r"\midrule")
    t[-1] = r"\bottomrule"
    t.append(r"\end{tabular}")
    (TABLAS / f"c3_fase5{OUT_TAG}.tex").write_text("\n".join(t) + "\n")
    print()
    for app in APPS:
        if app not in profiles:
            continue
        print(f"{app:<12} measured " + "  ".join(f"{l}={meas.get((app, l), np.nan):7.2f}" for l in LABELS))
        for v, p in (("gemelo", "c3-uc3m"), ("gemelo", "c3-uc3m-cables"), ("traza propia", "c3-uc3m")):
            print(f"  {v:<13}{p:<15}" + "  ".join(f"{e(app, l, v, p):+5.0f}%" for l in LABELS))
    # ranking: does the twin order the placements like reality?
    print("\nOrder of the placements (fastest first):")
    for app in APPS:
        if app not in profiles:
            continue
        ls = [l for l in LABELS if (app, l) in meas and not np.isnan(S.get((app, l, "gemelo", "c3-uc3m"), np.nan))]
        real = sorted(ls, key=lambda l: meas[(app, l)])
        twin = sorted(ls, key=lambda l: S[(app, l, "gemelo", "c3-uc3m")])
        print(f"  {app:<12} real {real}  twin {twin}")


if __name__ == "__main__":
    main()
