#!/usr/bin/env python3
"""c3_occfactors.py – Occupancy-dependent dtwin_replay factors of each application

From cheap runs without trace (fase5.sbatch with STATS=1: real time per MPI function,
c3/results/fase5-<label>-<job>/mpistats-<app>/) and from the scheduler statistics of
c3/jobs/sched.sbatch (data/c3_sched.csv) it writes, per application, the
factors that complete the occupancy profile of the twin:
  call_cost  extra CPU time per MPI_Isend / MPI_Irecv call by ranks per node
             (DTWIN_CALL_COST), relative to REF = 32 ranks per node: the time of a call
             at the reference occupancy is already in the calibrated network model
             (without asynchronous progress a call also advances other messages:
             Quicksilver spends 15 us per Isend at r32 and is simulated well without it),
             what is missing is the growth on busier nodes (inside AMG 5.2 -> 17.5 us
             from 32 to 128 ranks per node, while a generic Isend does not change:
             c3/bench/progress.c halo). Occupancies <= REF get 0;
  noise      preemptions of a full node (DTWIN_NOISE "100:rate:duration"), from the
             run_delay of the ranks at 128 per node.
Output: c3/factores/occ-<app>.json (EXTRA_FACTORS of c3_fase5.py) and a summary.
  python3 experiments/c3_occfactors.py measurements/fase5-f-r*-* measurements/fase5-g-r*-*
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALLS = {"MPI_Isend": "isend", "MPI_Irecv": "irecv"}
REF = 32   # ranks per node of the reference occupancy


def per_call(d: Path):
    """mean seconds per call of each non-blocking function over the ranks of one run"""
    t, n = defaultdict(float), defaultdict(float)
    for f in d.glob("rank-*.txt"):
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) >= 3 and p[0] in CALLS:
                n[p[0]] += float(p[1])
                t[p[0]] += float(p[2])
    return {CALLS[k]: t[k] / n[k] for k in n if n[k] > 0}


def main():
    costs = defaultdict(dict)   # app -> rpn -> {op: s}
    for run in map(Path, sys.argv[1:]):
        rpn = int(run.name.split("-")[2][1:])   # fase5-<x>-r<rpn>-<job>
        for st in run.glob("mpistats-*"):
            c = per_call(st)
            if c:
                costs[st.name.split("-", 1)[1]][rpn] = c
    noise = {}
    sched = ROOT / "data/c3_sched.csv"
    if sched.exists():
        for r in csv.DictReader(sched.open()):
            if int(r["procesos_por_nodo"]) == 128:
                noise[r["app"]] = (float(r["expulsiones_s"]), float(r["expulsion_media_ms"]) * 1e-3)
    out = ROOT / "c3/factores"
    out.mkdir(parents=True, exist_ok=True)
    for app in sorted(set(costs) | set(noise)):
        f = {}
        if app in costs and REF in costs[app]:
            ops = sorted({op for c in costs[app].values() for op in c})
            parts = []
            for op in ops:
                base = costs[app][REF].get(op, 0.0)
                pts = [(REF, 0.0)] + [(r, max(0.0, costs[app][r][op] - base)) for r in sorted(costs[app])
                                       if r > REF and op in costs[app][r]]
                parts.append(f"{op}=" + ",".join(f"{r}:{v:.3g}" for r, v in pts))
            f["call_cost"] = ";".join(parts)
        if app in noise:
            rate, dur = noise[app]
            f["noise"] = f"0:0:0;100:{rate:.3g}:{dur:.3g}"
        (out / f"occ-{app}.json").write_text(json.dumps(f) + "\n")
        print(f"{app:12s} {json.dumps(f)}")
        for r in sorted(costs.get(app, {})):
            print(f"{'':12s}   r{r}: " + "  ".join(f"{op} {1e6 * s:.2f} us" for op, s in sorted(costs[app][r].items())))


if __name__ == "__main__":
    main()
