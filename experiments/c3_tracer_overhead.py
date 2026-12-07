#!/usr/bin/env python3
"""c3_tracer_overhead.py – Overhead of the PMPI tracer on the real applications

In every phase-5 result directory with a traced run (<app>-traza.out) and untraced
repetitions of the same job (<app>-<n>.out, same nodes and placement), it compares the
application's own timer, which both runs print (the traced run is not wrapped by
libmpi_timer):
  GROMACS "Time:" wall seconds; PENNANT "hydro cycle run time"; AMG the sum of its
  "wall clock time" phases; Quicksilver the "main" timer (avg, us); QE "PWSCF ... WALL".
overhead = traced / mean(untraced) - 1. Writes data/c3_tracer_overhead.csv.
  python3 experiments/c3_tracer_overhead.py measurements/fase5-*
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def app_time(app: str, text: str):
    if app == "gromacs":
        m = re.search(r"^\s*Time:\s+\S+\s+(\S+)", text, re.M)
        return float(m.group(1)) if m else None
    if app == "pennant":
        m = re.search(r"hydro cycle run time=\s*(\S+)", text)
        return float(m.group(1)) if m else None
    if app == "amg":
        v = [float(x) for x in re.findall(r"wall clock time = (\S+) seconds", text)]
        return sum(v) if v else None
    if app == "quicksilver":
        m = re.search(r"^main\s+\d+\s+\S+\s+(\S+)", text, re.M)
        return float(m.group(1)) * 1e-6 if m else None
    if app == "qe":
        m = re.search(r"PWSCF\s*:.*CPU\s+((?:\d+m\s*)?[\d.]+)s WALL", text)
        if not m:
            return None
        s = m.group(1)   # e.g. 1m25.31 or 59.57
        mm = re.match(r"(?:(\d+)m\s*)?([\d.]+)", s)
        return 60 * int(mm.group(1) or 0) + float(mm.group(2))
    return None


def main():
    rows = []
    for d in map(Path, sys.argv[1:]):
        rpn = re.search(r"-r(\d+)", d.name)
        for tf in sorted(d.glob("*-traza.out")):
            app = tf.name.removesuffix("-traza.out")
            tt = app_time(app, tf.read_text(errors="replace"))
            base = [app_time(app, f.read_text(errors="replace")) for f in sorted(d.glob(f"{app}-[0-9]*.out"))]
            base = [b for b in base if b]
            if tt and base:
                m = sum(base) / len(base)
                rows.append({"dir": d.name, "app": app, "procesos_por_nodo": rpn.group(1) if rpn else "",
                             "sin_traza_s": round(m, 3), "n_rep": len(base), "con_traza_s": round(tt, 3),
                             "sobrecoste_pct": round(100 * (tt / m - 1), 1)})
    for r in rows:
        print(f"{r['dir']:26s} {r['app']:12s} without {r['sin_traza_s']:8.2f} s ({r['n_rep']})  "
              f"with {r['con_traza_s']:8.2f} s  {r['sobrecoste_pct']:+6.1f} %")
    out = ROOT / "data/c3_tracer_overhead.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
