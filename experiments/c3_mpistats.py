#!/usr/bin/env python3
"""Summary of the per-function MPI times written by the tracer with DTWIN_STATS.

  python experiments/c3_mpistats.py <mpistats dir> [<mpistats dir> ...]

For each directory (one run), prints per function the calls and the real time per
process (mean, min, max over ranks), sorted by mean time; "compute" is the time between
MPI calls. With two directories, adds the difference of the means (second - first).
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(d: Path) -> dict[str, tuple[float, np.ndarray]]:
    calls, times = defaultdict(list), defaultdict(list)
    files = sorted(d.glob("rank-*.txt"))
    for f in files:
        seen = set()
        for ln in f.read_text().split("\n"):
            p = ln.split()
            if len(p) == 3:
                calls[p[0]].append(int(p[1]))
                times[p[0]].append(float(p[2]))
                seen.add(p[0])
    n = len(files)
    # a function not called by some ranks counts as 0 there
    return {k: (sum(calls[k]) / n, np.array(times[k] + [0.0] * (n - len(times[k])))) for k in times}


runs = [(Path(a), load(Path(a))) for a in sys.argv[1:]]
keys = sorted({k for _, r in runs for k in r}, key=lambda k: -max(r[k][1].mean() for _, r in runs if k in r))
for d, r in runs:
    tot = sum(t.mean() for _, t in r.values())
    print(f"\n{d}  (sum of means {tot:.2f} s)")
    print(f"  {'function':<24}{'calls':>10}{'mean':>9}{'min':>9}{'max':>9}")
    for k in keys:
        if k in r:
            c, t = r[k]
            if t.mean() >= 0.01:
                print(f"  {k:<24}{c:>10.0f}{t.mean():>9.2f}{t.min():>9.2f}{t.max():>9.2f}")
if len(runs) == 2:
    (d0, a), (d1, b) = runs
    print(f"\nDifference of means ({d1.name} - {d0.name}), s:")
    for k in keys:
        x = (b[k][1].mean() if k in b else 0) - (a[k][1].mean() if k in a else 0)
        if abs(x) >= 0.01:
            print(f"  {k:<24}{x:>+9.2f}")
