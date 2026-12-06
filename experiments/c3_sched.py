#!/usr/bin/env python3
"""c3_sched.py – Time each rank loses waiting for its core (c3/jobs/sched.sbatch)

For every results directory sched-r<RPN>-<job>/<app>/ it reads the per-node samples of
schedmon.sh ("<t> <pid> <cpu_ns> <run_delay_ns> <timeslices> <vol> <nonvol>") and, per
rank, takes the difference between its first and last sample. Prints per app and
occupancy:
  - delay %: run_delay / elapsed, share of the time the rank was runnable but not running;
  - preemptions/s: involuntary context switches per second;
  - mean preemption: run_delay / involuntary switches (an upper bound of the time lost per
    preemption: run_delay also counts the wait after a voluntary sleep);
  - irq+softirq %: kernel interrupt time of the node over all its cores (/proc/stat).
These give the rate and duration of DTWIN_NOISE. Writes data/c3_sched.csv.
  python3 experiments/c3_sched.py measurements/sched-r*-*
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stat_irq(f: Path):
    """(irq+softirq jiffies, total jiffies) summed over the per-core lines of /proc/stat"""
    irq = tot = 0
    for line in f.read_text().splitlines():
        p = line.split()
        if p[0].startswith("cpu") and p[0] != "cpu":
            v = list(map(int, p[1:]))
            irq += v[5] + v[6]
            tot += sum(v[:8])
    return irq, tot


def app_stats(d: Path):
    ranks = []
    irq = tot = 0
    for f in sorted(d.glob("*.txt")):
        if f.name == "app.out":
            continue
        first, last = {}, {}
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) != 7:
                continue
            t, pid = float(p[0]), p[1]
            v = (t, *map(float, p[2:]))
            first.setdefault(pid, v)
            last[pid] = v
        for pid in first:
            a, b = first[pid], last[pid]
            dt = b[0] - a[0]
            if dt < 3:
                continue
            ranks.append({"dt": dt, "cpu": (b[1] - a[1]) * 1e-9, "delay": (b[2] - a[2]) * 1e-9,
                          "nonvol": b[5] - a[5], "vol": b[4] - a[4]})
        s0, s1 = f.with_suffix(".stat0"), f.with_suffix(".stat1")
        if s0.exists() and s1.exists():
            i0, t0 = stat_irq(s0)
            i1, t1 = stat_irq(s1)
            irq += i1 - i0
            tot += t1 - t0
    if not ranks:
        return None
    n = len(ranks)
    dt = sum(r["dt"] for r in ranks)
    delay = sum(r["delay"] for r in ranks)
    nonvol = sum(r["nonvol"] for r in ranks)
    return {"rangos": n, "ventana_s": dt / n, "retraso_pct": 100 * delay / dt,
            "expulsiones_s": nonvol / dt, "expulsion_media_ms": 1e3 * delay / nonvol if nonvol else 0,
            "cpu_pct": 100 * sum(r["cpu"] for r in ranks) / dt,
            "irq_pct": 100 * irq / tot if tot else float("nan"),
            "max_retraso_pct": max(100 * r["delay"] / r["dt"] for r in ranks)}


def main():
    rows = []
    for d in map(Path, sys.argv[1:]):
        rpn = int(d.name.split("-")[1][1:])
        for a in sorted(p for p in d.iterdir() if p.is_dir()):
            st = app_stats(a)
            if st:
                rows.append({"app": a.name, "procesos_por_nodo": rpn, **st})
    rows.sort(key=lambda r: (r["app"], -r["procesos_por_nodo"]))
    print(f"{'app':12s} {'r':>4s} {'rangos':>6s} {'ventana':>8s} {'retraso%':>9s} {'max%':>6s} "
          f"{'expuls/s':>9s} {'media ms':>9s} {'cpu%':>6s} {'irq%':>6s}")
    for r in rows:
        print(f"{r['app']:12s} {r['procesos_por_nodo']:4d} {r['rangos']:6d} {r['ventana_s']:8.1f} "
              f"{r['retraso_pct']:9.2f} {r['max_retraso_pct']:6.2f} {r['expulsiones_s']:9.2f} "
              f"{r['expulsion_media_ms']:9.3f} {r['cpu_pct']:6.1f} {r['irq_pct']:6.2f}")
    out = ROOT / "data/c3_sched.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
