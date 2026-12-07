"""Policies for choosing a configuration, compared with the best measured one.

For each scenario (a decision a user faces) and application, every policy picks one
configuration; we report the measured time of that choice relative to the best measured
configuration of the scenario (the user wants the shortest run). Policies:
  fill    Slurm default with exclusive nodes: ranks fill the nodes (128 per node), or, with
          a fixed allocation, as many ranks as were measured (one per core would be more)
  spread  16 ranks per node (the fastest occupancy of the 512-rank runs)
  twin    configuration with the lowest time predicted by the twin
Scenarios:
  512      512 ranks, 4..32 nodes (128/64/32/16 per node). Measured: best repetition
           (tab:apps; c3_apps*.csv, Quicksilver c3_apps_qs102.csv); twin: c3_sweep.csv
           (compact), Quicksilver c3_sweep_qs102.csv.
  1024     1024 ranks, 8/16/32 nodes (PENNANT, AMG; c3_apps_p1024*.csv).
  16 nodes 16 nodes, 16..1024 ranks (c3_curve16.csv; twin c3_curve16_sim*.csv, final model).
  8 nodes  8 nodes, 128..1024 ranks (c3_curve8.csv; twin predicted before the runs,
           c3_curve16_sim_n8pred*.csv).
Output: data/c3_policies.csv and a summary on stdout.
"""
from __future__ import annotations

import csv
from pathlib import Path

DATOS = Path(__file__).resolve().parents[1] / "data"
APPS = ["gromacs", "pennant", "quicksilver", "amg"]

# 512 ranks: (measured, twin) per ranks per node 128/64/32/16 (tab:apps, compact placements)
S512 = {
    "gromacs": ([100.36, 80.80, 82.12, 69.69], [94.52, 85.32, 81.87, 70.10]),
    "pennant": ([39.87, 37.84, 37.43, 22.56], [39.39, 39.48, 39.71, 21.72]),
    "quicksilver": ([446.42, 379.96, 384.86, 337.17], [428.69, 398.86, 369.30, 315.44]),
    "amg": ([14.30, 11.55, 10.96, 6.34], [11.89, 10.83, 10.63, 6.04]),
}
RPN512 = [128, 64, 32, 16]


def best_meas(rows: list[dict], app: str, key: str) -> dict:
    out = {}
    for r in rows:
        if r["app"] == app and r[key] not in ("", "nan", "NA"):
            out[int(r["np"])] = min(out.get(int(r["np"]), 1e30), float(r[key]))
    return out


def curve_twin(tags_small: list[str], tags_big: list[str]) -> dict:
    """{(app, np): simulated} with the final model (same rule as gen_figs.fig_curve16)."""
    d = {}
    for tags, small in ((tags_big, False), (tags_small, True)):
        for tag in tags:
            f = DATOS / f"c3_curve16_sim{tag}.csv"
            if not f.exists():
                continue
            for r in csv.DictReader(open(f)):
                n = int(r["procesos"])
                if r["simulado_s"] not in ("", "nan") and (small is None or (n <= 128) == small):
                    d[(r["app"], n)] = float(r["simulado_s"])
    return d


def scenarios():
    sc = {}
    # 512 ranks
    for a in APPS:
        m, t = S512[a]
        sc[("512 ranks", a)] = {
            "cfgs": {f"{r}/node": (mm, tt) for r, mm, tt in zip(RPN512, m, t)},
            "fill": "128/node", "spread": "16/node"}
    # 1024 ranks (PENNANT, AMG)
    rows = []
    for f in ("c3_apps_p1024.csv", "c3_apps_p1024r32.csv"):
        rows += list(csv.DictReader(open(DATOS / f)))
    for a in ("pennant", "amg"):
        cf = {}
        for r in rows:
            if r["app"] == a and r["variante"] == "gemelo":
                cf[f"{r['colocacion'][1:]}/node"] = (float(r["medido_s"]), float(r["simulado_s"]))
        sc[("1024 ranks", a)] = {"cfgs": cf, "fill": "128/node", "spread": None}
    # 16 nodes
    meas = list(csv.DictReader(open(DATOS / "c3_curve16.csv")))
    tw = curve_twin(["_fit1sat", "_qssat"], ["_a", "_b", "_qsdet"])
    for a in APPS:
        mm = best_meas(meas, a, "medido_s")
        cf = {f"{n} ranks": (mm[n], tw[(a, n)]) for n in sorted(mm) if (a, n) in tw}
        sc[("16 nodes", a)] = {"cfgs": cf, "fill": f"{max(mm)} ranks", "spread": "256 ranks"}
    # 8 nodes (twin predicted before the runs)
    f8 = DATOS / "c3_curve8.csv"
    if f8.exists():
        meas8 = list(csv.DictReader(open(f8)))
        pred = {}
        for tag in ("_n8pred", "_n8predqs", "_n8predqs1024"):
            f = DATOS / f"c3_curve16_sim{tag}.csv"
            if f.exists():
                for r in csv.DictReader(open(f)):
                    if r["simulado_s"] not in ("", "nan"):
                        pred[(r["app"], int(r["procesos"]))] = float(r["simulado_s"])
        for a in APPS:
            mm = best_meas(meas8, a, "medido_s")
            cf = {f"{n} ranks": (mm[n], pred[(a, n)]) for n in sorted(mm) if (a, n) in pred}
            if len(cf) == len(mm):      # every size predicted (else the choice is incomplete)
                sc[("8 nodes", a)] = {"cfgs": cf, "fill": "1024 ranks", "spread": "128 ranks"}
    return sc


def main():
    out = []
    for (scen, app), d in scenarios().items():
        cf = d["cfgs"]
        best = min(cf, key=lambda k: cf[k][0])
        twin = min(cf, key=lambda k: cf[k][1])
        tb = cf[best][0]
        row = {"scenario": scen, "app": app, "best": best, "best_s": tb}
        for pol, k in (("fill", d["fill"]), ("spread", d["spread"]), ("twin", twin)):
            if k in cf:
                row[pol] = k
                row[f"{pol}_loss_pct"] = 100 * (cf[k][0] / tb - 1)
            else:
                row[pol], row[f"{pol}_loss_pct"] = "", float("nan")
        out.append(row)
        print(f"{scen:11s} {app:12s} best {best:10s} {tb:8.2f} s | " + " | ".join(
            f"{p} {row[p]:10s} {row[p + '_loss_pct']:+6.1f} %" for p in ("fill", "spread", "twin")))
    with open(DATOS / "c3_policies.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
