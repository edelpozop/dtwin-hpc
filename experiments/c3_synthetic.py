"""Phase 4 on C3: processes per node, real run against simulation.

Data: c3/jobs/synthetic_ppn.sbatch (64106) and c3/jobs/synthetic_ppn_b.sbatch (64126). 256 ranks
of stencil2d (neighbours), fft_transpose (alltoall) and allreduce_train (allreduce) with
128, 64, 32, 16 and 8 processes per node on consecutive nodes (srv01.. = node-0..),
measured with the default collectives of HPC-X (UCC) and with Open MPI's (tuned), and
traces of the PMPI tracer captured in every placement.

Simulation (c3-uc3m model, C3_FACTORS):
  - own trace: every placement with the trace captured in that placement (the measured
    compute already includes the memory and cache contention of that occupancy);
  - trace at 128: every placement with the trace captured at 128 processes per node
    (what the twin would do with a single capture);
  with SMPI's default collectives and with the C3 configuration (algorithms chosen with
  osu_*, C3_SMPI_CFG, and cost of reductions x C3_REDUCE_FACTOR).

Outputs: data/c3_synthetic.csv, results/tables/c3_synthetic.tex,
results/figures/c3_synthetic.pdf.
Usage: .venv/bin/python experiments/c3_synthetic.py
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dtwin.platforms import C3_FACTORS, C3_REDUCE_FACTOR, C3_SMPI_CFG, preset  # noqa: E402
from dtwin.simulate import simulate  # noqa: E402
from dtwin.traces import Trace, scale_reductions  # noqa: E402

DATOS, TABLAS, FIGS = ROOT / "data", ROOT / "results" / "tables", ROOT / "results" / "figures"
for _d in (TABLAS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
MED = ROOT / "measurements"
F4, F4B = sorted(MED.glob("fase4-*"))[-1], sorted(MED.glob("fase4b-*"))[-1]
APPS = ["stencil2d", "fft_transpose", "allreduce_train"]
RPN = [128, 64, 32, 16, 8]
NP = 256
SEL = {"SMPI": ((), 1), "C3": (C3_SMPI_CFG, C3_REDUCE_FACTOR)}


def trace_dir(app, r):
    for base in (F4, F4B):
        d = base / f"trace-{app}-{r}"
        if (d / "trace.idx").exists():
            idx = d / "trace.idx"   # the tracer writes absolute paths of the C3
            idx.write_text("".join(f"{d / Path(l).name}\n" for l in idx.read_text().split()))
            return d
    raise FileNotFoundError(f"trace-{app}-{r}")


def times(f):
    t = defaultdict(list)
    for r in csv.DictReader(open(f)):
        if r["tiempo_s"] not in ("", "NA"):
            t[(r["app"], int(r["procesos_por_nodo"]))].append(float(r["tiempo_s"]))
    return {k: min(v) for k, v in t.items()}       # best of the repetitions


def main():
    for d in (DATOS, TABLAS, FIGS):
        d.mkdir(parents=True, exist_ok=True)
    ucc, tuned = times(F4 / "tiempos.csv"), times(F4B / "tiempos_tuned.csv")
    plat = ROOT / "platforms" / "synthetic-c3-uc3m.xml"
    preset("c3-uc3m").write(plat)
    jobs = []
    for app in APPS:
        for r in RPN:
            for src in ("propia", 128):
                for sel in SEL:
                    tr_r = r if src == "propia" else 128
                    tr = Trace.load(trace_dir(app, tr_r) / "trace.idx")
                    if SEL[sel][1] != 1:
                        tr = scale_reductions(tr, SEL[sel][1])
                    jobs.append((app, r, src, sel, tr))
    with ThreadPoolExecutor(15) as ex:
        res = list(ex.map(lambda j: simulate(j[4], plat, [f"node-{i // j[1]}" for i in range(NP)],
                                             extra_cfg=SEL[j[3]][0], factors=C3_FACTORS), jobs))
    S = {(a, r, src, sel): x.makespan for (a, r, src, sel, _), x in zip(jobs, res)}
    with open(DATOS / "c3_synthetic.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["app", "procesos_por_nodo", "medido_ucc_s", "medido_tuned_s", "traza", "selector", "simulado_s"])
        for (a, r, src, sel), t in S.items():
            w.writerow([a, r, ucc[(a, r)], tuned.get((a, r), ""), src, sel, t])
    for app in APPS:
        print(f"\n{app}")
        print("  measured UCC   " + "  ".join(f"{ucc[(app, r)]:7.3f}" for r in RPN))
        if (app, 128) in tuned:
            print("  measured tuned " + "  ".join(f"{tuned[(app, r)]:7.3f}" for r in RPN))
        for src in ("propia", 128):
            for sel in SEL:
                print(f"  {str(src):>6} {sel:<5} " + "  ".join(
                    f"{S[(app, r, src, sel)]:7.3f} ({100 * (S[(app, r, src, sel)] - ucc[(app, r)]) / ucc[(app, r)]:+4.0f}%)"
                    for r in RPN))
    table(ucc, tuned, S)
    figure(ucc, tuned, S)


def table(ucc, tuned, S):
    t = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Application & Source & " + " & ".join(f"{r}/node" for r in RPN) + r" \\", r"\midrule"]
    for app in APPS:
        name = app.replace("_", r"\_")
        t.append(f"\\code{{{name}}} & measured, UCC (s) & " + " & ".join(f"{ucc[(app, r)]:.3f}" for r in RPN) + r" \\")
        if (app, 128) in tuned:
            t.append(" & measured, tuned (s) & " + " & ".join(f"{tuned[(app, r)]:.3f}" for r in RPN) + r" \\")
        for src, sel, lab in (("propia", "C3", "traza propia, C3"), ("propia", "SMPI", "traza propia, SMPI"),
                              (128, "C3", "traza a 128, C3")):
            t.append(f" & {lab} & " + " & ".join(
                f"{100 * (S[(app, r, src, sel)] - ucc[(app, r)]) / ucc[(app, r)]:+.0f}\\,\\%" for r in RPN) + r" \\")
        t.append(r"\midrule")
    t[-1] = r"\bottomrule"
    t.append(r"\end{tabular}")
    (TABLAS / "c3_synthetic.tex").write_text("\n".join(t) + "\n")


def figure(ucc, tuned, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    x = list(range(len(RPN)))
    for ax, app in zip(axes, APPS):
        ax.plot(x, [ucc[(app, r)] for r in RPN], "ko-", label="measured (UCC)")
        if (app, 128) in tuned:
            ax.plot(x, [tuned[(app, r)] for r in RPN], "kx:", label="measured (tuned)")
        ax.plot(x, [S[(app, r, "propia", "C3")] for r in RPN], "C0s-", ms=4, label="simulated, own trace")
        ax.plot(x, [S[(app, r, 128, "C3")] for r in RPN], "C1--", label="simulated, trace at 128")
        ax.set_xticks(x)
        ax.set_xticklabels([str(r) for r in RPN])
        ax.set_xlabel("processes per node")
        ax.set_ylabel("time (s)")
        ax.set_yscale("log")
        ax.set_title(app, fontsize=9)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "c3_synthetic.pdf")


if __name__ == "__main__":
    main()
