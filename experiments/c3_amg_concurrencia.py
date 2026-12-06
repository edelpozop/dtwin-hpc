"""AMG (512 processes, 128 per node) replayed with several SimGrid max-min concurrency limits.

With the tracer that writes each wait where the application waits, every AMG process has
hundreds of requests in flight; SimGrid then shares each link among tens of thousands of
flows and every event re-solves them all, so the replay slows down without end. The
option maxmin/concurrency-limit caps the flows that share a resource at once (the rest
wait their turn), much like a NIC that only progresses a bounded number of messages.
This script measures, per limit, the simulated time (vs the measured 14.30 s) and the
wall-clock cost. Run on a C3 compute node (simular_fase5-like job):
  TRACE=$DTWIN_DATA/fase5-d-r128-64574/trace-amg .venv/bin/python -u experiments/c3_amg_concurrencia.py
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dtwin.platforms import C3_FACTORS, C3_REDUCE_FACTOR, C3_SMPI_CFG, preset  # noqa: E402
from dtwin.simulate import simulate  # noqa: E402
from dtwin.traces import Trace, scale_reductions  # noqa: E402

TRACE = Path(os.environ["TRACE"])
LIMITS = [int(x) for x in os.environ.get("LIMITS", "-1 128 256 512").split()]
TIMEOUT = float(os.environ.get("TIMEOUT", 3000))
MEASURED = 14.30


def main():
    idx = TRACE / "trace.idx"
    names = [Path(l).name for l in idx.read_text().split()]
    idx.write_text("".join(f"{TRACE / n}\n" for n in names))
    tr = scale_reductions(Trace.load(idx), C3_REDUCE_FACTOR)
    plat = ROOT / "platforms" / "c3-uc3m-amg.xml"
    preset("c3-uc3m").write(plat)
    hosts = [f"node-{i // 128}" for i in range(tr.nprocs)]

    def run(lim):
        cfg = C3_SMPI_CFG + ((f"--cfg=maxmin/concurrency-limit:{lim}",) if lim > 0 else ())
        return lim, simulate(tr, plat, hosts, extra_cfg=cfg, factors=dict(C3_FACTORS), timeout=TIMEOUT)

    # print each result as soon as it arrives: a cancelled job keeps the finished ones
    with ThreadPoolExecutor(len(LIMITS)) as ex:
        for fut in as_completed([ex.submit(run, lim) for lim in LIMITS]):
            lim, r = fut.result()
            err = f"{100 * (r.makespan - MEASURED) / MEASURED:+.1f} %" if r.ok else "--"
            why = "" if r.ok else (r.log.strip().splitlines() or [""])[-1][:80]
            print(f"limit {lim:>5}: simulated {r.makespan:8.3f} s  error {err:>8}  wall {r.wall:7.0f} s  {why}")


if __name__ == "__main__":
    main()
