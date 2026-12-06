"""Digital Twin engine: re-simulates a TI trace with a given mapping.

``simulate(trace, platform, hosts)`` runs ``smpirun -replay`` where
``hosts[i]`` is the physical host of rank i, and returns the simulated
makespan. Each call is an independent process, so it parallelizes trivially
(``simulate_many``) to generate training episodes in bulk.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import config
from .platforms import write_hostfile
from .traces import Trace

_SIM_TIME = re.compile(r"Simulated time: ([0-9.eE+-]+)")

# Default options for a fast and quiet replay.
DEFAULT_CFG = (
    "--cfg=smpi/display-timing:yes",
    "--cfg=smpi/privatization:no",   # replay does not need to privatize globals: much faster
    "--log=root.thres:critical",
    "--log=smpi_utils.thres:info",   # keeps the "Simulated time" line
)


@dataclass
class SimResult:
    makespan: float          # simulated time (s); inf if it failed
    wall: float              # wall-clock time the simulation took (s)
    ok: bool
    log: str = ""


FACTOR_ENV = {"lat": "DTWIN_LAT_FACTOR", "bw": "DTWIN_BW_FACTOR",
              "lat_local": "DTWIN_LAT_FACTOR_LOCAL", "bw_local": "DTWIN_BW_FACTOR_LOCAL",
              "ois": "DTWIN_OIS", "ois_local": "DTWIN_OIS_LOCAL", "cpu_occ": "DTWIN_CPU_OCC", "waitany": "DTWIN_WAITANY",
              "a2a_bruck": "DTWIN_A2A_BRUCK", "msg_nic": "DTWIN_MSG_NIC", "msg_shm": "DTWIN_MSG_SHM",
              "simstats": "DTWIN_SIMSTATS",   # directory: simulated time per operation
              "noise": "DTWIN_NOISE", "noise_seed": "DTWIN_NOISE_SEED",   # OS noise of busy nodes
              "noprog": "DTWIN_NOPROG",   # bytes: no asynchronous progress above that size
              "call_cost": "DTWIN_CALL_COST",   # CPU time per call by occupancy
              "allreduce_rs": "DTWIN_ALLREDUCE_RS"}   # sub-comm allreduce as mvapich2_rs (2: all sizes)


def simulate(trace: Trace, platform: str | Path, hosts: Sequence[str],
             extra_cfg: Sequence[str] = (), timeout: float = 600,
             factors: dict[str, str] | None = None) -> SimResult:
    """Replay `trace` with rank i on hosts[i].

    factors: piecewise SMPI factors "T:v;T:v" per location, keys lat/bw (between
    hosts) and lat_local/bw_local (inside a host), plus the CPU cost of MPI_Isend
    "T:a:b" (a + b*size seconds) in ois/ois_local, the per-node message engines msg_nic/msg_shm
    (same format, see dtwin_replay.cpp), e.g. platforms.C3_FACTORS, and
    cpu_occ "n:f;..." to scale computations by node occupancy (see dtwin_replay.cpp). They
    replace smpi/lat-factor and smpi/bw-factor (do not pass those in extra_cfg) and
    need the dtwin_replay tool (make tools). Traces captured with DTWIN_COMPACT=1
    (x_* lines) also need it: pass factors={} if no factor is wanted."""
    if len(hosts) != trace.nprocs:
        raise ValueError(f"The mapping has {len(hosts)} hosts but the trace has {trace.nprocs} ranks")
    with tempfile.TemporaryDirectory(prefix="dtwin-") as tmp:
        hf = write_hostfile(list(hosts), Path(tmp) / "hostfile")
        replay, env = config.REPLAY_BIN, None
        if factors is not None:   # {} = dtwin_replay without factors (e.g. compact traces)
            replay = config.DTWIN_REPLAY
            env = {**os.environ, **{FACTOR_ENV[k]: v for k, v in factors.items()}}
        cmd = [str(config.SMPIRUN), "-np", str(trace.nprocs), "-platform", str(Path(platform).resolve()),
               "-hostfile", str(hf), *DEFAULT_CFG, *extra_cfg,
               "-replay", str(trace.index), str(replay)]
        t0 = time.perf_counter()
        # own process group: smpirun is a script that starts smpimain, and on a timeout
        # the whole group must be killed, otherwise smpimain keeps running orphaned
        proc = subprocess.Popen(cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                env=env, start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return SimResult(float("inf"), time.perf_counter() - t0, False, "timeout")
        wall = time.perf_counter() - t0
        res = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    out = res.stdout + res.stderr
    m = _SIM_TIME.search(out)
    # a replay that deadlocks still exits with 0 and prints the time it stopped at:
    # that is not a valid makespan
    if res.returncode != 0 or not m or "Deadlock detected" in out:
        return SimResult(float("inf"), wall, False, out[-4000:])
    return SimResult(float(m.group(1)), wall, True)


def simulate_many(jobs: Sequence[tuple[Trace, str | Path, Sequence[str]]], workers: int = 4,
                  extra_cfg: Sequence[str] = (), factors: dict[str, str] | None = None) -> list[SimResult]:
    """Simulate several (trace, platform, hosts) jobs in parallel."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(simulate, t, p, h, extra_cfg, 600, factors) for t, p, h in jobs]
        return [f.result() for f in futs]
