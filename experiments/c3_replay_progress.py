#!/usr/bin/env python3
"""Replays one trace in the C3 model and logs how fast it advances.

For replays too slow to finish (QE with 512 processes): the replay prints the simulated
and the wall-clock time every DTWIN_PROGRESS simulated seconds (dtwin_replay), so a run
of a few minutes tells how long the whole replay would take and whether an option (for
example maxmin/concurrency-limit) makes it faster.

  python experiments/c3_replay_progress.py <trace dir> <ranks per node> <log> [--cfg=...]
Environment: PROGRESS (simulated seconds between lines, default 1), LIMIT (wall-clock
seconds before killing the replay, default 600).
"""
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dtwin import config  # noqa: E402
from dtwin.platforms import C3_FACTORS, C3_REDUCE_FACTOR, C3_SMPI_CFG, preset, write_hostfile  # noqa: E402
from dtwin.simulate import DEFAULT_CFG, FACTOR_ENV  # noqa: E402
from dtwin.traces import Trace, scale_reductions  # noqa: E402

tdir, rpn, log, extra = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
limit = float(os.environ.get("LIMIT", 600))
tr = scale_reductions(Trace.load(tdir / "trace.idx"), C3_REDUCE_FACTOR)
with tempfile.TemporaryDirectory(prefix="dtwin-") as tmp:
    plat = Path(tmp) / "c3.xml"
    preset("c3-uc3m").write(plat)
    hf = write_hostfile([f"node-{i // rpn}" for i in range(tr.nprocs)], Path(tmp) / "hostfile")
    env = {**os.environ, **{FACTOR_ENV[k]: v for k, v in C3_FACTORS.items()},
           "DTWIN_PROGRESS": os.environ.get("PROGRESS", "1")}
    cmd = [str(config.SMPIRUN), "-np", str(tr.nprocs), "-platform", str(plat), "-hostfile", str(hf),
           *DEFAULT_CFG, *C3_SMPI_CFG, *extra, "-replay", str(tr.index), str(config.DTWIN_REPLAY)]
    t0 = time.time()
    with open(log, "w") as f:
        f.write(" ".join(extra) + "\n")
        f.flush()
        p = subprocess.Popen(cmd, cwd=tmp, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            f.write(f"killed after {limit:.0f} s\n")
    print(f"{log}: {time.time() - t0:.0f} s")
