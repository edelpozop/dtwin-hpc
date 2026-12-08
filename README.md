# dtwin: a digital twin of an HPC cluster from user-level information

`dtwin` predicts how long an MPI job will take on a production cluster for a given
number of nodes, processes per node and choice of nodes, before running it. It is built
on [SimGrid/SMPI](https://simgrid.org) and is calibrated only with what a regular user can
obtain: the cable map of the network, MPI micro-benchmarks and traces of the application.
No administrator access, routing tables or hardware counters are needed.

The repository contains the method and everything used to validate it on the C3 cluster
of Universidad Carlos III de Madrid (85 AMD EPYC nodes with 128 cores, InfiniBand HDR100
fat tree with oversubscribed uplinks), with GROMACS, Quantum ESPRESSO, PENNANT,
Quicksilver and AMG on up to 1024 processes.

Main pieces:

| Piece | What it does |
|---|---|
| `tools/pmpi_tracer/` | PMPI tracer for production MPI stacks (`LD_PRELOAD`, no recompilation). Writes SimGrid time-independent (TI) traces, keeps collectives on sub-communicators (compact form), handles requests that Open MPI/UCX completes on creation. |
| `tools/dtwin_replay.cpp` | SMPI replayer with location-dependent network factors (inside/between nodes), per-call CPU costs, the occupancy compute profile, OS noise of full nodes, compact collectives and tag folding. |
| `dtwin/` | Python package: platform generation (presets of real clusters), trace handling and checks, simulation driver, command-line interface. |
| `experiments/` | Scripts that calibrate the model and compare it with the measurements of the cluster. |
| `c3/` | Slurm jobs, application setup and fitted factors for the C3 cluster (the template for another cluster). |
| `data/` | Measured and simulated results (CSV) behind every number of the paper. |

## Requirements

- Linux, a C/C++ compiler with C++17, CMake >= 3.12.
- SimGrid 4.1 built from source (with Fortran if you replay Fortran applications under
  SMPI). The default location is `/opt/simgrid-4.1`; set `SIMGRID_ROOT` otherwise.
- Python >= 3.10 with numpy (matplotlib for the figures).
- To trace real runs: the MPI library of the cluster (tested with Open MPI 4.1 + UCX,
  NVIDIA HPC-X 2.22).

## Installation

```bash
git clone <repository-url> dtwin && cd dtwin
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[figures]"

make tools      # build-tools/: dtwin_replay and route_matrix (S4U tools)
make            # build/: synthetic MPI applications under SMPI (stencil2d, fft_transpose, allreduce_train)
make native     # build-native/: tracer (libdtwin_trace.so), timer (libmpi_timer.so) and native apps
make test       # unit tests
```

Optional builds (sources are downloaded into `third_party/`, nothing is installed system-wide):

```bash
./scripts/build_coral2.sh    # Quicksilver, AMG, PENNANT (CORAL-2 proxies) under SMPI
./scripts/build_apps.sh      # GROMACS 2025.3 and Quantum ESPRESSO 7.5 (native) + small inputs
./scripts/build_baselines.sh # Scotch (mapping baseline) and NPB-DT
```

## Quick start (laptop, no cluster)

```bash
# A platform from a preset (fat trees, dragonflies, tori, and the model of the C3)
python -m dtwin platform --preset fattree-64 -o platforms/fattree-64.xml
python -m dtwin topo platforms/fattree-64.xml

# A trace: captured from an SMPI run, or synthetic
python -m dtwin capture stencil2d -n 16 --args "512 10" -o traces/stencil2d-16
python -m dtwin synth random -n 32 --degree 3 --bytes 4000000 -o traces/syn-random-32
python -m dtwin check traces/stencil2d-16/trace.idx      # consistency before replaying
python -m dtwin profile traces/stencil2d-16/trace.idx --show
```

Replaying a trace on a platform with rank `i` on host `hosts[i]`:

```python
from dtwin.platforms import preset, C3_FACTORS, C3_SMPI_CFG
from dtwin.simulate import simulate
from dtwin.traces import Trace

plat = preset("c3-uc3m").write("platforms/c3-uc3m.xml")     # model of the C3
trace = Trace.load("traces/stencil2d-16/trace.idx")
hosts = [f"node-{i // 8}" for i in range(trace.nprocs)]      # 8 ranks per node
r = simulate(trace, plat, hosts, extra_cfg=C3_SMPI_CFG, factors=C3_FACTORS)
print(r.ok, r.makespan, "s simulated,", r.wall, "s of wall-clock time")
```

## Tracing a real application

The tracer is preloaded into the unmodified binary:

```bash
mpirun -np 512 -x LD_PRELOAD=$PWD/build-native/libdtwin_trace.so \
       -x DTWIN_TRACE_DIR=/scratch/trace-myapp -x DTWIN_COMPACT=1 -x DTWIN_POLL=drop \
       -x DTWIN_HOST_SPEED=12.909e9 ./myapp ...
```

- `DTWIN_HOST_SPEED`: flop/s of one core as SMPI measures it
  (`smpirun --cfg=smpi/host-speed:auto`, see `c3/jobs/net_pairs.sbatch`); compute time is
  converted to flops with it and the platform must use the same speed.
- `DTWIN_COMPACT=1`: one line per collective on a sub-communicator; `dtwin_replay`
  expands it at replay time. Needed for codes like Quantum ESPRESSO (285 GB -> 5 GB).
- `DTWIN_POLL=drop`: the time after a failed `MPI_Test` (busy polling) is not counted
  as compute.
- `DTWIN_STATS=1` also writes the real time spent in every MPI function
  (`DTWIN_STATS=only`: statistics without the trace, for cheap calibration runs).

All options are documented at the top of `tools/pmpi_tracer/dtwin_trace.c`; the options of
the replay (`DTWIN_*` environment variables, set through `factors=` in
`dtwin.simulate.simulate`) at the top of `tools/dtwin_replay.cpp`.

Estimate the trace size with a small run first: an expanded trace of Quantum ESPRESSO with
512 processes took about 285 GB.

## Building the twin of a cluster

The steps below are the ones followed for the C3. Every job in `c3/jobs/` documents its
variables in its header; `c3/env.sh` loads the modules of that cluster and must be adapted
to another one. On the cluster the repository is expected in `$DTWIN_ROOT` (default
`~/simgrid_smpi`); `scripts/c3_sync.sh` copies it there from a workstation and
`scripts/c3.sh` runs (and logs) a command on the login node. Put the login in a file
`.c3.env` at the root of the repository (not versioned):

```bash
C3_HOST=user@login.cluster.example
```

1. **Build on the cluster.** Put the SimGrid 4.1 sources in `third_party/src/simgrid-4.1`
   and run `sbatch c3/jobs/build.sbatch` (SimGrid with Fortran, tools, tracer, Python
   environment); `c3/jobs/build_apps.sbatch` builds the applications.
2. **Describe the network.** Write a preset in `dtwin/platforms.py` with the leaves, the
   node links and the uplinks of every leaf, from the cable map (`ibnetdiscover`) and the
   Slurm topology. The C3 presets (`c3-uc3m`, optimistic bound with aggregated uplinks,
   and `c3-uc3m-cables`, pessimistic bound with one link per cable and D-mod-K routes)
   are the example.
3. **Calibrate point-to-point communication.** `c3/jobs/net_pairs.sbatch`,
   `net_node.sbatch`, `net_uplink.sbatch` and `net_congestion.sbatch` run the OSU
   benchmarks between pairs of nodes, inside a node and across leaves. Then
   `experiments/c3_calibration.py` fits the latency factors, the bandwidth factor and the
   CPU cost of each send, separately inside and between nodes (`C3_FACTORS`), and
   `experiments/c3_uplinks_node.py` checks the uplinks and the memory of the node.
4. **Choose the collective algorithms.** `c3/jobs/coll.sbatch` measures the collectives
   of the production MPI and `experiments/c3_collectives.py` picks the SMPI algorithm
   that reproduces each one (`C3_SMPI_CFG`, `C3_REDUCE_FACTOR`).
5. **Trace the application** at 128, 32 and 16 processes per node
   (`c3/jobs/apps.sbatch` with `TRACE=1`). The trace at full nodes is the one the twin
   replays; the other two give the **occupancy profile** f(n), the compute time per
   process as a function of the processes per node (`experiments/c3_apps.py`).
6. **Measure the full-node effects** without traces: OS preemptions
   (`c3/jobs/sched.sbatch` + `experiments/c3_sched.py`) and the extra CPU time of
   `MPI_Isend`/`MPI_Irecv` (`apps.sbatch` with `STATS=1` + `experiments/c3_occfactors.py`),
   written to `c3/factors/occ-<app>.json`.
7. **Predict.** `experiments/c3_apps.py` compares the twin with measured placements;
   `experiments/c3_sweep.py` sweeps processes per node and node choices and reports the
   fastest and the cheapest configuration; `experiments/c3_curve.py` predicts how many
   processes to start on a fixed allocation; `experiments/c3_policies.py` compares the
   choice of the twin with the Slurm default and a fixed spreading rule;
   `experiments/c3_mapping.py` + `c3/jobs/mapping.sbatch` compare the default rank order
   with the orders of Scotch and TopoMatch on the same cores (needs both tools in
   `third_party/install/`).

Simulations of 512 or more processes take minutes to an hour each and several GB of
memory; on the C3 they run as cheap single-node jobs
(`SCRIPT=<script> sbatch c3/jobs/simulate.sbatch`).

## Reproducing the results of the paper

`data/` holds the measured and simulated values behind every table and figure (see
`data/README.md`). The raw measurements (OSU outputs, run logs, per-rank MPI statistics)
are published separately; place them in `measurements/` (or set `MEAS_ROOT`) to rerun the
analysis scripts. Traces are not distributed because of their size: they can be
regenerated with the jobs in `c3/jobs/`.

| Paper | Script | Data |
|---|---|---|
| Network calibration | `experiments/c3_calibration.py`, `c3_uplinks_node.py` | `data/c3_calibration_*.csv`, `c3_uplinks.csv`, `c3_node_memory.csv`, `c3_factors.txt` |
| Collectives | `experiments/c3_collectives.py` | `data/c3_collectives.csv` |
| Occupancy profile (synthetic apps) | `experiments/c3_synthetic.py` | `data/c3_synthetic*.csv`, `c3_occupancy_profile.csv` |
| Full nodes: preemptions and per-call cost | `experiments/c3_sched.py`, `c3_occfactors.py`, `c3_mpistats.py` | `data/c3_sched.csv`, `c3/factors/` |
| Tracer overhead | `experiments/c3_tracer_overhead.py` | `data/c3_tracer_overhead.csv` |
| Applications with 512 processes | `experiments/c3_apps.py` | `data/c3_apps*.csv` |
| Choosing a configuration | `experiments/c3_sweep.py` | `data/c3_sweep*.csv` |
| 1024 processes | `experiments/c3_apps.py` (`BATCH=p1024-`) | `data/c3_apps_p1024*.csv` |
| Fixed allocation (16 and 8 nodes) | `experiments/c3_curve.py` | `data/c3_curve16*.csv`, `c3_curve8.csv` |
| Comparison with simple policies | `experiments/c3_policies.py` | `data/c3_policies.csv` |
| Rank reordering (Scotch, TopoMatch) | `experiments/c3_mapping.py` | `data/c3_comm_*.npz`, `c3_mapping_metrics.csv`, `c3_mapping.csv`, `c3/mappings/` |

## Known issues

- SMPI 4.1 detects a deadlock in a replay but exits successfully and prints the time at
  which the simulation stopped. `dtwin.simulate` treats any deadlock report as a failure;
  check `SimResult.ok` before using a time.
- Traces of codes that poll with `MPI_Test` (Quicksilver) need `waitany=1` in the replay
  factors, and with 16 or more processes per node a high
  `--cfg=smpi/send-is-detached-thresh` (see `c3/factors/occ-quicksilver.json` and the
  header of `tools/dtwin_replay.cpp`).
- Some CSV column names are in Spanish (the project started as a Spanish thesis work);
  `data/README.md` has a glossary. The result directories written by the jobs keep their
  original prefixes: `fase4-*` are the synthetic applications (`synthetic_ppn.sbatch`)
  and `fase5-*` the application runs (`apps.sbatch`, `curve.sh`); each holds a
  `tiempos.csv` (run times). `mapping.sbatch` writes `fase5-map-*` with a `times.csv`.

## Citation and license

The paper describing the method is under review; the reference will be added here.
Copyright 2026 Elias Del Pozo Puñal. Licensed under the Apache License, Version 2.0
(see `LICENSE` and `NOTICE`).
