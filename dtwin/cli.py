"""Command-line interface:  python -m dtwin <command> ...

  platform  generates an XML platform (preset or parameters)
  topo      summarizes the topology (hop distribution)
  capture   runs an MPI app under SMPI and stores its TI trace
  synth     generates a synthetic TI trace
  profile   extracts the profile (communication matrix) of a trace
  check     checks the consistency of a trace (matching, unknown actions)
  compare   compares mappers on (trace, platform) by simulating each one
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import numpy as np

from . import mapping as mp
from .platforms import PRESETS, ClusterSpec, preset
from .simulate import simulate_many
from .topology import load_topology
from .traces import Trace, capture, check_trace, comm_profile
from .workloads import synthetic_trace


def cmd_platform(a):
    if a.preset:
        spec = preset(a.preset, **({"cores": a.cores} if a.cores else {}))
    else:
        spec = ClusterSpec(a.kind.upper(), a.params, cores=a.cores or 1)
    if a.bw: spec.bw = a.bw
    if a.lat: spec.lat = a.lat
    out = spec.write(a.output)
    print(f"{out}: {spec.kind} {spec.topo_parameters} -> {spec.num_nodes} nodes x {spec.cores} cores")


def cmd_topo(a):
    t = load_topology(a.platform)
    off = ~np.eye(t.num_hosts, dtype=bool)
    vals, counts = np.unique(t.hops[off], return_counts=True)
    print(f"{a.platform}: {t.num_hosts} hosts, {t.cores.sum()} cores")
    print("  saltos: " + "  ".join(f"{v}:{c / off.sum():.1%}" for v, c in zip(vals, counts)))
    print(f"  mean latency {t.latency[off].mean() * 1e6:.2f} us, max {t.latency.max() * 1e6:.2f} us")


def cmd_capture(a):
    tr = capture(a.app, a.np, a.output, shlex.split(a.args), platform=a.platform, host_speed=a.host_speed,
                 method=a.method)
    prof = comm_profile(tr)
    prof.save(Path(a.output) / "profile.npz")
    print(f"Traza: {tr.index}\n{prof.summary()}")


def cmd_synth(a):
    tr = synthetic_trace(a.pattern, a.np, a.output, msg_bytes=a.bytes, iters=a.iters, flops=a.flops,
                         degree=a.degree, seed=a.seed, flops_jitter=a.jitter)
    prof = comm_profile(tr)
    prof.save(Path(a.output) / "profile.npz")
    print(f"Traza: {tr.index}\n{prof.summary()}")


def cmd_profile(a):
    prof = comm_profile(Trace.load(a.trace))
    print(prof.summary())
    if a.output:
        prof.save(a.output)
        print(f"Guardado en {a.output}")
    if a.show:
        np.set_printoptions(linewidth=200, precision=1)
        print((prof.bytes / 1024).round(1), "(KiB)")


def cmd_check(a):
    issues = check_trace(Trace.load(a.trace), limit=0)
    if not issues:
        print("consistent trace: no problems found")
        return
    print(f"{len(issues)} problems (showing {min(len(issues), a.max)}):")
    for i in issues[: a.max]:
        print("  " + i)
    sys.exit(1)


def cmd_compare(a):
    trace = Trace.load(a.trace)
    prof = comm_profile(trace)
    topo = load_topology(a.platform)
    rng = np.random.default_rng(a.seed)
    cap = mp.default_capacity(topo, a.ranks_per_host)
    if a.occupied:
        cap = mp.fragment(cap, a.occupied, rng)
    D = topo.distance("hops")
    names = a.mappers.split(",")
    maps = {n: mp.MAPPERS[n](prof.bytes, topo, cap, rng) for n in names}
    res = simulate_many([(trace, a.platform, mp.to_hosts(m, topo)) for m in maps.values()], workers=a.jobs)

    ref = names[0]
    ref_hb = mp.hop_bytes(prof.bytes, D, maps[ref])
    ref_T = res[0].makespan
    print(f"trace={trace.index.parent.name} N={trace.nprocs}  platform={Path(a.platform).name} "
          f"M={topo.num_hosts}  free hosts={int((cap > 0).sum())}  reference={ref}")
    print(f"{'mapper':<14}{'hop-bytes':>12}{'makespan (s)':>16}{'speedup':>10}{'sim wall (s)':>14}")
    for n, m, r in zip(names, maps.values(), res):
        hb = mp.hop_bytes(prof.bytes, D, m)
        sp = ref_T / r.makespan if r.ok else float("nan")
        T = f"{r.makespan:.6g}" if r.ok else "FALLO"
        print(f"{n:<14}{hb / ref_hb:>12.3f}{T:>16}{sp:>10.3f}{r.wall:>14.2f}")
        if not r.ok and a.verbose:
            print(r.log, file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="dtwin", description="Digital twin of an HPC cluster (SimGrid/SMPI)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("platform", help="write a platform XML")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--preset", choices=list(PRESETS))
    s.add_argument("--kind", choices=["fat_tree", "dragonfly", "torus", "flat"])
    s.add_argument("--params", help='topo_parameters, p.ej. "2;8,8;1,4;1,1"')
    s.add_argument("--cores", type=int, default=None, help="cores per node (default: the preset's, or 1)")
    s.add_argument("--bw"); s.add_argument("--lat")
    s.set_defaults(func=cmd_platform)

    s = sub.add_parser("topo", help="summary of the topology")
    s.add_argument("platform")
    s.set_defaults(func=cmd_topo)

    s = sub.add_parser("capture", help="capture the TI trace of an MPI app")
    s.add_argument("app", help="binary name in build/ or path")
    s.add_argument("-n", "--np", type=int, required=True)
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--args", default="", help="arguments of the app (quoted)")
    s.add_argument("--platform", help="capture platform (default: flat cluster)")
    s.add_argument("--host-speed", default="auto",
                   help='speed of this machine to convert time to flops ("auto" or e.g. "8Gf")')
    s.add_argument("--method", choices=["smpi", "pmpi"], default="smpi",
                   help="smpi: SMPI's -trace-ti; pmpi: dtwin tracer (needed with sub-communicators)")
    s.set_defaults(func=cmd_capture)

    s = sub.add_parser("synth", help="write a synthetic TI trace")
    s.add_argument("pattern", choices=["stencil2d", "stencil3d", "ring", "random", "alltoall", "allreduce"])
    s.add_argument("-n", "--np", type=int, required=True)
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--bytes", type=int, default=1 << 20)
    s.add_argument("--iters", type=int, default=10)
    s.add_argument("--flops", type=float, default=1e8)
    s.add_argument("--degree", type=int, default=4)
    s.add_argument("--jitter", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synth)

    s = sub.add_parser("profile", help="communication matrix of a trace")
    s.add_argument("trace", help="fichero .idx")
    s.add_argument("-o", "--output")
    s.add_argument("--show", action="store_true")
    s.set_defaults(func=cmd_profile)

    s = sub.add_parser("check", help="check the consistency of a trace before replaying it")
    s.add_argument("trace", help="fichero .idx")
    s.add_argument("--max", type=int, default=20, help="maximum number of problems to show")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("compare", help="compara mapeadores simulando en SimGrid")
    s.add_argument("trace"); s.add_argument("platform")
    s.add_argument("--mappers", default="linear,round_robin,random,greedy,greedy_swap")
    s.add_argument("--ranks-per-host", type=int, default=None)
    s.add_argument("--occupied", type=float, default=0.0, help="fraction of hosts used by other jobs")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("-j", "--jobs", type=int, default=4)
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_compare)

    a = p.parse_args(argv)
    try:
        a.func(a)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
