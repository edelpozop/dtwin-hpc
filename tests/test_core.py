"""Basic tests of the Digital Twin.  Run:  make test"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dtwin import config
from dtwin import mapping as mp
from dtwin.platforms import preset
from dtwin.topology import Topology, load_topology
from dtwin.traces import comm_profile
from dtwin.workloads import neighbors, synthetic_trace

HAVE_SIMGRID = config.SMPIRUN.exists() and config.ROUTE_MATRIX.exists()


def line_topology(m: int, cores: int = 1) -> Topology:
    idx = np.arange(m)
    hops = np.abs(idx[:, None] - idx[None, :])
    return Topology([f"node-{i}" for i in range(m)], np.full(m, cores), hops, hops * 1e-6,
                    np.full((m, m), 1e9))


class TestWorkloads(unittest.TestCase):
    def test_stencil_neighbors_symmetric(self):
        for pat, n in [("stencil2d", 16), ("stencil3d", 27), ("ring", 8), ("random", 20)]:
            nb = neighbors(pat, n)
            for r, ns in enumerate(nb):
                for q in ns:
                    self.assertIn(r, nb[q], f"{pat}: {r}->{q} is not symmetric")

    def test_profile_of_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            tr = synthetic_trace("ring", 6, d, msg_bytes=1000, iters=3, flops=10)
            p = comm_profile(tr)
            self.assertEqual(p.bytes[0, 1], 3000)
            self.assertEqual(p.bytes[0, 5], 3000)
            self.assertEqual(p.bytes[0, 3], 0)
            np.testing.assert_allclose(p.flops, 30)

    def test_profile_alltoall(self):
        with tempfile.TemporaryDirectory() as d:
            p = comm_profile(synthetic_trace("alltoall", 4, d, msg_bytes=10, iters=2))
            expected = 20 * (1 - np.eye(4))
            np.testing.assert_allclose(p.bytes, expected)


class TestCheckTrace(unittest.TestCase):
    def test_synthetic_traces_are_consistent(self):
        from dtwin.traces import check_trace
        with tempfile.TemporaryDirectory() as d:
            for pat in ("ring", "stencil2d", "random"):
                self.assertEqual(check_trace(synthetic_trace(pat, 8, Path(d) / pat, iters=2)), [])

    def test_detects_truncation_and_unknown_actions(self):
        from dtwin.traces import Trace, check_trace
        with tempfile.TemporaryDirectory() as d:
            r0, r1 = Path(d) / "r0.txt", Path(d) / "r1.txt"
            r0.write_text("0 init\n0 send 1 5 100 6\n0 testall\n0 finalize\n")
            r1.write_text("1 init\n1 recv 0 5 10 6\n1 finalize\n")
            idx = Path(d) / "t.idx"
            idx.write_text(f"{r0}\n{r1}\n")
            issues = check_trace(Trace.load(idx))
            self.assertTrue(any("testall" in i for i in issues))
            self.assertTrue(any("receives 10 B" in i for i in issues))


class TestTrimTrace(unittest.TestCase):
    def test_trimmed_trace_is_consistent_and_shorter(self):
        from dtwin.traces import check_trace, trim_trace
        with tempfile.TemporaryDirectory() as d:
            for pat in ("stencil2d", "random", "allreduce"):
                full = synthetic_trace(pat, 8, Path(d) / pat, msg_bytes=1000, iters=10, flops=1e6)
                t = trim_trace(full, Path(d) / f"{pat}-trim", 0.3)
                self.assertEqual(check_trace(t, limit=0), [], pat)
                pf, pt = comm_profile(full), comm_profile(t)
                self.assertLess(pt.flops.sum(), 0.5 * pf.flops.sum(), pat)
                self.assertGreater(pt.flops.sum(), 0.1 * pf.flops.sum(), pat)


class TestMapping(unittest.TestCase):
    def setUp(self):
        self.topo = line_topology(16)
        with tempfile.TemporaryDirectory() as d:
            self.prof = comm_profile(synthetic_trace("ring", 8, d, msg_bytes=100, iters=1))

    def test_capacity_respected(self):
        rng = np.random.default_rng(1)
        cap = mp.fragment(mp.default_capacity(self.topo), 0.25, rng)
        # congestion and Scotch mappers need a real platform: tested in TestPlatformMappers
        for name, f in mp.MAPPERS.items():
            if name.startswith(("congestion", "scotch")):
                continue
            m = f(self.prof.bytes, self.topo, cap, rng)
            self.assertEqual(len(m), 8, name)
            used = np.bincount(m, minlength=16)
            self.assertTrue((used <= cap).all(), f"{name} violates the capacity")

    def test_greedy_beats_random(self):
        rng = np.random.default_rng(0)
        cap = mp.default_capacity(self.topo)
        D = self.topo.distance()
        hb_r = np.mean([mp.hop_bytes(self.prof.bytes, D, mp.random(self.prof.bytes, self.topo, cap, rng))
                        for _ in range(20)])
        hb_g = mp.hop_bytes(self.prof.bytes, D, mp.greedy_swap(self.prof.bytes, self.topo, cap))
        self.assertLess(hb_g, hb_r)

    def test_swap_never_worse(self):
        rng = np.random.default_rng(3)
        cap = mp.default_capacity(self.topo)
        D = self.topo.distance()
        for _ in range(10):
            m0 = mp.random(self.prof.bytes, self.topo, cap, rng)
            m1 = mp.swap_refine(m0, self.prof.bytes, D, cap)
            self.assertLessEqual(mp.hop_bytes(self.prof.bytes, D, m1), mp.hop_bytes(self.prof.bytes, D, m0) + 1e-9)


@unittest.skipUnless(HAVE_SIMGRID, "SimGrid or route_matrix not available (make tools)")
class TestPlatformMappers(unittest.TestCase):
    def test_capacity_and_routes(self):
        from dtwin import scotch
        from dtwin.topology import load_routes
        with tempfile.TemporaryDirectory() as d:
            plat = preset("fattree-64").write(Path(d) / "ft.xml")
            topo = load_topology(plat)
            R = load_routes(plat)
            # same leaf: node -> leaf -> node; different leaves go through a core switch
            self.assertEqual(len(R.route(0, 1)), topo.hops[0, 1])
            self.assertEqual(len(R.route(0, 63)), topo.hops[0, 63])
            prof = comm_profile(synthetic_trace("random", 16, Path(d) / "tr", msg_bytes=1000, iters=1))
            rng = np.random.default_rng(0)
            cap = mp.fragment(mp.default_capacity(topo), 0.5, rng)
            names = ["congestion", "congestion_swap"] + (["scotch_linear", "scotch"] if scotch.available() else [])
            for name in names:
                m = mp.MAPPERS[name](prof.bytes, topo, cap, rng)
                self.assertEqual(len(m), 16, name)
                self.assertTrue((np.bincount(m, minlength=64) <= cap).all(), f"{name} violates the capacity")
            # the congestion mapper should not be worse than random on its own objective
            mc = mp.MAPPERS["congestion_swap"](prof.bytes, topo, cap, rng)
            mr = mp.random(prof.bytes, topo, cap, rng)
            self.assertLessEqual(mp.congestion(prof.bytes, mc, R), mp.congestion(prof.bytes, mr, R))


@unittest.skipUnless(HAVE_SIMGRID, "SimGrid or route_matrix not available (make tools)")
class TestSimulation(unittest.TestCase):
    def test_topology_and_replay(self):
        from dtwin.simulate import simulate
        with tempfile.TemporaryDirectory() as d:
            plat = preset("fattree-64").write(Path(d) / "ft.xml")
            topo = load_topology(plat)
            self.assertEqual(topo.num_hosts, 64)
            self.assertEqual(topo.hops[0, 1], 2)        # same leaf
            self.assertEqual(topo.hops[0, 63], 4)       # through the core
            tr = synthetic_trace("stencil2d", 8, Path(d) / "tr", msg_bytes=1 << 20, iters=2, flops=1e6)
            near = simulate(tr, plat, topo.hosts[:8])
            far = simulate(tr, plat, topo.hosts[::8])   # one rank per leaf switch
            self.assertTrue(near.ok and far.ok, near.log + far.log)
            self.assertLess(near.makespan, far.makespan)


@unittest.skipUnless(HAVE_SIMGRID and (config.BUILD_DIR / "subcomm_test_traced").exists(),
                     "SimGrid or the traced apps are not available (make)")
class TestPmpiTracer(unittest.TestCase):
    def test_subcomm_trace_replays_and_keeps_groups(self):
        from dtwin.simulate import simulate
        from dtwin.traces import capture
        with tempfile.TemporaryDirectory() as d:
            plat = preset("fattree-64").write(Path(d) / "ft.xml")
            topo = load_topology(plat)
            tr = capture("subcomm_test", 8, Path(d) / "tr", ["2", "1024", "2"], method="pmpi")
            r = simulate(tr, plat, topo.hosts[:8])
            self.assertTrue(r.ok, r.log)
            B = comm_profile(tr).bytes
            # groups are {0..3} and {4..7}: intra-group traffic dominates,
            # only the global allreduce (a few bytes) crosses between non-leaders
            self.assertGreater(B[1, 2], 100 * B[1, 5])


if __name__ == "__main__":
    unittest.main()
