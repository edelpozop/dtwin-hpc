"""T1.2 – SimGrid platform generation (Fat-Tree, Dragonfly, Torus, Flat).

Uses SimGrid's <cluster topology="..."> element, which implements the static
routing of each topology (D-mod-K on Fat-Tree, minimal on Dragonfly,
dimension-order on Torus). Hosts are always named ``node-0 .. node-(N-1)``
so that the logical order is predictable.

topo_parameters reference:
  FAT_TREE : "levels;down_1,..,down_L;up_1,..,up_L;parallel_1,..,parallel_L"
  DRAGONFLY: "groups,group_links;chassis,chassis_links;routers,router_links;nodes_per_router"
  TORUS    : "d1,d2,...,dk"
  TREE     : "n_1,n_2,...,n_k"  (k leaf switches with n_i nodes each, one top level;
             built from one flat <cluster> per leaf joined by explicit uplinks, so
             that leaves may have different sizes and every link class has its own
             latency/bandwidth; see ClusterSpec.up_bw/up_lat)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ClusterSpec:
    kind: str                     # FAT_TREE | DRAGONFLY | TORUS | FLAT
    topo_parameters: str = ""
    speed: str = "100Gf"          # flops per core
    cores: int = 1                # cores (MPI slots) per node
    bw: str = "12.5GBps"          # 100 Gb/s per link
    lat: str = "1us"
    # FLAT only: shared backbone
    bb_bw: str = "100GBps"
    bb_lat: str = "1us"
    loopback_bw: str = "100GBps"
    loopback_lat: str = "0"
    # TREE only: link from each leaf switch to the top level (one aggregated link per
    # leaf; full duplex). Empty up_bw = non-blocking (n_i x bw); one value for every
    # leaf, or a comma-separated list with one value per leaf ("175GBps,162.5GBps,...").
    up_bw: str = ""
    up_lat: str = "0us"
    sharing: str = "SHARED"       # node links: SHARED (half duplex) or SPLITDUPLEX
    # TREE with explicit routes (used when cables or node_mem_bw is set):
    #   cables: bandwidth in GB/s of every cable from each leaf to the top level,
    #     leaves separated by ";" ("25,25,25;25,12.5,25"). Static destination-based
    #     routing: traffic towards host j always uses the same cable, both going up from
    #     the source leaf and coming down to j's leaf.
    #   route_seed: -1 = D-mod-K (cable = position of j in its leaf mod #cables);
    #     >= 0 = random assignment of destinations to cables (for sensitivity studies,
    #     the real routing tables of a cluster are often not available).
    #   node_mem_bw: shared link of each node for intra-node messages (memory
    #     bandwidth contention), on top of the per-message loopback.
    cables: str = ""
    route_seed: int = -1
    node_mem_bw: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        p = self.topo_parameters
        if self.kind == "FAT_TREE":
            down = [int(x) for x in p.split(";")[1].split(",")]
            return math.prod(down)
        if self.kind == "DRAGONFLY":
            parts = p.split(";")
            g, c, r = (int(parts[i].split(",")[0]) for i in range(3))
            return g * c * r * int(parts[3])
        if self.kind == "TORUS":
            return math.prod(int(x) for x in p.split(","))
        if self.kind == "FLAT":
            return int(p)
        if self.kind == "TREE":
            return sum(self.leaves)
        raise ValueError(f"Unknown topology: {self.kind}")

    @property
    def hosts(self) -> list[str]:
        return [f"node-{i}" for i in range(self.num_nodes)]

    @property
    def leaves(self) -> list[int]:
        """TREE only: number of nodes under each leaf switch."""
        return [int(x) for x in self.topo_parameters.split(",")]

    def _tree_xml(self) -> str:
        bw = float(self.bw.removesuffix("GBps"))
        lines, first = [], 0
        for i, n in enumerate(self.leaves):
            lines.append(
                f'    <cluster id="leaf{i}" prefix="node-" suffix="" radical="{first}-{first + n - 1}" '
                f'speed="{self.speed}" core="{self.cores}" bw="{self.bw}" lat="{self.lat}" '
                f'sharing_policy="{self.sharing}" bb_bw="{self.bb_bw}" bb_lat="{self.bb_lat}" '
                f'bb_sharing_policy="FATPIPE" loopback_bw="{self.loopback_bw}" '
                f'loopback_lat="{self.loopback_lat}" router_id="leaf{i}-sw"/>')
            first += n
        ups = self.up_bw.split(",") if self.up_bw else []
        if len(ups) == 1:
            ups = ups * len(self.leaves)
        if ups and len(ups) != len(self.leaves):
            raise ValueError(f"up_bw has {len(ups)} values for {len(self.leaves)} leaves")
        for i, n in enumerate(self.leaves):
            ub = ups[i] if ups else f"{n * bw:g}GBps"
            lines.append(f'    <link id="up{i}" bandwidth="{ub}" latency="{self.up_lat}" '
                         'sharing_policy="SPLITDUPLEX"/>')
        k = len(self.leaves)
        for i in range(k):
            for j in range(k):
                if i != j:
                    lines.append(
                        f'    <zoneRoute src="leaf{i}" dst="leaf{j}" gw_src="leaf{i}-sw" gw_dst="leaf{j}-sw" '
                        f'symmetrical="NO"><link_ctn id="up{i}" direction="UP"/>'
                        f'<link_ctn id="up{j}" direction="DOWN"/></zoneRoute>')
        return (
            "<?xml version='1.0'?>\n"
            '<!DOCTYPE platform SYSTEM "https://simgrid.org/simgrid.dtd">\n'
            '<platform version="4.1">\n'
            f"  <!-- Generated by dtwin.platforms: TREE {self.topo_parameters} ({self.num_nodes} nodes) -->\n"
            '  <zone id="world" routing="Full">\n' + "\n".join(lines) + "\n  </zone>\n</platform>\n")

    def _tree_routes_xml(self) -> str:
        """TREE with one zone and explicit host-to-host routes (per-cable static routing
        and per-node memory link), which <cluster> elements cannot express."""
        import random
        leaves = self.leaves
        cables = [[float(x) for x in leaf.split(",")] for leaf in self.cables.split(";")] if self.cables else \
            [[float(u.removesuffix("GBps"))] for u in (self.up_bw.split(",") if self.up_bw else
                                                       [f"{n * float(self.bw.removesuffix('GBps')):g}GBps"
                                                        for n in leaves])]
        if len(cables) == 1:
            cables = cables * len(leaves)
        if len(cables) != len(leaves):
            raise ValueError(f"cables describes {len(cables)} leaves but there are {len(leaves)}")
        leaf_of, pos = [], []
        for i, n in enumerate(leaves):
            leaf_of += [i] * n
            pos += list(range(n))
        rng = random.Random(self.route_seed)
        # cable used to reach host j (same index on the way up and on the way down)
        cable_to = []
        for i, n in enumerate(leaves):
            order = list(range(n))
            if self.route_seed >= 0:
                rng.shuffle(order)
            cable_to += [order[p] for p in range(n)]
        L = []
        n = self.num_nodes
        for h in range(n):
            L.append(f'    <host id="node-{h}" speed="{self.speed}" core="{self.cores}"/>')
        # per-node message engines of dtwin_replay (DTWIN_MSG_NIC/SHM): computation-only
        # hosts, never in a hostfile and without routes; unused otherwise
        for h in range(n):
            L.append(f'    <host id="node-{h}-nic" speed="1Gf"/>')
            L.append(f'    <host id="node-{h}-shm" speed="1Gf"/>')
        for h in range(n):
            L.append(f'    <link id="nic-{h}" bandwidth="{self.bw}" latency="{self.lat}" '
                     f'sharing_policy="{self.sharing}"/>')
            L.append(f'    <link id="loop-{h}" bandwidth="{self.loopback_bw}" latency="{self.loopback_lat}" '
                     'sharing_policy="FATPIPE"/>')
            if self.node_mem_bw:
                L.append(f'    <link id="mem-{h}" bandwidth="{self.node_mem_bw}" latency="0us"/>')
        for i in range(len(leaves)):
            L.append(f'    <link id="sw-{i}" bandwidth="{self.bb_bw}" latency="{self.bb_lat}" '
                     'sharing_policy="FATPIPE"/>')
            for c, cb in enumerate(cables[i]):
                L.append(f'    <link id="up-{i}-{c}" bandwidth="{cb:g}GBps" latency="{self.up_lat}" '
                         'sharing_policy="SPLITDUPLEX"/>')

        def ln(i, d=None):
            return f'<link_ctn id="{i}"' + (f' direction="{d}"/>' if d else "/>")
        dirs = self.sharing == "SPLITDUPLEX"
        for a in range(n):
            self_links = ln(f"loop-{a}") + (ln(f"mem-{a}") if self.node_mem_bw else "")
            L.append(f'    <route src="node-{a}" dst="node-{a}">{self_links}</route>')
            for b in range(n):
                if a == b:
                    continue
                la, lb = leaf_of[a], leaf_of[b]
                r = [ln(f"nic-{a}", "UP" if dirs else None), ln(f"sw-{la}")]
                if la != lb:
                    r += [ln(f"up-{la}-{cable_to[b] % len(cables[la])}", "UP"),
                          ln(f"up-{lb}-{cable_to[b] % len(cables[lb])}", "DOWN"), ln(f"sw-{lb}")]
                r.append(ln(f"nic-{b}", "DOWN" if dirs else None))
                L.append(f'    <route src="node-{a}" dst="node-{b}" symmetrical="NO">{"".join(r)}</route>')
        return (
            "<?xml version='1.0'?>\n"
            '<!DOCTYPE platform SYSTEM "https://simgrid.org/simgrid.dtd">\n'
            '<platform version="4.1">\n'
            f"  <!-- Generated by dtwin.platforms: TREE {self.topo_parameters} ({n} nodes), explicit routes, "
            f"cables {self.cables or 'aggregated'}, route_seed {self.route_seed} -->\n"
            '  <zone id="world" routing="Full">\n' + "\n".join(L) + "\n  </zone>\n</platform>\n")

    def to_xml(self, cluster_id: str = "c0") -> str:
        if self.kind == "TREE" and (self.cables or self.node_mem_bw):
            return self._tree_routes_xml()
        if self.kind == "TREE":
            return self._tree_xml()
        n = self.num_nodes
        common = (f'prefix="node-" suffix="" radical="0-{n - 1}" speed="{self.speed}" core="{self.cores}" '
                  f'bw="{self.bw}" lat="{self.lat}" '
                  f'loopback_bw="{self.loopback_bw}" loopback_lat="{self.loopback_lat}"')
        if self.kind == "FLAT":
            topo = f'bb_bw="{self.bb_bw}" bb_lat="{self.bb_lat}"'
        else:
            topo = f'topology="{self.kind}" topo_parameters="{self.topo_parameters}"'
        extra = " ".join(f'{k}="{v}"' for k, v in self.extra.items())
        return (
            "<?xml version='1.0'?>\n"
            '<!DOCTYPE platform SYSTEM "https://simgrid.org/simgrid.dtd">\n'
            '<platform version="4.1">\n'
            f"  <!-- Generated by dtwin.platforms: {self.kind} {self.topo_parameters} ({n} nodes) -->\n"
            '  <zone id="world" routing="Full">\n'
            f'    <cluster id="{cluster_id}" {common} {topo} {extra}/>\n'
            "  </zone>\n"
            "</platform>\n"
        )

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_xml())
        return path


def fat_tree(params: str, **kw) -> ClusterSpec:
    return ClusterSpec("FAT_TREE", params, **kw)


def dragonfly(params: str, **kw) -> ClusterSpec:
    return ClusterSpec("DRAGONFLY", params, **kw)


def torus(dims: str, **kw) -> ClusterSpec:
    return ClusterSpec("TORUS", dims, **kw)


def flat(n: int, **kw) -> ClusterSpec:
    return ClusterSpec("FLAT", str(n), **kw)


def tree(leaves: list[int], **kw) -> ClusterSpec:
    return ClusterSpec("TREE", ",".join(map(str, leaves)), **kw)


# Starting presets. The Fat-Trees are deliberately oversubscribed (more down
# links than up links) so that mapping has a measurable impact.
PRESETS: dict[str, ClusterSpec] = {
    # 64 nodes, 8 leaf switches with 8 nodes each, 4 core switches -> 2:1 oversubscription
    "fattree-64": fat_tree("2;8,8;1,4;1,1"),
    # 128 nodes, 3 levels
    "fattree-128": fat_tree("3;4,4,8;1,2,2;1,1,1"),
    # 72 nodes: 3 groups x 4 chassis x 3 routers x 2 nodes
    "dragonfly-72": dragonfly("3,4;4,3;3,1;2"),
    # 256 nodes: 4 groups x 4 chassis x 4 routers x 4 nodes
    "dragonfly-256": dragonfly("4,2;4,2;4,1;4"),
    "torus-64": torus("4,4,4"),
    "flat-64": flat(64),
}

# ---------------------------------------------------------------------------
# C3 supercomputer (UC3M) – https://www.c3.uc3m.es/resources/system/
# ---------------------------------------------------------------------------
# v0 (2026-11-05): model built from public information only, before having
# access. Kept so that the results of Sections 6-7 of the report are reproducible.
#   2-level fat-tree, 6 leaves x 15 nodes, 2 spines, 0.5 us per link,
#   5 Gf per core (guess), intra-node 0.4 us / 15 GB/s.
_C3_V0 = dict(speed="5Gf", cores=128, bw="12.5GBps", lat="0.5us",
              loopback_bw="15GBps", loopback_lat="0.4us")
PRESETS["c3-uc3m-v0"] = fat_tree("2;15,6;1,2;1,8", **_C3_V0)
PRESETS["c3-uc3m-v0-2to1"] = fat_tree("2;15,6;1,2;1,4", **_C3_V0)

# v1 (2026-11-30): calibrated with measurements on C3 (phases 0 and 2a;
# fitting in experiments/c3_calibration.py).
#   - Slurm topology: 4 CPU leaf switches (s0: srv01-22, s1: srv23-40,
#     s3: srv101-122, s4: srv123-145) under one top level -> 85 nodes.
#     node-0..21 = srv01-22, node-22..39 = srv23-40, node-40..61 = srv101-122,
#     node-62..84 = srv123-145.
#   - HDR100 node links (12.5 GB/s nominal), full duplex (osu_bibw = 2 x osu_bw).
#   - Latency split from osu_latency (8 B): same leaf 1.59 us, other leaf 1.88-1.94 us
#     -> node link 0.73 us, leaf switch 0.13 us, leaf->top uplink 0.045 us
#     (same leaf: 2x0.73 + 0.13 = 1.59 us; other leaf: 2x0.73 + 2x0.13 + 2x0.045 =
#     1.81 us). The size dependence goes into C3_FACTORS below.
#   - Uplinks, from ibnetdiscover (2026-07-08; the raw output is not published): one root switch
#     (MQM8700, ibswitchges03) and 4 leaf switches (MQM8700). Each leaf goes up with
#     7 x 4xHDR (200 Gb/s) cables = 175 GB/s, except ibswitchges02 (s4), where one
#     of the 7 runs at 2xHDR -> 162.5 GB/s. Each leaf also hosts storage, login and
#     GPU nodes, so its down side is 2500-2900 Gb/s: oversubscription ~1.9:1.
#     Modelled as one aggregated SPLITDUPLEX link per leaf (perfect balance over the
#     7 cables: optimistic with respect to OpenSM's static routing). 8 pairs
#     leaf->leaf measured 89 GB/s, below the 175 GB/s limit (no congestion yet).
#     Not modelled: Lustre traffic (OSS/MDS on the same leaves) and the nodes outside
#     the cpu partition (srv41-45 on s1, GPU, login).
#   - Intra-node: 0.10 us (same socket) / 0.73 us (other socket), ~32 GB/s per
#     pair. Nominal loopback 0.1 us / 32 GB/s; C3_FACTORS fits the mean of both
#     socket curves (sockets are not modelled). Loopback is a FATPIPE:
#     memory-bandwidth contention inside a node is not modelled.
#   - Core speed: SMPI benchmark on a C3 node = 12.909 Gf (the laptop gives 7.5 Gf).
C3_LEAVES = [22, 18, 22, 23]
_C3 = dict(speed="12.9Gf", cores=128, bw="12.5GBps", lat="0.73us", sharing="SPLITDUPLEX",
           bb_bw="12.5GBps", bb_lat="0.13us", up_lat="0.045us",
           loopback_bw="32GBps", loopback_lat="0.1us",
           up_bw="175GBps,175GBps,175GBps,162.5GBps")   # s0, s1, s3, s4 (ibnetdiscover)
# Per-cable description of the uplinks (ibnetdiscover): 7 x 200 Gb/s per leaf, one of
# them at 100 Gb/s in s4 (ibswitchges02, its lowest port).
C3_CABLES = ";".join([",".join(["25"] * 7)] * 3 + ["12.5," + ",".join(["25"] * 6)])
# Shared memory bandwidth of a node for intra-node messages: 64 pairs measured 807 GB/s
# in total with 1 MB messages (net-node-64099), divided by the intra-node bandwidth
# factor (0.912) so that the simulated aggregate matches (experiments/c3_uplinks_node.py).
C3_NODE_MEM_BW = "885GBps"
# SMPI collective algorithms for the C3, chosen against osu_* measured with HPC-X's
# default collectives (UCC) at 256 and 1024 ranks and 8-128 ranks per node
# (experiments/c3_collectives.py; median |error| over sizes and placements):
#   allreduce mvapich2_rs 63 % (2.5-4x too fast from 16 kB without C3_REDUCE_FACTOR),
#   alltoall ring 32 %, bcast binomial_tree 41 %, allgather rdb 97 % (UCC uses shared-
#   memory segments inside the node that point-to-point simulation cannot represent).
# smpi/coll-selector:ompi is NOT used: in SMPI 4.1 replay some of the algorithms it picks
# (bcast ompi_split_bintree) abort with "free(): invalid pointer", as do SMP_*,
# mvapich2 and arrival_pattern_aware. SMPI's default allreduce (reduce + bcast) was
# 2.7-12x slower than the real runs of phase 4.
C3_SMPI_CFG = ("--cfg=smpi/allreduce:mvapich2_rs", "--cfg=smpi/alltoall:ring",
               "--cfg=smpi/bcast:binomial_tree", "--cfg=smpi/allgather:rdb")
# Multiplier of the computation of reductions (dtwin.traces.scale_reductions): with
# 32-64 the allreduce of 256 kB - 4 MB is within about +-25 % of UCC (45 = middle).
C3_REDUCE_FACTOR = 45
# Default model: explicit routes, one aggregated uplink per leaf (perfect balance over
# its 7 cables) and shared memory bandwidth per node. Phase 2b (s0 -> s4, 4 MB, pairs in
# lockstep) showed that the aggregated uplink is 15-40 % optimistic from 8 pairs on:
# InfiniBand routing is static and some cables carry more pairs than others.
PRESETS["c3-uc3m"] = tree(C3_LEAVES, **_C3, node_mem_bw=C3_NODE_MEM_BW)
# Pessimistic bound: separate cables with destination-based D-mod-K routing (the real
# routing tables are not available; with D-mod-K the cable at 100 Gb/s is shared by
# several destinations and the model is 24-37 % pessimistic in phase 2b).
PRESETS["c3-uc3m-cables"] = tree(C3_LEAVES, **_C3, node_mem_bw=C3_NODE_MEM_BW, cables=C3_CABLES)
# Fitted to osu_latency + osu_bw (experiments/c3_calibration.py, values in
# data/c3_factors.txt), different between hosts and inside a host:
#   lat/lat_local  piecewise latency factor (one segment per measured size)
#   bw/bw_local    bandwidth factor of the wire (streaming), same for every size
#   ois/ois_local  CPU cost of MPI_Isend in the sender, a + b*size seconds
# Use with dtwin.simulate(..., factors=C3_FACTORS) (needs build-tools/dtwin_replay).
#   a2a_bruck      compact alltoalls with blocks <= this size use Bruck's algorithm:
#                  closer to the production alltoall for small blocks (64 B: 44 % vs
#                  158 % mean error; 1 KB: 19 % vs 34 %, 256 processes, c3_collectives.csv)
#                  and far fewer simulated messages (added 2 Dec 2026)
C3_FACTORS: dict[str, str] = {
    "lat": "0:1.01;24:1.031;32:1.116;48:1.2;80:1.235;144:1.646;272:1.666;528:1.963;1040:2.512;2064:3.562;4112:5.217;8208:7.125;16400:12.35;32784:19.21;65552:30.58;131088:24.95;262160:7.59;524304:8.26;1048592:3.423;2097168:0",
    "bw": "0:0.882",
    "lat_local": "0:4.143;24:4.139;32:5.934;48:6.123;80:6.901;144:7.007;272:8.619;528:11.44;1040:17.24;2064:25.19;4112:45.99;8208:76.33;16400:74.21;32784:84.53;65552:163;131088:81.43;262160:91.67;524304:26.05;1048592:0;2097168:0",
    "bw_local": "0:0.9116",
    "ois": "0:3.832e-07:0;8:3.837e-07:0;16:3.821e-07:0;32:4.169e-07:0;64:4.396e-07:0;128:4.401e-07:0;256:4.687e-07:0;512:5.116e-07:0;1024:8.705e-07:0;2048:5.267e-07:0;4096:8.652e-07:0;8192:0:0;16384:0:0;32768:0:0;65536:0:0;131072:0:0;262144:0:0;524288:0:0;1048576:0:0;2097152:0:0",
    "ois_local": "0:1.202e-07:2.535e-11;8:1.167e-07:0;16:1.276e-07:0;32:1.27e-07:0;64:2.605e-07:0;128:3.246e-07:0;256:3.848e-07:0;512:5.403e-07:0;1024:9.802e-07:0;2048:5.202e-07:0;4096:5.215e-07:0;8192:1.769e-06:0;16384:2.416e-06:0;32768:6.233e-06:0;65536:5.321e-06:0;131072:9.099e-06:0;262144:1.744e-05:0;524288:3.375e-05:0;1048576:7.002e-05:0;2097152:0.000128:0",
    "a2a_bruck": "1024",
}
# Hypothetical non-blocking version of the same network (n_leaf x 12.5 GB/s uplinks)
PRESETS["c3-uc3m-nb"] = tree(C3_LEAVES, **{**_C3, "up_bw": ""}, node_mem_bw=C3_NODE_MEM_BW)

# Platform of Vardas et al. (SBAC-PAD 2020 / arXiv 2012.14757): 8x8x8 3D torus,
# 6 Gflop/s nodes, 10 Gb/s and 1 us links (bandwidth deliberately moderate).
PRESETS["vardas-torus-512"] = torus("8,8,8", speed="6Gf", bw="1.25GBps", lat="1us")


def preset(name: str, **overrides) -> ClusterSpec:
    if name not in PRESETS:
        raise KeyError(f"Preset desconocido '{name}'. Disponibles: {', '.join(PRESETS)}")
    base = PRESETS[name]
    d = {**base.__dict__, **overrides}
    return ClusterSpec(**d)


def write_hostfile(hosts: list[str], path: str | Path) -> Path:
    """smpirun hostfile: line i hosts rank i."""
    path = Path(path)
    path.write_text("\n".join(hosts) + "\n")
    return path
