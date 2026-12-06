"""Calibration of the C3 model with the OSU measurements of phase 2a.

  1. Reads the osu_latency (one message at a time) and osu_bw (window of 64 messages in
     flight) curves measured on the C3 (measurements/net-pairs-*).
  2. Fits, separately for the network (between nodes) and for shared memory (inside the
     node), with P = S + 16 (SMPI adds a 16-byte envelope to every message, and that size
     selects the segment of the network factors):
       a. bw_factor: bandwidth of the cable with streaming messages, the same for all
          sizes (network: osu_bw >= 1 MB; node: osu_latency >= 1 MB).
       b. lat_factor per segment: osu_latency minus the transfer,
          t_1 = lat_factor * L + P / (bw_factor * B).
       c. ois = a + b*S per segment: CPU cost of each MPI_Isend in the sender (like
          smpi/ois), what is missing to explain osu_bw (64 messages in flight):
          t_64 = lat_factor * L + max(64 ois + P g, ois + 64 P g), g = 1/(bw_factor B).
     The per-message cost is not put into the bandwidth factor because SimGrid applies it
     to the capacity of the shared link: patterns with many simultaneous messages
     (alltoall) would come out several times too slow. Inside the node, SimGrid's loopback
     is a FATPIPE (every message gets its full bandwidth); the real limit of one pair (the
     copy of one core, ~32 GB/s) is reproduced by the b*S term of ois.
     Network: placements "same switch" and "other leaf s0-s3". Inside the node: mean of
     "same socket" and "other socket" (the model does not distinguish sockets).
     The factors are applied by tools/dtwin_replay (SimGrid and SMPI callbacks that
     distinguish inside and outside the node).
  3. Validates by simulating osu_latency and osu_bw in every placement, including "other
     leaf s0-s1", which is not used in the fit, with three variants: SMPI default factors,
     no factors and fitted factors.
  4. Repeats in simulation the congestion test (k pairs crossing leaves at once) with the
     real network (uplinks from ibnetdiscover) and with the non-blocking variant.

Outputs: data/c3_calibracion_*.csv, data/c3_factores.txt,
results/tables/c3_calibracion.tex, results/tables/c3_factores.tex,
results/figures/c3_calibracion.pdf. The fitted factors must match
dtwin.platforms.C3_FACTORS (the script warns otherwise).

Usage (from the repository root, with build-tools/dtwin_replay built):
  .venv/bin/python experiments/c3_calibracion.py
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dtwin.platforms import C3_FACTORS, preset  # noqa: E402
from dtwin.simulate import simulate  # noqa: E402
from dtwin.traces import Trace  # noqa: E402
from dtwin.workloads import BYTE  # noqa: E402

DATOS, TABLAS, FIGS = ROOT / "data", ROOT / "results" / "tables", ROOT / "results" / "figures"
for _d in (TABLAS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
MED = sorted((ROOT / "measurements").glob("net-pairs-*"))[-1]
CONG = sorted((ROOT / "measurements").glob("net-congestion-*"))[-1]
TR = (ROOT / "traces" / "c3cal").resolve()
WORKERS = 16
ITERS = 10       # ping-pong round trips per simulation
WINDOW = 64      # messages in flight in osu_bw
BW_ITERS = 4     # windows per osu_bw simulation

# No correction factors: the model uses the latencies and bandwidths of the platform as they are
NO_FACTORS = ("--cfg=smpi/lat-factor:0:1", "--cfg=smpi/bw-factor:0:1")


def pingpong_trace(size: int, iters: int, out: Path) -> Trace:
    """TI trace of a ping-pong between ranks 0 and 1 (iters round trips of size bytes)."""
    out.mkdir(parents=True, exist_ok=True)
    r0 = ["0 init"] + [l for _ in range(iters) for l in (f"0 send 1 0 {size} {BYTE}", f"0 recv 1 0 {size} {BYTE}")]
    r1 = ["1 init"] + [l for _ in range(iters) for l in (f"1 recv 0 0 {size} {BYTE}", f"1 send 0 0 {size} {BYTE}")]
    for r, lines in ((0, r0), (1, r1)):
        (out / f"rank-{r}.txt").write_text("\n".join(lines + [f"{r} finalize"]) + "\n")
    idx = out / "trace.idx"
    idx.write_text(f"{out / 'rank-0.txt'}\n{out / 'rank-1.txt'}\n")
    return Trace(idx, 2)

# Measured placements -> (label, pair of hosts in the model, role in the calibration)
# node-0..21 = s0 (srv01-22), 22..39 = s1 (srv23-40), 40..61 = s3 (srv101-122)
PLACES = {
    "samesw": ("same switch", ("node-0", "node-1"), "fit"),
    "crossgrp": ("other leaf (s0-s3)", ("node-0", "node-40"), "fit"),
    "group": ("other leaf (s0-s1)", ("node-0", "node-22"), "validation"),
    "intra_media": ("same node, mean", ("node-0", "node-0"), "fit"),
    "intra_samesocket": ("same node, same socket", ("node-0", "node-0"), "reference"),
    "intra_crosssocket": ("same node, other socket", ("node-0", "node-0"), "reference"),
}
ENVELOPE = 16    # bytes SMPI adds to every message (tag + source + communicator)
# Size groups of the OSU curves; each group gets its own factors. The SMPI threshold
# of a group is the network size (S + 16) of the last message of the previous group,
# because "T:v" applies to sizes > T.
# One group per measured size (powers of two from 8 B to 4 MB; 1-8 B share the first),
# like SMPI's default factors but with the resolution of the OSU curves.
GROUPS = [(1, 8)] + [(1 << k, 1 << k) for k in range(4, 22)] + [(1 << 22, 1 << 30)]
SEGMENTS = [0] + [hi + ENVELOPE for _, hi in GROUPS[:-1]]
KINDS = {"lat": "osu_latency", "bw": "osu_bw"}


def platform(name: str) -> Path:
    p = ROOT / "platforms" / f"{name}.xml"
    preset(name).write(p)
    return p


def osu(name: str, kind: str) -> dict[int, float]:
    """One OSU curve as time in microseconds: one-way latency (osu_latency) or time
    of a window of WINDOW messages (osu_bw, reported in MB/s)."""
    out = {}
    for ln in (MED / f"{name}_{KINDS[kind]}.txt").read_text().splitlines():
        f = ln.split()
        if len(f) == 2 and f[0].isdigit():
            s, v = int(f[0]), float(f[1])
            out[s] = v if kind == "lat" else WINDOW * s / (v * 1e6) * 1e6
    return out


def measurements() -> dict[tuple[str, str], dict[int, float]]:
    meas = {}
    for k in PLACES:
        if k == "intra_media":
            continue
        for kind in KINDS:
            meas[(k, kind)] = osu(k, kind)
    for kind in KINDS:
        a, b = meas[("intra_samesocket", kind)], meas[("intra_crosssocket", kind)]
        meas[("intra_media", kind)] = {s: (a[s] + b[s]) / 2 for s in a}
    return meas


def route_lb(spec, pair) -> tuple[float, float]:
    """Total latency (s) and minimum bandwidth (B/s) of the model route between two hosts."""
    def val(x, unit):
        return float(x.removesuffix(unit))
    lat, bb, up = (val(x, "us") * 1e-6 for x in (spec.lat, spec.bb_lat, spec.up_lat))
    a, b = (int(h.split("-")[1]) for h in pair)
    if a == b:
        return val(spec.loopback_lat, "us") * 1e-6, val(spec.loopback_bw, "GBps") * 1e9
    bw = val(spec.bw, "GBps") * 1e9
    leaf = np.searchsorted(np.cumsum(spec.leaves), [a, b], side="right")
    if leaf[0] == leaf[1]:
        return 2 * lat + bb, bw
    return 2 * lat + 2 * bb + 2 * up, bw


OIS_SEGMENTS = [0] + [hi for _, hi in GROUPS[:-1]]   # Isend cost: thresholds on S (no envelope)


def fit_location(pos: list[tuple[dict, dict, float, float]], bw_from_window: bool):
    """Fit the three pieces for one location; pos = [(t_1 us, t_64 us, L, B), ...]."""
    big = [(s, t1, t64, L, B) for t1d, t64d, L, B in pos for s in t1d if s >= 1 << 20
           for t1, t64 in [(t1d[s] * 1e-6, t64d[s] * 1e-6)]]
    if bw_from_window:
        bf = float(np.mean([WINDOW * (s + ENVELOPE) / t64 / B for s, _, t64, _, B in big]))
    else:
        bf = float(np.mean([(s + ENVELOPE) / t1 / B for s, t1, _, _, B in big]))
    lat_f, ois_f = [], []
    for lo, olo, (g_lo, g_hi) in zip(SEGMENTS, OIS_SEGMENTS, GROUPS):
        lf_v, o_s, o_v = [], [], []
        for t1d, t64d, L, B in pos:
            g = 1 / (bf * B)
            for s in t1d:
                if not g_lo <= s <= g_hi:
                    continue
                P = s + ENVELOPE
                lf_v.append(max(0.0, (t1d[s] * 1e-6 - P * g) / L))
        lf = float(np.mean(lf_v))
        for t1d, t64d, L, B in pos:
            g = 1 / (bf * B)
            for s in t64d:
                if not g_lo <= s <= g_hi:
                    continue
                P = s + ENVELOPE
                o = (t64d[s] * 1e-6 - lf * L - P * g) / WINDOW
                # bandwidth-bound regime: the shared link already explains t_64
                o_s.append(s)
                o_v.append(o if o > P * g or not bw_from_window else 0.0)
        S, O = np.array(o_s, float), np.clip(np.array(o_v), 0, None)
        if len(set(S)) > 1:
            (a, b), *_ = np.linalg.lstsq(np.column_stack([np.ones_like(S), S]), O, rcond=None)
        else:
            a, b = float(O.mean()), 0.0
        if b < 0:
            a, b = float(O.mean()), 0.0
        if a < 0:
            a, b = 0.0, float(np.sum(O * S) / np.sum(S * S))
        lat_f.append((lo, lf))
        ois_f.append((olo, float(a), float(b)))
    return lat_f, bf, ois_f


def cfg_string(f) -> str:
    return ";".join(f"{lo}:{v:.4g}" for lo, v in f)


def ois_string(f) -> str:
    return ";".join(f"{lo}:{a:.4g}:{b:.4g}" for lo, a, b in f)


def write_trace(out: Path, ranks: list[list[str]]) -> Trace:
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for r, lines in enumerate(ranks):
        p = out / f"rank-{r}.txt"
        p.write_text("\n".join([f"{r} init", *lines, f"{r} finalize"]) + "\n")
        files.append(str(p))
    idx = out / "trace.idx"
    idx.write_text("\n".join(files) + "\n")
    return Trace(idx, len(ranks))


def bw_trace(size: int, out: Path) -> Trace:
    """osu_bw: rank 0 posts WINDOW isends, rank 1 WINDOW irecvs, then a 4-byte ack."""
    r0, r1 = [], []
    for _ in range(BW_ITERS):
        r0 += [f"0 isend 1 0 {size} {BYTE}"] * WINDOW + [f"0 waitall {WINDOW}", f"0 recv 1 1 4 {BYTE}"]
        r1 += [f"1 irecv 0 0 {size} {BYTE}"] * WINDOW + [f"1 waitall {WINDOW}", f"1 send 0 1 4 {BYTE}"]
    return write_trace(out, [r0, r1])


def stream_trace(k: int, size: int, reps: int, out: Path) -> Trace:
    """k pairs (i -> i+k) streaming `reps` messages of `size` bytes at the same time."""
    ranks = []
    for r in range(2 * k):
        op, peer = ("send", r + k) if r < k else ("recv", r - k)
        ranks.append([f"{r} {op} {peer} 0 {size} {BYTE}"] * reps)
    return write_trace(out, ranks)


def run(jobs):
    """jobs: (trace, platform, hosts, extra_cfg, factors)."""
    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(lambda j: simulate(j[0], j[1], j[2], extra_cfg=j[3], factors=j[4]), jobs))
    bad = [r.log for r in res if not r.ok]
    if bad:
        raise RuntimeError(f"{len(bad)} simulaciones fallaron:\n{bad[0]}")
    return res


def main():
    for d in (DATOS, TABLAS, FIGS):
        d.mkdir(parents=True, exist_ok=True)
    spec = preset("c3-uc3m")
    plat = platform("c3-uc3m")
    meas = measurements()

    # --- 2. fit -------------------------------------------------------------------------
    def positions(keys):
        out = []
        for k in keys:
            L, B = route_lb(spec, PLACES[k][1])
            out.append((meas[(k, "lat")], meas[(k, "bw")], L, B))
        return out
    nl, nbf, no = fit_location(positions(("samesw", "crossgrp")), bw_from_window=True)
    ll, lbf, lo = fit_location(positions(("intra_media",)), bw_from_window=False)
    factors = {"lat": cfg_string(nl), "bw": f"0:{nbf:.4g}", "lat_local": cfg_string(ll),
               "bw_local": f"0:{lbf:.4g}", "ois": ois_string(no), "ois_local": ois_string(lo)}
    for k, v in factors.items():
        print(f"{k:>9}: {v}")
    (DATOS / "c3_factores.txt").write_text("".join(f"{k}: {v}\n" for k, v in factors.items()))
    if factors != C3_FACTORS:
        print("WARNING: dtwin.platforms.C3_FACTORS does not match this fit; copy it from "
              "data/c3_factores.txt")
    models = {"SMPI default": ((), None), "no factors": (NO_FACTORS, None), "fitted": ((), factors)}

    # --- 3. validation: osu_latency and osu_bw -----------------------------------------------
    sizes = sorted(meas[("samesw", "lat")])
    traces = {("lat", s): pingpong_trace(s, ITERS, TR / f"pp-{s}") for s in sizes}
    traces.update({("bw", s): bw_trace(s, TR / f"bw-{s}") for s in sizes})
    per_unit = {"lat": 2 * ITERS, "bw": BW_ITERS}     # simulated time -> one OSU unit
    jobs, keys = [], []
    for pk, (_, hosts, _) in PLACES.items():
        for mn, (cfg, fac) in models.items():
            for kind in KINDS:
                for s in sizes:
                    jobs.append((traces[(kind, s)], plat, list(hosts), cfg, fac))
                    keys.append((pk, mn, kind, s))
    res = run(jobs)
    rows = [[pk, mn, kind, s, meas[(pk, kind)][s], r.makespan / per_unit[kind] * 1e6]
            for (pk, mn, kind, s), r in zip(keys, res)]
    with open(DATOS / "c3_calibracion_pingpong.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["posicion", "modelo", "prueba", "bytes", "medido_us", "simulado_us"])
        w.writerows(rows)
    err = {}
    for pk in PLACES:
        for mn in models:
            for kind in KINDS:
                e = [abs(sim - m) / m for p, n, k, s, m, sim in rows if (p, n, k) == (pk, mn, kind)]
                err[(pk, mn, kind)] = (100 * float(np.mean(e)), 100 * float(np.max(e)))
            print(f"{pk:>18} {mn:>17}: latency {err[(pk, mn, 'lat')][0]:6.1f} % (max "
                  f"{err[(pk, mn, 'lat')][1]:6.1f})   window 64 {err[(pk, mn, 'bw')][0]:6.1f} % "
                  f"(max {err[(pk, mn, 'bw')][1]:6.1f})")

    # --- 4. congestion ------------------------------------------------------------------
    size, reps = 4 << 20, 16
    cong_meas = {}
    for k in (1, 2, 4, 8):
        for ln in (CONG / f"cross_{k}.txt").read_text().splitlines():
            if ln.startswith("4194304"):
                cong_meas[k] = float(ln.split()[1]) / 1e3      # MB/s -> GB/s
    cjobs, ckeys = [], []
    for pname in ("c3-uc3m", "c3-uc3m-nb"):
        pp = platform(pname)
        for k in (1, 2, 4, 8, 12, 16, 20, 22):
            hosts = [f"node-{i}" for i in range(k)] + [f"node-{40 + i}" for i in range(k)]
            cjobs.append((stream_trace(k, size, reps, TR / f"stream-{k}"), pp, hosts, (), factors))
            ckeys.append((pname, k))
    crow = []
    for (pname, k), r in zip(ckeys, run(cjobs)):
        agg = k * size * reps / r.makespan / 1e9
        crow.append([pname, k, cong_meas.get(k, np.nan), agg])
        print(f"congestion {pname:>13} k={k:2d}: simulated {agg:6.1f} GB/s  "
              f"measured {cong_meas.get(k, float('nan')):6.1f}")
    with open(DATOS / "c3_calibracion_congestion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plataforma", "pares", "medido_GBps", "simulado_GBps"])
        w.writerows(crow)

    tables(err, models, nl, nbf, no, ll, lbf, lo)
    figure(rows, crow)


def tables(err, models, nl, nbf, no, ll, lbf, lo):
    t = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Latency (1 message)} & \multicolumn{3}{c}{Window of 64 messages} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Placement & Use & " + " & ".join(["default", "no fact.", "fitted"] * 2) + r" \\", r"\midrule"]
    for pk, (label, _, role) in PLACES.items():
        t.append(f"{label} & {role} & " + " & ".join(
            f"{err[(pk, m, kind)][0]:.0f} \\%" for kind in KINDS for m in models) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}"]
    (TABLAS / "c3_calibracion.tex").write_text("\n".join(t) + "\n")
    f = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Between nodes} & \multicolumn{2}{c}{Inside the node} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Size (bytes) & latency factor & Isend cost & latency factor & Isend cost \\",
         r"\midrule"]

    def ois_txt(a, b):
        return f"{a * 1e6:.2f} µs" + (f" + S/{1 / b / 1e9:.0f} GB/s" if b > 0 else "")
    for (g_lo, g_hi), a, c, e, d in zip(GROUPS, nl, no, ll, lo):
        rng = f"{g_lo}--{g_hi}" if g_hi < 1 << 30 else f"$\\geq$ {g_lo}"
        f.append(f"{rng} & {a[1]:.2f} & {ois_txt(*c[1:])} & {e[1]:.2f} & {ois_txt(*d[1:])} \\\\")
    f += [r"\midrule", f"Bandwidth factor & \\multicolumn{{2}}{{c}}{{{nbf:.3f}}} & "
          f"\\multicolumn{{2}}{{c}}{{{lbf:.3f}}} \\\\"]
    f += [r"\bottomrule", r"\end{tabular}"]
    (TABLAS / "c3_factores.tex").write_text("\n".join(f) + "\n")


def figure(rows, crow):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    axes = axes.ravel()
    styles = {"SMPI default": ":", "no factors": "--", "fitted": "-"}

    def curve(pk, mn, kind, col):
        sel = sorted((r[3], r[col]) for r in rows if r[0] == pk and r[2] == kind and (mn is None or r[1] == mn))
        s = sorted({x for x, _ in sel})
        v = [dict(sel)[x] for x in s]
        if kind == "bw":                      # window time -> bandwidth (GB/s)
            v = [WINDOW * x / (t * 1e-6) / 1e9 for x, t in zip(s, v)]
        return s, v

    panels = ((axes[0], "group", "lat", "other leaf s0-s1 (validation): latency", "one-way latency (µs)"),
              (axes[1], "group", "bw", "other leaf s0-s1 (validation): window of 64", "bandwidth (GB/s)"),
              (axes[2], "intra_media", "bw", "same node (mean): window of 64", "bandwidth (GB/s)"))
    for ax, pk, kind, title, ylab in panels:
        s, v = curve(pk, None, kind, 4)
        ax.plot(s, v, "ko", ms=4, label="medido (OSU)")
        for j, (mn, ls) in enumerate(styles.items()):
            s, v = curve(pk, mn, kind, 5)
            ax.plot(s, v, ls, color=f"C{j}", label=mn)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("message size (bytes)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    ax = axes[3]
    for pname, ls in (("c3-uc3m", "-"), ("c3-uc3m-nb", "--")):
        sel = [r for r in crow if r[0] == pname]
        ax.plot([r[1] for r in sel], [r[3] for r in sel], ls + "s", ms=4, label=f"simulado {pname}")
    m = [r for r in crow if r[0] == "c3-uc3m" and not np.isnan(r[2])]
    ax.plot([r[1] for r in m], [r[2] for r in m], "ko", ms=5, label="medido")
    ax.set_xlabel("pairs crossing leaves at once")
    ax.set_ylabel("aggregate bandwidth (GB/s)")
    ax.set_title("congestion between leaves", fontsize=9)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "c3_calibracion.pdf")


if __name__ == "__main__":
    main()
