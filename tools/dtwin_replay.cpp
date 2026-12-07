/* =============================================================================
 * dtwin_replay – SMPI trace replayer with location-dependent network factors
 * =============================================================================
 * Same as SimGrid's smpireplaymain (src/smpi/smpi_replay_main.cpp), plus: if the
 * environment defines any of
 *   DTWIN_LAT_FACTOR        latency factor between different hosts   "T:v;T:v;..."
 *   DTWIN_BW_FACTOR         bandwidth factor between different hosts
 *   DTWIN_LAT_FACTOR_LOCAL  latency factor inside a host (shared memory)
 *   DTWIN_BW_FACTOR_LOCAL   bandwidth factor inside a host
 *   DTWIN_OIS               CPU time of MPI_Isend towards another host  "T:a:b;..."
 *   DTWIN_OIS_LOCAL         CPU time of MPI_Isend inside a host
 *   DTWIN_CPU_OCC           compute slowdown by node occupancy "n:f;n:f;..." (see below)
 * it installs network factor callbacks so that intra-node and inter-node messages
 * get different piecewise factors, and an SMPI cost callback for MPI_Isend (like
 * smpi/ois: the sender sleeps a + b*size seconds before posting the message; it is
 * per-process CPU time, not a shared network resource). SMPI's smpi/lat-factor and smpi/bw-factor apply
 * the same factors to every message, which cannot fit at the same time the NIC
 * (eager copies, rendezvous) and shared memory. Missing variables mean factor 1.
 * Piecewise semantics are those of SimGrid's FactorSet: "T:v" applies to sizes
 * greater than T; sizes below the first threshold use the first value. The size
 * seen by the network factors includes SMPI's 16-byte envelope; the size seen by the
 * Isend cost does not.
 * DTWIN_CPU_OCC: the time of a computation depends on how many processes share the
 * node (memory bandwidth, shared caches, turbo frequency). The trace records the
 * flops measured at the occupancy of the capture; with this variable every "compute"
 * action is multiplied by f(n), n = number of ranks on the host of the rank, with f
 * interpolated linearly in log2(n) between the given points (constant outside).
 * f must be relative to the capture, i.e. f(n_capture) = 1.
 * Compact collectives (traces captured with DTWIN_COMPACT=1, see dtwin_trace.c): the
 * actions "x_comm <id> <n> <world ranks>" and "x_<op> <comm> <tag> <args>" are
 * expanded here into point-to-point messages on MPI_COMM_WORLD with exactly the
 * algorithms the tracer uses when it expands them itself (binomial trees, rings,
 * pairwise exchange, dissemination barrier), so a compact trace replays like the
 * plain one while being orders of magnitude smaller.
 * DTWIN_A2A_BRUCK=<bytes>: x_alltoall with blocks of at most that size uses Bruck's
 * algorithm (log2(n) rounds) instead of the pairwise exchange (n-1 rounds). On the C3
 * it matches the production alltoall better for small blocks (data/
 * c3_collectives.csv) and it needs far fewer messages (QE: 115-byte blocks among 256
 * ranks, 8 instead of 255 messages per rank and call). 0 or unset: always pairwise.
 * DTWIN_PROGRESS=<seconds>: rank 0 prints the simulated and the wall-clock time every
 * that many simulated seconds (to see how fast a long replay advances).
 * DTWIN_MSG_NIC, DTWIN_MSG_SHM  per-node message engines "T:a:b;..." (seconds per message
 * of a + b*size): every node gets two shared resources, one for the messages it sends
 * to other nodes (network adapter) and one for the messages inside it (shared memory).
 * Each MPI_Isend/MPI_Send (eager or detached) occupies the engine of the sender's node
 * for that time before the message is posted, after the per-process cost of
 * DTWIN_OIS(_LOCAL). Concurrent senders share an engine fairly, so with k ranks sending
 * at once each one waits k times longer: this models the message-rate limit of the
 * adapter and the contention of small intra-node messages, which bandwidth sharing
 * alone does not capture (a full node sends far fewer messages per process).
 * DTWIN_ALLREDUCE_RS=1: compact allreduces below the ring threshold (sub-communicators)
 * use the algorithm of SMPI's mvapich2_rs, the one of the MPI_COMM_WORLD allreduces of
 * the twin (recursive doubling for tiny buffers, else reduce-scatter + allgather),
 * instead of binomial reduce + bcast (2*log2(n) rounds of the whole buffer, the default).
 * On the C3 it matches the measured 8 B and 1 KB allreduce of 64 ranks (c3/bench/progress.c).
 * DTWIN_ALLREDUCE_RS=2: the same algorithm at every size, also instead of the ring above
 * 64 KB, as SMPI's mvapich2_rs does. With QE's groups (64 ranks, every 4th rank) the ring
 * takes 443/911 us for 64/256 KB against 147/401 us measured (tools/subcomm_bench.c).
 * DTWIN_SIMSTATS=<dir>: every rank writes <dir>/rank-N.txt with the simulated time spent
 * in each compact collective and in compute, one line "<op> <comm id> <calls> <seconds>"
 * (comm id 0 = MPI_COMM_WORLD, - for compute), to compare with the real time per MPI
 * function of the tracer (DTWIN_STATS). The directory must exist.
 * DTWIN_NOISE="T:rate:dur;..."  operating-system noise of busy nodes. On a node with
 * more than T ranks, each rank loses its core rate times per second for dur seconds on
 * average (kernel work such as network interrupts, measured on the C3 with
 * /proc/<pid>/schedstat: with no idle core it must preempt a rank). Compute already
 * contains it (the trace measures elapsed time), so the noise is applied where the
 * replay has no measured time: whenever a blocking wait ends (the expanded collectives,
 * recv, wait, waitall), the rank is preempted at that instant with probability
 * rate*dur and then reacts Exp(dur) seconds later (memoryless residual). A late rank
 * delays everyone that depends on it, as in a barrier. Piecewise in the number of
 * ranks of the host, like the network factors ("0:0:0;100:2.6:0.004": only nodes with
 * more than 100 ranks). DTWIN_NOISE_SEED (default 1) makes it reproducible.
 * DTWIN_NOPROG=<bytes>: no asynchronous progress (Open MPI/UCX on the C3 only moves a
 * rendezvous message while the process is inside an MPI call: c3/bench/progress.c,
 * "overlap"). SimGrid moves posted messages while the rank computes. With this
 * variable, MPI_Isend/MPI_Irecv of more than <bytes> are not posted when the trace
 * says, but when the rank enters its next MPI operation other than Isend/Irecv (wait,
 * waitall, recv, send, a collective...), so the transfer starts only when both sides
 * are in MPI. Later Isend/Irecv are deferred too while any is pending, to keep the
 * matching order. "<bytes>:any" is the lenient variant: any MPI call, also the next
 * Isend/Irecv, posts the deferred messages (so only the last ones before a computation
 * wait); the strict default is an upper bound of the effect, the lenient one a lower bound.
 * DTWIN_CALL_COST="isend=n:s,n:s,...;irecv=...": CPU time of each call of these replay
 * actions as a function of the number n of ranks on the host (seconds, interpolated
 * in log2(n) like DTWIN_CPU_OCC, constant outside). Measured inside the application
 * (time per call of MPI_Isend/MPI_Irecv of the tracer's statistics): it grows a lot on a
 * full node (AMG on the C3: Isend 4 us with 16 ranks per node, 17.5 us with 128), which
 * the 2-process cost of DTWIN_OIS does not capture. Charged before the call, at the
 * time of the trace (also when DTWIN_NOPROG defers the message).
 * DTWIN_WAITANY=1: a "wait <src> <dst> <tag>" line completes whichever pending request
 * with that (source, destination, tag) finishes first, instead of the oldest one, as
 * SimGrid's replay does. The trace records the order in which the application saw its
 * requests complete; with MPI_Test polling (Quicksilver) a small Isend posted after a
 * large one to the same peer completes first, and binding its wait line to the large
 * (rendezvous) one makes the replay wait for a receive the peer posts only later:
 * a deadlock that the real run never had. isend, irecv, wait and waitall are then
 * replayed here with MPI_Isend/MPI_Irecv/MPI_Waitany on MPI_COMM_WORLD (sizes in bytes,
 * as the tracer writes them).
 * Usage: smpirun ... -replay trace.idx build-tools/dtwin_replay   (a shared object,
 * loaded by SMPI like smpireplaymain).
 * ===========================================================================*/
#include "simgrid/s4u.hpp"
#include "smpi/smpi.h"
#include "xbt/asserts.h"
#include "xbt/replay.hpp"
#include "xbt/str.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <tuple>
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

XBT_LOG_NEW_DEFAULT_CATEGORY(dtwin_replay, "dtwin replay");

namespace {
// Piecewise function: (threshold, a, b) sorted by threshold; value a + b*size
using Piecewise = std::vector<std::tuple<double, double, double>>;

Piecewise parse(const char* env)
{
  Piecewise f;
  const char* s = std::getenv(env);
  if (!s || !*s)
    return f;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ';')) {
    std::vector<double> v;
    std::stringstream ts(tok);
    std::string num;
    while (std::getline(ts, num, ':'))
      v.push_back(std::stod(num));
    xbt_assert(v.size() == 2 || v.size() == 3, "%s: malformed entry '%s' (expected T:v or T:a:b)", env,
               tok.c_str());
    f.emplace_back(v[0], v[1], v.size() == 3 ? v[2] : 0.0);
  }
  std::sort(f.begin(), f.end());
  return f;
}

double eval(const Piecewise& f, double size, double none = 1.0)
{
  if (f.empty())
    return none;
  auto [t0, a, b] = f.front();
  for (auto const& [t, va, vb] : f)
    if (size > t) {
      a = va;
      b = vb;
    }
  return a + b * size;
}

// --- per-node message engines (DTWIN_MSG_NIC / DTWIN_MSG_SHM) -------------------------
constexpr double ENGINE_SPEED = 1e9;   // flop/s of the node-<i>-nic/-shm hosts of the platform:
                                       // work = seconds * speed (tiny works would fall below
                                       // maxmin's precision)
// node host -> engine host, created on first use
simgrid::s4u::Host* engine(const simgrid::s4u::Host* node, bool nic)
{
  static std::unordered_map<const simgrid::s4u::Host*, simgrid::s4u::Host*> e[2];
  auto& m = e[nic];
  auto it = m.find(node);
  if (it == m.end()) {   // hosts cannot be added once the platform is sealed
    std::string name = node->get_name() + (nic ? "-nic" : "-shm");
    auto* h          = simgrid::s4u::Host::by_name_or_null(name);
    xbt_assert(h, "dtwin_replay: DTWIN_MSG_* needs a host %s in the platform (dtwin.platforms adds "
               "node-<i>-nic/-shm to TREE platforms with explicit routes)", name.c_str());
    it = m.emplace(node, h).first;
  }
  return it->second;
}

void occupy_engine(const Piecewise& f, size_t size, const simgrid::s4u::Host* src, bool nic)
{
  if (f.empty())
    return;
  double t = eval(f, static_cast<double>(size), 0.0);
  if (t > 0)
    simgrid::s4u::this_actor::exec_init(t * ENGINE_SPEED)->set_host(engine(src, nic))->wait();
}

void install_factors()
{
  static bool done = false;
  if (done)
    return;
  done = true;
  const char* names[] = {"DTWIN_LAT_FACTOR", "DTWIN_BW_FACTOR",  "DTWIN_LAT_FACTOR_LOCAL",
                         "DTWIN_BW_FACTOR_LOCAL", "DTWIN_OIS", "DTWIN_OIS_LOCAL",
                         "DTWIN_MSG_NIC", "DTWIN_MSG_SHM"};
  bool any = false;
  for (auto* n : names)
    any = any || (std::getenv(n) && *std::getenv(n));
  if (!any)
    return;
  static const Piecewise lat = parse(names[0]), bw = parse(names[1]), lat_loc = parse(names[2]),
                         bw_loc = parse(names[3]), ois = parse(names[4]), ois_loc = parse(names[5]),
                         msg_nic = parse(names[6]), msg_shm = parse(names[7]);
  auto* root = simgrid::s4u::Engine::get_instance()->get_netzone_root();
  root->set_latency_factor_cb([](double size, const simgrid::s4u::Host* src, const simgrid::s4u::Host* dst,
                                 const std::vector<simgrid::s4u::Link*>&,
                                 const std::unordered_set<simgrid::s4u::NetZone*>&) {
    return eval(src == dst ? lat_loc : lat, size);
  });
  root->set_bandwidth_factor_cb([](double size, const simgrid::s4u::Host* src, const simgrid::s4u::Host* dst,
                                   const std::vector<simgrid::s4u::Link*>&,
                                   const std::unordered_set<simgrid::s4u::NetZone*>&) {
    return eval(src == dst ? bw_loc : bw, size);
  });
  // called by the sending actor in MPI_Isend / eager MPI_Send, which then sleeps the
  // returned time: the engine is occupied here, the per-process cost is returned
  if (!ois.empty() || !ois_loc.empty() || !msg_nic.empty() || !msg_shm.empty())
    smpi_register_op_cost_callback(SmpiOperation::ISEND,
                                   [](size_t size, simgrid::s4u::Host* src, simgrid::s4u::Host* dst) {
                                     occupy_engine(src == dst ? msg_shm : msg_nic, size, src, src != dst);
                                     return eval(src == dst ? ois_loc : ois, static_cast<double>(size), 0.0);
                                   });
  if (!msg_nic.empty() || !msg_shm.empty())
    smpi_register_op_cost_callback(SmpiOperation::SEND,
                                   [](size_t size, simgrid::s4u::Host* src, simgrid::s4u::Host* dst) {
                                     occupy_engine(src == dst ? msg_shm : msg_nic, size, src, src != dst);
                                     return 0.0;   // smpi/os is 0 in this model
                                   });
  XBT_INFO("dtwin_replay: per-location network factors active (%zu/%zu network segments, %zu/%zu inside the node)",
           lat.size(), bw.size(), lat_loc.size(), bw_loc.size());
}
Piecewise occupancy_profile()
{
  return parse("DTWIN_CPU_OCC");   // (n, f, 0)
}

double occupancy_factor(const Piecewise& prof, double n)
{
  if (prof.empty())
    return 1.0;
  if (n <= std::get<0>(prof.front()))
    return std::get<1>(prof.front());
  for (size_t i = 1; i < prof.size(); i++) {
    auto [n0, f0, u0] = prof[i - 1];
    auto [n1, f1, u1] = prof[i];
    if (n <= n1) {
      double w = (std::log2(n) - std::log2(n0)) / (std::log2(n1) - std::log2(n0));
      return f0 + w * (f1 - f0);
    }
  }
  return std::get<1>(prof.back());
}

// --- simulated time per operation (DTWIN_SIMSTATS) ---------------------------------
const char* g_simstats = std::getenv("DTWIN_SIMSTATS");
// rank -> "op comm" -> (calls, simulated seconds); the simulation runs in one thread
std::unordered_map<int, std::map<std::string, std::pair<long, double>>> g_stats;

// xbt_replay_action_register, timing the action if DTWIN_SIMSTATS is set
void reg(const char* name, std::function<void(simgrid::xbt::ReplayAction&)> fn)
{
  if (!g_simstats || !*g_simstats) {
    xbt_replay_action_register(name, fn);
    return;
  }
  std::string op = name;
  xbt_replay_action_register(name, [op, fn](simgrid::xbt::ReplayAction& a) {
    double t0 = simgrid::s4u::Engine::get_clock();
    fn(a);
    std::string key = op + " " + (op.rfind("x_", 0) == 0 ? a.at(2) : std::string("-"));
    auto& st = g_stats[std::stoi(a.at(0))][key];
    st.first++;
    st.second += simgrid::s4u::Engine::get_clock() - t0;
  });
}

void write_simstats(int rank)
{
  if (!g_simstats || !*g_simstats)
    return;
  std::string f = std::string(g_simstats) + "/rank-" + std::to_string(rank) + ".txt";
  FILE* out     = std::fopen(f.c_str(), "w");
  xbt_assert(out, "dtwin_replay: cannot write %s", f.c_str());
  for (auto const& [key, st] : g_stats[rank])
    std::fprintf(out, "%s %ld %.6f\n", key.c_str(), st.first, st.second);
  std::fprintf(out, "total - 1 %.6f\n", simgrid::s4u::Engine::get_clock());
  std::fclose(out);
}

void install_compute_scaling()
{
  static const Piecewise prof = occupancy_profile();
  if (prof.empty())
    return;
  reg("compute", [](simgrid::xbt::ReplayAction& action) {
    static std::unordered_map<const simgrid::s4u::Host*, double> factor;
    const auto* host = simgrid::s4u::this_actor::get_host();
    auto it = factor.find(host);
    if (it == factor.end())
      it = factor.emplace(host, occupancy_factor(prof, static_cast<double>(host->get_actor_count()))).first;
    smpi_execute_flops(std::stod(action.at(2)) * it->second);
  });
}
// --- operating-system noise (DTWIN_NOISE) ------------------------------------------
const Piecewise g_noise = parse("DTWIN_NOISE");   // (T, rate, dur): n > T uses (rate, dur)

double noise_value(double n, bool dur)   // rate or mean duration for a host with n ranks
{
  double v = 0;
  for (auto const& [t, rate, d] : g_noise)
    if (n > t)
      v = dur ? d : rate;
  return v;
}

// called when a blocking wait of the current rank ends: maybe it was preempted then
void noise_after_wait()
{
  if (g_noise.empty())
    return;
  struct State {
    std::mt19937_64 rng;
    double p = 0, d = 0;
  };
  static std::unordered_map<const simgrid::s4u::Actor*, State> st;
  const auto* self = simgrid::s4u::Actor::self();
  auto it          = st.find(self);
  if (it == st.end()) {
    State s;
    const char* seed = std::getenv("DTWIN_NOISE_SEED");
    s.rng.seed((seed ? std::strtoull(seed, nullptr, 10) : 1) * 1000003ULL + self->get_pid());
    double n = static_cast<double>(simgrid::s4u::this_actor::get_host()->get_actor_count());
    s.d      = noise_value(n, true);
    s.p      = std::min(1.0, noise_value(n, false) * s.d);
    it       = st.emplace(self, s).first;
  }
  State& s = it->second;
  if (s.p <= 0 || s.d <= 0)
    return;
  if (std::uniform_real_distribution<double>(0, 1)(s.rng) < s.p)
    simgrid::s4u::this_actor::sleep_for(std::exponential_distribution<double>(1 / s.d)(s.rng));
}

// smpi_replay_init registers the default actions again for every rank, so the wrappers
// below are installed by every rank after its own smpi_replay_init (the previous ones are
// gone by then: there is no double wrapping)
void install_noise()
{
  if (g_noise.empty())
    return;
  for (const char* name : {"recv", "wait", "waitall"}) {
    auto orig = xbt_replay_action_get(name);
    xbt_assert(orig, "dtwin_replay: no replay action %s to wrap", name);
    xbt_replay_action_register(name, [orig](simgrid::xbt::ReplayAction& a) {
      orig(a);
      noise_after_wait();
    });
  }
}
// --- compact collectives ------------------------------------------------------------
// communicator id -> member lists (WORLD rank of each local rank). Disjoint groups of the
// same split share an id; for a given rank the id is unique.
std::map<int, std::vector<std::vector<int>>> g_comms;
char* g_buf        = nullptr;              // shared (SMPI_SHARED_MALLOC) buffer, never freed
size_t g_buf_size  = 0;

char* buffer(long bytes)
{
  if (static_cast<size_t>(bytes) > g_buf_size) {   // grow; old buffers may still be in flight
    g_buf_size = std::max<size_t>(static_cast<size_t>(bytes), 2 * g_buf_size + 1);
    g_buf      = static_cast<char*>(SMPI_SHARED_MALLOC(g_buf_size));
  }
  return g_buf;
}

struct Expander {
  std::vector<int> w;   // members
  int r = 0, n = 0;     // local rank, size
  std::vector<MPI_Request> reqs;

  Expander(int comm, int me)
  {
    if (comm == 0) {
      int ws;
      MPI_Comm_size(MPI_COMM_WORLD, &ws);
      w.resize(ws);
      for (int i = 0; i < ws; i++)
        w[i] = i;
    } else {
      auto it = g_comms.find(comm);
      xbt_assert(it != g_comms.end(), "dtwin_replay: communicator %d used before its x_comm line", comm);
      for (auto const& m : it->second)
        if (std::find(m.begin(), m.end(), me) != m.end())
          w = m;
    }
    n = static_cast<int>(w.size());
    r = static_cast<int>(std::find(w.begin(), w.end(), me) - w.begin());
    xbt_assert(r < n, "dtwin_replay: rank %d is not in communicator %d", me, comm);
  }
  // The tracer gives every collective of a communicator its own tag (COLL_TAG_BASE +
  // comm * 1e6 + sequence), but SMPI keeps a record per (source, destination, tag) that is
  // never freed: with millions of collectives (QE: 368,000 allreduces per rank) the replay
  // ran out of memory. The sequence is folded onto a few tags: matching does not change,
  // because MPI delivers messages with the same source, tag and communicator in order and
  // every member runs the collectives of a communicator in the same order.
  static int fold(int tag)
  {
    constexpr int BASE = 1 << 29, STRIDE = 1000000, KEEP = 4;
    if (tag < BASE)
      return tag;
    int t = tag - BASE;
    return BASE + (t / STRIDE) * STRIDE + (t % STRIDE) % KEEP;
  }
  void isend(int peer, int tag, long b)
  {
    reqs.emplace_back();
    MPI_Isend(buffer(b), static_cast<int>(b), MPI_BYTE, w[peer], fold(tag), MPI_COMM_WORLD, &reqs.back());
  }
  void irecv(int peer, int tag, long b)
  {
    reqs.emplace_back();
    MPI_Irecv(buffer(b), static_cast<int>(b), MPI_BYTE, w[peer], fold(tag), MPI_COMM_WORLD, &reqs.back());
  }
  void waitall()
  {
    if (!reqs.empty()) {
      MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
      noise_after_wait();
    }
    reqs.clear();
  }
  // the same algorithms as tools/pmpi_tracer/dtwin_trace.c (x_bcast, x_reduce, ...)
  void bcast(int root, long b, int tag)
  {
    int vr = (r - root + n) % n, mask = 1;
    while (mask < n) {
      if (vr & mask) {
        irecv((vr - mask + root) % n, tag, b);
        waitall();
        break;
      }
      mask <<= 1;
    }
    mask >>= 1;
    while (mask > 0) {
      if (vr + mask < n)
        isend((vr + mask + root) % n, tag, b);
      mask >>= 1;
    }
    waitall();
  }
  void reduce(int root, long b, int tag)
  {
    int vr = (r - root + n) % n;
    for (int mask = 1; mask < n; mask <<= 1) {
      if (vr & mask) {
        isend((vr - mask + root) % n, tag, b);
        waitall();
        return;
      }
      if (vr + mask < n) {
        irecv((vr + mask + root) % n, tag, b);
        waitall();
      }
    }
  }
  // allreduce as SMPI's mvapich2_rs (the algorithm of the MPI_COMM_WORLD allreduces of the
  // twin, C3_SMPI_CFG): with n not a power of two the first 2*rem ranks fold in pairs
  // (even sends to odd) and get the result back at the end. Among the p2 remaining ranks,
  // recursive doubling (log2(p2) exchanges of the whole buffer) when the buffer has fewer
  // than p2 elements (8 bytes assumed), otherwise Rabenseifner: reduce-scatter by
  // recursive halving and allgather by recursive doubling (2*log2(p2) exchanges of
  // b/2, b/4, ... bytes)
  void mvapich2_rs(long b, int tag)
  {
    int p2 = 1;
    while (2 * p2 <= n)
      p2 <<= 1;
    int rem = n - p2, nr;
    if (r < 2 * rem) {
      if (r % 2 == 0) {
        isend(r + 1, tag, b);
        waitall();
        irecv(r + 1, tag, b);
        waitall();
        return;
      }
      irecv(r - 1, tag, b);
      waitall();
      nr = r / 2;
    } else {
      nr = r - rem;
    }
    auto real = [rem](int v) { return v < rem ? 2 * v + 1 : v + rem; };
    auto exchange = [&](int mask, long bytes) {
      int peer = real(nr ^ mask);
      irecv(peer, tag, bytes);
      isend(peer, tag, bytes);
      waitall();
    };
    if (b < 8L * p2) {
      for (int mask = 1; mask < p2; mask <<= 1)
        exchange(mask, b);
    } else {
      long part = b;
      for (int mask = 1; mask < p2; mask <<= 1)   // reduce-scatter
        exchange(mask, part /= 2);
      for (int mask = p2 >> 1; mask > 0; mask >>= 1) {   // allgather
        exchange(mask, part);
        part *= 2;
      }
    }
    if (r < 2 * rem) {
      isend(r - 1, tag, b);
      waitall();
    }
  }
  void ring(long b, int steps, int tag)
  {
    for (int k = 0; k < steps; k++) {
      irecv((r - 1 + n) % n, tag, b);
      isend((r + 1) % n, tag, b);
      waitall();
    }
  }
  // Bruck's alltoall: in round k (k = 1, 2, 4...) every rank sends to r+k and receives
  // from r-k the blocks whose index has bit k set; the local rotations cost nothing here
  void bruck(long b, int tag)
  {
    for (int k = 1; k < n; k <<= 1) {
      long blocks = static_cast<long>(n / (2 * k)) * k + std::max(0, n % (2 * k) - k);
      irecv((r - k + n) % n, tag, blocks * b);
      isend((r + k) % n, tag, blocks * b);
      waitall();
    }
  }
  void pairwise(const std::vector<long>& sb, const std::vector<long>& rb, int tag)
  {
    for (int k = 1; k < n; k++) {
      int dst = (r + k) % n, src = (r - k + n) % n;
      irecv(src, tag, rb[src]);
      isend(dst, tag, sb[dst]);
      waitall();
    }
  }
};

constexpr long RING_THRESHOLD = 65536;   // as in dtwin_trace.c

void install_compact_collectives()
{
  using simgrid::xbt::ReplayAction;
  auto I = [](const ReplayAction& a, size_t i) { return std::stol(a.at(i)); };
  auto me = [](const ReplayAction& a) { return std::stoi(a.at(0)); };
  xbt_replay_action_register("x_comm", [I](ReplayAction& a) {
    int id = static_cast<int>(I(a, 2)), n = static_cast<int>(I(a, 3));
    std::vector<int> w(n);
    for (int i = 0; i < n; i++)
      w[i] = static_cast<int>(I(a, 4 + i));
    auto& lists = g_comms[id];
    if (std::find(lists.begin(), lists.end(), w) == lists.end())
      lists.push_back(w);
  });
  // "<me> x_<op> <comm> <tag> <args...>"
  reg("x_barrier", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3));
    for (int k = 1; k < x.n; k <<= 1) {
      x.irecv((x.r - k + x.n) % x.n, tag, 1);
      x.isend((x.r + k) % x.n, tag, 1);
      x.waitall();
    }
  });
  reg("x_bcast", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    x.bcast(static_cast<int>(I(a, 4)), I(a, 5), static_cast<int>(I(a, 3)));
  });
  reg("x_reduce", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    x.reduce(static_cast<int>(I(a, 4)), I(a, 5), static_cast<int>(I(a, 3)));
  });
  const char* rs_env = std::getenv("DTWIN_ALLREDUCE_RS");
  int rs             = rs_env ? std::atoi(rs_env) : 0;   // 0 tree, 1 RS below the ring, 2 RS always
  reg("x_allreduce", [I, me, rs](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3));
    long b  = I(a, 4);
    if (x.n == 1)
      return;
    if (rs >= 2) {
      x.mvapich2_rs(b, tag);
    } else if (b >= RING_THRESHOLD) {
      x.ring((b + x.n - 1) / x.n, 2 * (x.n - 1), tag);
    } else if (rs) {
      x.mvapich2_rs(b, tag);
    } else {
      x.reduce(0, b, tag);
      x.bcast(0, b, tag);
    }
  });
  const char* bruck_env = std::getenv("DTWIN_A2A_BRUCK");
  long bruck_max        = bruck_env ? std::atol(bruck_env) : 0;
  reg("x_alltoall", [I, me, bruck_max](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    if (I(a, 4) <= bruck_max && I(a, 4) == I(a, 5) && x.n > 1) {
      x.bruck(I(a, 4), static_cast<int>(I(a, 3)));
      return;
    }
    std::vector<long> sb(x.n, I(a, 4)), rb(x.n, I(a, 5));
    x.pairwise(sb, rb, static_cast<int>(I(a, 3)));
  });
  reg("x_alltoallv", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    std::vector<long> sb(x.n), rb(x.n);
    for (int i = 0; i < x.n; i++) {
      sb[i] = I(a, 4 + i);
      rb[i] = I(a, 4 + x.n + i);
    }
    x.pairwise(sb, rb, static_cast<int>(I(a, 3)));
  });
  reg("x_allgather", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    x.ring(I(a, 4), x.n - 1, static_cast<int>(I(a, 3)));
  });
  reg("x_allgatherv", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3));
    for (int k = 0; k < x.n - 1; k++) {
      int sblk = (x.r - k + x.n) % x.n, rblk = (x.r - k - 1 + x.n) % x.n;
      x.irecv((x.r - 1 + x.n) % x.n, tag, I(a, 4 + rblk));
      x.isend((x.r + 1) % x.n, tag, I(a, 4 + sblk));
      x.waitall();
    }
  });
  reg("x_scan", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3));
    long b  = I(a, 4);
    for (int k = 1; k < x.n; k <<= 1) {
      if (x.r - k >= 0)
        x.irecv(x.r - k, tag, b);
      if (x.r + k < x.n)
        x.isend(x.r + k, tag, b);
      x.waitall();
    }
  });
  // gather / scatter: "<root> <sb> <rb>"; v-variants: "<root> <size>" + n sizes on the root
  reg("x_gather", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3)), root = static_cast<int>(I(a, 4));
    if (x.r == root) {
      for (int i = 0; i < x.n; i++)
        if (i != root)
          x.irecv(i, tag, I(a, 6));
    } else {
      x.isend(root, tag, I(a, 5));
    }
    x.waitall();
  });
  reg("x_gatherv", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3)), root = static_cast<int>(I(a, 4));
    if (x.r == root) {
      for (int i = 0; i < x.n; i++)
        if (i != root)
          x.irecv(i, tag, I(a, 6 + i));
    } else {
      x.isend(root, tag, I(a, 5));
    }
    x.waitall();
  });
  reg("x_scatter", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3)), root = static_cast<int>(I(a, 4));
    if (x.r == root) {
      for (int i = 0; i < x.n; i++)
        if (i != root)
          x.isend(i, tag, I(a, 5));
    } else {
      x.irecv(root, tag, I(a, 6));
    }
    x.waitall();
  });
  reg("x_scatterv", [I, me](ReplayAction& a) {
    Expander x(static_cast<int>(I(a, 2)), me(a));
    int tag = static_cast<int>(I(a, 3)), root = static_cast<int>(I(a, 4));
    if (x.r == root) {
      for (int i = 0; i < x.n; i++)
        if (i != root)
          x.isend(i, tag, I(a, 6 + i));
    } else {
      x.irecv(root, tag, I(a, 5));
    }
    x.waitall();
  });
}
// --- no asynchronous progress (DTWIN_NOPROG) -----------------------------------------
void install_noprog()   // after every other action registration, by every rank (see install_noise)
{
  const char* env = std::getenv("DTWIN_NOPROG");
  if (!env || !*env)
    return;
  static const long thr = std::atol(env);
  using simgrid::xbt::ReplayAction;
  static std::unordered_map<const simgrid::s4u::Actor*, std::vector<ReplayAction>> pending;
  static const auto isend = xbt_replay_action_get("isend"), irecv = xbt_replay_action_get("irecv");
  xbt_assert(isend && irecv, "dtwin_replay: no isend/irecv replay action");
  auto flush = []() {
    auto it = pending.find(simgrid::s4u::Actor::self());
    if (it == pending.end() || it->second.empty())
      return;
    std::vector<ReplayAction> todo;
    todo.swap(it->second);
    for (auto& a : todo)
      (a.at(1) == "isend" ? isend : irecv)(a);
  };
  static const bool any = std::string(env).find(":any") != std::string::npos;
  for (const char* name : {"isend", "irecv"}) {
    xbt_replay_action_register(name, [flush](ReplayAction& a) {
      if (any)   // lenient: this call progresses the deferred ones too
        flush();
      auto& q = pending[simgrid::s4u::Actor::self()];
      if (!q.empty() || std::stol(a.at(4)) > thr)
        q.push_back(a);
      else
        (a.at(1) == "isend" ? isend : irecv)(a);
    });
  }
  for (const char* name : {"send", "recv", "test", "sendRecv", "wait", "waitall", "barrier", "bcast", "reduce",
                           "allreduce", "alltoall", "alltoallv", "gather", "scatter", "gatherv", "scatterv",
                           "allgather", "allgatherv", "reducescatter", "scan", "exscan", "comm_split", "comm_dup",
                           "finalize", "x_barrier", "x_bcast", "x_reduce", "x_allreduce", "x_alltoall",
                           "x_alltoallv", "x_allgather", "x_allgatherv", "x_scan", "x_gather", "x_gatherv",
                           "x_scatter", "x_scatterv"}) {
    auto orig = xbt_replay_action_get(name);
    if (!orig)
      continue;
    xbt_replay_action_register(name, [orig, flush](ReplayAction& a) {
      flush();
      orig(a);
    });
  }
}

// --- wait on the first pending request of a (source, destination, tag) (DTWIN_WAITANY) --
void install_waitany()   // before install_noise, which wraps wait/waitall
{
  const char* env = std::getenv("DTWIN_WAITANY");
  if (!env || std::atoi(env) == 0)
    return;
  using simgrid::xbt::ReplayAction;
  using Key = std::tuple<int, int, int>;   // source, destination, tag (world ranks)
  static std::unordered_map<const simgrid::s4u::Actor*, std::map<Key, std::vector<MPI_Request>>> store;
  auto I = [](const ReplayAction& a, size_t i) { return std::stol(a.at(i)); };
  // "<me> isend <dst> <tag> <bytes> [type]", "<me> irecv <src> <tag> <bytes> [type]"
  for (const char* name : {"isend", "irecv"}) {
    bool send = std::string(name) == "isend";
    xbt_replay_action_register(name, [I, send](ReplayAction& a) {
      int me = static_cast<int>(I(a, 0)), peer = static_cast<int>(I(a, 2)), tag = static_cast<int>(I(a, 3));
      long b = I(a, 4);
      MPI_Request req;
      if (send)
        MPI_Isend(buffer(b), static_cast<int>(b), MPI_BYTE, peer, tag, MPI_COMM_WORLD, &req);
      else
        MPI_Irecv(buffer(b), static_cast<int>(b), MPI_BYTE, peer, tag, MPI_COMM_WORLD, &req);
      store[simgrid::s4u::Actor::self()][send ? Key(me, peer, tag) : Key(peer, me, tag)].push_back(req);
    });
  }
  // "<me> wait <src> <dst> <tag>"
  xbt_replay_action_register("wait", [I](ReplayAction& a) {
    auto& st = store[simgrid::s4u::Actor::self()];
    auto it  = st.find(Key(static_cast<int>(I(a, 2)), static_cast<int>(I(a, 3)), static_cast<int>(I(a, 4))));
    if (it == st.end())   // as SimGrid: already completed by a test, nothing to wait for
      return;
    auto& v = it->second;
    int idx = 0;
    if (v.size() == 1)
      MPI_Wait(&v[0], MPI_STATUS_IGNORE);
    else
      MPI_Waitany(static_cast<int>(v.size()), v.data(), &idx, MPI_STATUS_IGNORE);
    v.erase(v.begin() + idx);
    if (v.empty())
      st.erase(it);
  });
  xbt_replay_action_register("waitall", [](ReplayAction&) {
    auto& st = store[simgrid::s4u::Actor::self()];
    std::vector<MPI_Request> all;
    for (auto& [_, v] : st)
      all.insert(all.end(), v.begin(), v.end());
    st.clear();
    if (!all.empty())
      MPI_Waitall(static_cast<int>(all.size()), all.data(), MPI_STATUSES_IGNORE);
  });
}

// --- per-call CPU cost by occupancy (DTWIN_CALL_COST) ----------------------------------
void install_call_cost()   // after install_noprog, by every rank
{
  const char* env = std::getenv("DTWIN_CALL_COST");
  if (!env || !*env)
    return;
  static const std::map<std::string, Piecewise> prof = [env]() {
    std::map<std::string, Piecewise> m;
    std::stringstream ss(env);
    std::string op;
    while (std::getline(ss, op, ';')) {
      auto eq = op.find('=');
      xbt_assert(eq != std::string::npos, "DTWIN_CALL_COST: malformed entry '%s' (op=n:s,...)", op.c_str());
      Piecewise f;
      std::stringstream ps(op.substr(eq + 1));
      std::string pt;
      while (std::getline(ps, pt, ',')) {
        auto c = pt.find(':');
        xbt_assert(c != std::string::npos, "DTWIN_CALL_COST: malformed point '%s'", pt.c_str());
        f.emplace_back(std::stod(pt.substr(0, c)), std::stod(pt.substr(c + 1)), 0.0);
      }
      std::sort(f.begin(), f.end());
      m[op.substr(0, eq)] = f;
    }
    return m;
  }();
  for (auto const& [name, f] : prof) {
    auto orig = xbt_replay_action_get(name.c_str());
    xbt_assert(orig, "DTWIN_CALL_COST: no replay action %s", name.c_str());
    const Piecewise* fp = &f;
    xbt_replay_action_register(name.c_str(), [orig, fp](simgrid::xbt::ReplayAction& a) {
      const auto* host = simgrid::s4u::this_actor::get_host();
      double t         = occupancy_factor(*fp, static_cast<double>(host->get_actor_count()));
      if (t > 0)
        smpi_execute_flops(t * host->get_speed());
      orig(a);
    });
  }
}

void install_progress(int rank)
{
  const char* env = std::getenv("DTWIN_PROGRESS");
  double dt       = env ? std::atof(env) : 0;
  if (rank != 0 || dt <= 0)
    return;
  simgrid::s4u::Actor::create("dtwin_progress", simgrid::s4u::this_actor::get_host(), [dt]() {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
      simgrid::s4u::this_actor::sleep_for(dt);
      double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "dtwin_progress: simulated %.2f s, wall %.0f s\n", simgrid::s4u::Engine::get_clock(), wall);
      std::fflush(stderr);
    }
  })->daemonize();
}
} // namespace

// main() follows SimGrid's src/smpi/smpi_replay_main.cpp (Copyright (c) 2018-2025 The
// SimGrid Team, GNU LGPL 2.1), with the dtwin actions installed around smpi_replay_init.
int main(int argc, char* argv[])
{
  if (simgrid::s4u::Actor::self() == nullptr) {
    XBT_ERROR("dtwin_replay must be run through smpirun -replay.");
    return 1;
  }
  const auto* properties = simgrid::s4u::Actor::self()->get_properties();
  if (properties->find("smpi_replay") == properties->end()) {
    XBT_ERROR("invalid dtwin_replay execution. Please use smpirun -replay instead.");
    return 1;
  }
  install_factors();   // first actor to run, before any communication

  const char* instance_id = properties->at("instance_id").c_str();
  const int rank          = xbt_str_parse_int(properties->at("rank").c_str(), "Cannot parse rank");
  const char* shared_trace = simgrid::s4u::Actor::self()->get_property("tracefile");
  const char* private_trace = argv[1];
  double start_delay_flops  = 0;
  if (argc > 2)
    start_delay_flops = xbt_str_parse_double(argv[2], "Cannot parse start_delay_flops");

  smpi_replay_init(instance_id, rank, start_delay_flops);
  install_compute_scaling();   // after smpi_replay_init, which registers the default actions
  install_waitany();           // replaces isend/irecv/wait/waitall (DTWIN_WAITANY=1)
  install_noise();             // wraps the default recv/wait/waitall actions
  install_compact_collectives();
  install_noprog();      // wraps the actions registered above
  install_call_cost();   // outermost: charged at the time of the trace
  install_progress(rank);
  int new_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &new_rank);
  xbt_assert(new_rank == rank, "Rank inconsistency. Got %d, expected %d", new_rank, rank);
  if (shared_trace)
    xbt_replay_set_tracefile(shared_trace);
  smpi_replay_main(rank, private_trace);
  write_simstats(rank);
  return 0;
}
