/**
 * route_matrix – Extracts the distance matrix of a SimGrid platform.
 * -------------------------------------------------------------------
 * For every pair of hosts (i, j) it computes the route SimGrid would use and
 * prints:
 *   i j hops latency(s) bottleneck_bandwidth(B/s)
 *
 * This is the "hardware view" consumed by the heuristic mappers and the RL
 * agent (physical graph). A C++ tool is used because the SimGrid 4.1 Python
 * bindings crash on some topologies (Fat-Tree).
 *
 * Usage: route_matrix <platform.xml> [hostlist.txt]
 *   hostlist.txt: one host per line (default: all hosts, sorted by natural
 *                 name order).
 * Output (stdout):
 *   line 1: N
 *   N lines: "host_name cores"
 *   N*N lines: "i j hops lat bw"
 */
#include <simgrid/s4u.hpp>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unordered_map>
#include <limits>
#include <string>
#include <vector>

namespace sg4 = simgrid::s4u;

// Natural order: node-2 < node-10
static bool natural_less(const std::string& a, const std::string& b)
{
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (std::isdigit(a[i]) && std::isdigit(b[j])) {
            size_t i2 = i, j2 = j;
            while (i2 < a.size() && std::isdigit(a[i2])) ++i2;
            while (j2 < b.size() && std::isdigit(b[j2])) ++j2;
            unsigned long long x = std::stoull(a.substr(i, i2 - i)), y = std::stoull(b.substr(j, j2 - j));
            if (x != y) return x < y;
            i = i2; j = j2;
        } else {
            if (a[i] != b[j]) return a[i] < b[j];
            ++i; ++j;
        }
    }
    return a.size() - i < b.size() - j;
}

int main(int argc, char** argv)
{
    sg4::Engine e(&argc, argv);
    if (argc < 2) {
        std::fprintf(stderr, "Uso: %s <platform.xml> [hostlist.txt]\n", argv[0]);
        return 1;
    }
    e.load_platform(argv[1]);
    e.seal_platform();   // StarZones (flat clusters) only add their router routes when sealed

    std::vector<sg4::Host*> hosts;
    if (argc >= 3) {
        std::ifstream in(argv[2]);
        std::string name;
        while (in >> name) {
            sg4::Host* h = e.host_by_name_or_null(name);
            if (!h) { std::fprintf(stderr, "Host desconocido: %s\n", name.c_str()); return 1; }
            hosts.push_back(h);
        }
    } else {
        hosts = e.get_all_hosts();
        std::sort(hosts.begin(), hosts.end(),
                  [](sg4::Host* a, sg4::Host* b) { return natural_less(a->get_name(), b->get_name()); });
    }

    const size_t n = hosts.size();
    std::printf("%zu\n", n);
    for (auto* h : hosts) std::printf("%s %d\n", h->get_cname(), h->get_core_count());

    std::vector<sg4::Link*> links;
    // Optional link-level routes (DTWIN_LINKS=1 in the environment): needed by the
    // congestion-aware mapper, which accumulates traffic per link.
    const char* want = std::getenv("DTWIN_LINKS");
    const bool with_links = want && want[0] == '1';
    std::vector<std::vector<size_t>> routes;
    std::vector<sg4::Link*> link_list;
    std::unordered_map<sg4::Link*, size_t> link_id;

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                std::printf("%zu %zu 0 0 inf\n", i, j);
                if (with_links) routes.emplace_back();
                continue;
            }
            links.clear();
            double lat = 0;
            hosts[i]->route_to(hosts[j], links, &lat);
            double bw = std::numeric_limits<double>::infinity();
            for (auto* l : links) bw = std::min(bw, l->get_bandwidth());
            std::printf("%zu %zu %zu %.9g %.9g\n", i, j, links.size(), lat, bw);
            if (with_links) {
                std::vector<size_t> r;
                for (auto* l : links) {
                    auto it = link_id.find(l);
                    if (it == link_id.end()) {
                        it = link_id.emplace(l, link_list.size()).first;
                        link_list.push_back(l);
                    }
                    r.push_back(it->second);
                }
                routes.push_back(std::move(r));
            }
        }
    }
    if (with_links) {
        // "LINKS L" + L lines "id bandwidth sharing(0=shared,1=fatpipe)" + N*N route lines "k id1 .. idk"
        std::printf("LINKS %zu\n", link_list.size());
        for (size_t k = 0; k < link_list.size(); ++k)
            std::printf("%zu %.9g %d\n", k, link_list[k]->get_bandwidth(),
                        link_list[k]->get_sharing_policy() == sg4::Link::SharingPolicy::FATPIPE ? 1 : 0);
        for (auto const& r : routes) {
            std::printf("%zu", r.size());
            for (size_t id : r) std::printf(" %zu", id);
            std::printf("\n");
        }
    }
    return 0;
}
