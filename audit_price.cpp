// Independent threshold checker. No optimiser, price search order or price
// frontier input. The active prefix uses delivered volume and carried stock.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

using Number = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr Number impossible = -(Number{1} << 61);

struct Road {
    int v;
    int cost;
    Number wage;
    bool marked;
};

struct Vertex {
    Number s, d;
    int offset;
    std::vector<int> memory, markers;
    std::vector<Road> exits;
    Road back;
};

class Replay {
    int vertices, horizon, a, b, states = 0, flags;
    Number payload, threshold;
    Clock::time_point deadline;
    std::vector<Vertex> graph;
    std::vector<std::array<Number, 2>> ceilings;
    std::vector<unsigned char> visited;
    std::vector<std::array<Number, 4>> charges;
    std::int64_t checked = 0;
    bool timed_out = false;

    std::size_t index(int time, int slot, int needed) const {
        return (std::size_t(time) * states + slot) * flags + needed;
    }

    int transfer(int u, int v, int mask) const {
        const auto& markers = graph[v].markers;
        int out = markers[u];
        for (int i = 0; i < int(graph[u].memory.size()); ++i) {
            if (mask & (1 << i)) out |= markers[graph[u].memory[i]];
        }
        return out;
    }

    bool can_return(int u, int remaining, bool needed) const {
        const Road& r = graph[u].back;
        return r.cost <= remaining && (!needed || r.marked);
    }

    bool covers(int u, int time, int memory, bool needed, Number value, Number load) {
        const auto& limit = ceilings[index(time, graph[u].offset + memory, needed)];
        if (limit[0] == impossible || value + std::min(limit[0], load + limit[1]) <= threshold) {
            return true;
        }
        if ((checked++ & 1023) == 0 && Clock::now() >= deadline) {
            timed_out = true;
            return false;
        }
        if (can_return(u, time, needed) && value + graph[u].back.wage > threshold) return false;
        visited[u] = 1;
        for (const Road& road : graph[u].exits) {
            if (visited[road.v] || road.cost > time) continue;
            const Vertex& v = graph[road.v];
            Number carried = std::min(payload, load + v.s);
            Number delivery = std::min(carried, v.d);
            Number fee = 0;
            for (const auto& triplet : charges) {
                int already = 0;
                bool contains = false;
                for (int i = 0; i < 3; ++i) {
                    already += visited[triplet[i]];
                    contains |= triplet[i] == road.v;
                }
                if (contains && already == 1) fee += triplet[3];
            }
            if (!covers(road.v, time-road.cost, transfer(u, road.v, memory), needed && !road.marked,
                        value + road.wage + delivery - fee, carried - delivery)) return false;
        }
        visited[u] = 0;
        return true;
    }

public:
    void read() {
        int seconds;
        std::cin >> vertices >> horizon >> payload >> a >> b >> threshold >> seconds;
        int count;
        std::cin >> count;
        charges.resize(count);
        for (auto& row : charges) for (auto& term : row) std::cin >> term;
        flags = b < 0 ? 1 : 2;
        graph.resize(vertices);
        visited.assign(vertices, 0);
        for (int u=0; u<vertices; ++u) {
            Vertex& x = graph[u];
            int width;
            std::cin >> x.s >> x.d >> width;
            x.memory.resize(width);
            x.markers.assign(vertices, 0);
            for (int i = 0; i < width; ++i) {
                std::cin >> x.memory[i];
                x.markers[x.memory[i]] |= 1 << i;
            }
            x.offset = states;
            if (u) states += 1 << width;
        }
        for (int u=0; u<vertices; ++u) {
            for (int v=0; v<vertices; ++v) {
                Road r{v, 0, 0, (u == a || a == -2) && v == b};
                std::cin >> r.cost >> r.wage;
                if (!v) graph[u].back = r;
                else if (r.cost <= horizon && u != v) graph[u].exits.push_back(r);
            }
        }
        deadline = Clock::now() + std::chrono::seconds(seconds);
    }

    void run() {
        // The optional domain contains the empty route of score zero.
        // A required domain has no such witness and may have a signed cap.
        if (flags == 1 && threshold < 0) {
            std::cout << "{\"pass\":false,\"timed_out\":false,\"nodes\":0}\n";
            return;
        }
        ceilings.assign(std::size_t(horizon+1) * states * flags, {impossible, impossible});
        for (int time = 0; time <= horizon; ++time) {
            for (int u = 1; u < vertices; ++u) {
                const Vertex& x = graph[u];
                for (int mask = 0; mask < (1 << x.memory.size()); ++mask) {
                    for (int needed = 0; needed < flags; ++needed) {
                        auto& high = ceilings[index(time, x.offset + mask, needed)];
                        if (can_return(u, time, needed)) high = {x.back.wage, x.back.wage};
                        for (const auto& road : x.exits) {
                            if (road.cost > time || (mask & x.markers[road.v])) continue;
                            const auto& y = graph[road.v];
                            const auto& next = ceilings[index(time - road.cost, y.offset + transfer(u, road.v, mask),
                                                              needed && !road.marked)];
                            if (next[0] == impossible) continue;
                            const Number agency = next[0] + y.d;
                            const Number supplier = next[1] + y.s;
                            const Number cost = road.wage;
                            for (int side = 0; side <= 1; ++side) {
                                const Number load_crossing = side == 0 ? payload : 0;
                                high[side] = std::max(high[side], cost + std::min(agency, supplier + load_crossing));
                            }
                        }
                    }
                }
            }
        }
        bool pass = true;
        std::vector<Number> starts(vertices, 0);
        for (const Road& r : graph[0].exits) {
            const Vertex& to = graph[r.v];
            bool needed = flags == 2 && !r.marked;
            const Number carried = std::min(payload, to.s);
            const Number delivery = std::min(carried, to.d);
            const auto& tail = ceilings[index(horizon-r.cost, to.offset, needed)];
            if (tail[0] != impossible) {
                starts[r.v] = std::max(Number{0}, r.wage + delivery +
                                                std::min(tail[0], carried - delivery + tail[1]));
            }
            if (!covers(r.v, horizon-r.cost, 0, needed, r.wage + delivery, carried - delivery)) {
                pass = false;
                break;
            }
        }
        std::cout << "{\"pass\":" << (pass ? "true" : "false") << ",\"timed_out\":"
                  << (timed_out ? "true" : "false") << ",\"nodes\":" << checked << ",\"starts\":[";
        for (int u=0; u<vertices; ++u) {
            if (u) std::cout << ',';
            std::cout << starts[u];
        }
        std::cout << "]}\n";
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Replay test;
    test.read();
    test.run();
}
