#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace hpdsp_audit {
using Integer = std::int64_t;
constexpr Integer unreachable = -(Integer(1) << 62);

struct Tail {
    Integer best = unreachable;
    Integer spare = unreachable;
    int destination = -1;

    Integer omit(int predecessor) const {
        return predecessor == destination ? spare : best;
    }
    void add(Integer value, int next) {
        if (value > best) {
            spare = best;
            best = value;
            destination = next;
        } else {
            spare = std::max(spare, value);
        }
    }
};

struct Arc {
    int destination;
    int duration;
    int need;
    unsigned prohibited;
    std::vector<unsigned> transferred;
};

struct Vertex {
    Integer weight = 0;
    Integer penalty = 0;
    int depart = -1;
    int finish = -1;
    int return_clock = -1;
    bool root = false;
    std::vector<int> memory;
    std::vector<Arc> onward;
    std::vector<Tail> table;

    unsigned options() const {
        return 1u << memory.size();
    }
    unsigned flag(int node) const {
        const auto at = std::find(memory.begin(), memory.end(), node);
        return at == memory.end() ? 0u : 1u << (at - memory.begin());
    }
    Tail& tail(int remaining, unsigned state) {
        return table[static_cast<std::size_t>(remaining) * options() + state];
    }
};

inline void timed_table(std::vector<Vertex>& graph, int limit) {
    for (auto& vertex : graph) {
        if (vertex.depart >= 0) {
            if (vertex.depart + vertex.finish > limit || vertex.finish < 0) {
                throw std::runtime_error("bad original station clock");
            }
            vertex.table.resize(std::size_t(limit - vertex.depart + 1) * vertex.options());
        }
    }
    for (int node = 0; node < static_cast<int>(graph.size()); ++node) {
        Vertex& origin = graph[node];
        for (Arc& arc : origin.onward) {
            const Vertex& dest = graph[arc.destination];
            if (dest.depart < 0 || dest.depart > origin.depart + arc.duration) {
                throw std::runtime_error("bad original-arc departure clock");
            }
            arc.prohibited = origin.flag(arc.destination);
            arc.transferred.resize(origin.options());
            for (unsigned state = 0; state < origin.options(); ++state) {
                unsigned after = dest.flag(node);
                for (unsigned bit = 0; bit < origin.memory.size(); ++bit) {
                    if (state & (1u << bit)) after |= dest.flag(origin.memory[bit]);
                }
                arc.transferred[state] = after;
            }
        }
    }
    for (int budget = 0; budget <= limit; ++budget) {
        for (int node = 1; node < static_cast<int>(graph.size()); ++node) {
            Vertex& origin = graph[node];
            if (origin.depart < 0 || budget < origin.finish || budget + origin.depart > limit) continue;
            for (unsigned state = 0; state < origin.options(); ++state) {
                Tail& result = origin.tail(budget, state);
                if (origin.return_clock >= 0 && budget >= origin.return_clock) result.add(0, -1);
                for (const Arc& arc : origin.onward) {
                    if (arc.need > budget) break;
                    if (state & arc.prohibited) continue;
                    Vertex& dest = graph[arc.destination];
                    const auto value = dest.tail(budget - arc.duration, arc.transferred[state]).omit(node);
                    if (value != unreachable) result.add(value + dest.weight - dest.penalty, arc.destination);
                }
            }
        }
    }
}

inline unsigned remembered(const Vertex& vertex, const std::vector<bool>& used) {
    unsigned memory = 0;
    for (unsigned bit = 0; bit < vertex.memory.size(); ++bit) {
        if (used[vertex.memory[bit]]) memory |= 1u << bit;
    }
    return memory;
}
}  // namespace hpdsp_audit
