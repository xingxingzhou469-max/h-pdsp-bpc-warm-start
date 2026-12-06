// Independent exact replay of a linear-profit superset of competitive core paths.
#include "timed_dp.hpp"

#include <cstdlib>
#include <iostream>

namespace {
using namespace hpdsp_audit;

class CoreSearch {
    int limit = 0;
    Integer threshold = 0;
    Integer penalty_pool = 0;
    Integer positive_pool = 0;
    std::uint64_t states = 0;
    std::vector<Vertex> graph;
    std::vector<bool> used;
    std::vector<int> path;

    void next(int node, int predecessor, int remaining, Integer net, Integer positive_left,
              Integer penalty_paid) {
        ++states;
        if (net + positive_left < threshold) return;
        Vertex& vertex = graph[node];
        const Integer add = vertex.tail(remaining, remembered(vertex, used)).omit(predecessor);
        if (add == unreachable || net + add + penalty_pool - penalty_paid < threshold) return;

        if (vertex.return_clock >= 0 && remaining >= vertex.return_clock && net >= threshold) {
            std::cout << 'P';
            for (int station : path) std::cout << ' ' << station;
            std::cout << '\n';
        }
        for (const auto& arc : vertex.onward) {
            if (arc.need > remaining) break;
            const int dest = arc.destination;
            if (used[dest]) continue;
            used[dest] = true;
            path.push_back(dest);
            const Vertex& target = graph[dest];
            next(dest, node, remaining - arc.duration, net + target.weight,
                 positive_left - std::max(Integer(0), target.weight), penalty_paid + target.penalty);
            path.pop_back();
            used[dest] = false;
        }
    }

public:
    explicit CoreSearch(std::istream& input) {
        int n;
        if (!(input >> n >> limit >> threshold) || n < 1 || n > 256 || limit < 0 || limit > 4096) {
            throw std::runtime_error("unsupported independent replay dimensions");
        }
        graph.resize(n);
        used.resize(n);
        for (int node = 0; node < n; ++node) {
            Vertex& vertex = graph[node];
            std::size_t width;
            std::size_t degree;
            input >> vertex.weight >> vertex.penalty >> vertex.depart >> vertex.finish
                  >> vertex.return_clock >> vertex.root >> width >> degree;
            if (!input || width > 7 || degree >= graph.size()) throw std::runtime_error("bad vertex header");
            vertex.memory.resize(width);
            for (auto& old : vertex.memory) {
                input >> old;
                if (!input || old <= 0 || old >= n) throw std::runtime_error("bad memory vertex");
            }
            vertex.onward.resize(degree);
            int last_need = -1;
            for (auto& arc : vertex.onward) {
                input >> arc.destination >> arc.duration >> arc.need;
                if (!input || arc.destination <= 0 || arc.destination >= n || arc.duration <= 0 ||
                    arc.need < arc.duration || arc.need < last_need) {
                    throw std::runtime_error("bad original-arc row");
                }
                last_need = arc.need;
            }
            penalty_pool += vertex.penalty;
            if (vertex.depart >= 0) {
                positive_pool += std::max(Integer(0), vertex.weight);
            }
        }
    }

    void execute() {
        timed_table(graph, limit);
        for (int node = 1; node < static_cast<int>(graph.size()); ++node) {
            Vertex& root = graph[node];
            if (!root.root) continue;
            used[node] = true;
            path.push_back(node);
            next(node, 0, limit - root.depart, root.weight,
                 positive_pool - std::max(Integer(0), root.weight), root.penalty);
            path.pop_back();
            used[node] = false;
        }
        std::cout << "DONE " << states << '\n';
    }
};
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        CoreSearch(std::cin).execute();
        return EXIT_SUCCESS;
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return EXIT_FAILURE;
    }
}
