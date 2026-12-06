// Independent exact clipped-flow path coverage on the raw timed core domain.
#include "timed_dp.hpp"

#include <array>
#include <cstdlib>
#include <iostream>

namespace {
using namespace hpdsp_audit;
using Balances = std::array<Integer, 5>;

struct Direction {
    int numerator;
    std::vector<Vertex> graph;
    Integer positive = 0;
};

struct Charge {
    int first, second;
    Integer fee;
};

class Search {
    std::vector<Vertex> clocks;
    std::vector<Direction> directions;
    std::vector<Integer> inventory, orders, primary;
    std::vector<std::vector<Charge>> charges;
    std::vector<bool> used;
    std::vector<int> path;
    int limit = 0, scale = 0;
    Integer threshold = 0, multiplier = 0;
    std::uint64_t visits = 0;

    void extend(int node, int previous, int remaining, Integer base, Integer load,
                Integer delivered, const Balances& available) {
        ++visits;
        const Integer net = base + multiplier * delivered;
        for (std::size_t d = 0; d < directions.size(); ++d) {
            Direction& rule = directions[d];
            Vertex& here = rule.graph[node];
            const Integer future = here.tail(remaining, remembered(here, used)).omit(previous);
            if (future == unreachable ||
                scale * net + multiplier * rule.numerator * load
                    + std::min(available[d], future) < scale * threshold) {
                return;
            }
        }
        const Vertex& at = clocks[node];
        if (at.return_clock >= 0 && remaining >= at.return_clock && net >= threshold) {
            std::cout << 'P';
            for (int station : path) std::cout << ' ' << station;
            std::cout << '\n';
        }
        for (const Arc& arc : at.onward) {
            if (arc.need > remaining) break;
            const int dest = arc.destination;
            if (used[dest]) continue;
            auto capital = available;
            for (std::size_t d = 0; d < directions.size(); ++d) {
                capital[d] -= std::max(Integer(0), directions[d].graph[dest].weight);
            }
            const Integer on_board = load + inventory[dest];
            const Integer drop = std::min(on_board, orders[dest]);
            Integer fee = 0;
            for (const Charge& cost : charges[dest]) {
                if (used[cost.first] != used[cost.second]) fee += cost.fee;
            }
            used[dest] = true;
            path.push_back(dest);
            extend(dest, node, remaining - arc.duration, base + primary[dest] - fee, on_board - drop,
                   delivered + drop, capital);
            path.pop_back();
            used[dest] = false;
        }
    }

public:
    explicit Search(std::istream& input) {
        int n, rounds;
        std::size_t charge_count;
        Integer numerator, denominator, a, b;
        input >> n >> limit >> threshold >> numerator >> denominator >> a >> b >> multiplier
              >> rounds >> scale >> charge_count;
        if (!input || n < 1 || n > 256 || limit < 0 || limit > 4096 || numerator < 1 ||
            denominator < 1 || multiplier < 1 || rounds < 1 || rounds > 5 || scale < 1 || scale > 256) {
            throw std::runtime_error("bad clipped-flow replay header");
        }
        clocks.resize(n);
        inventory.resize(n);
        orders.resize(n);
        primary.resize(n);
        charges.resize(n);
        used.resize(n);
        for (int v = 0; v < n; ++v) {
            Vertex& clock = clocks[v];
            std::size_t degree;
            Integer stock, people, rent;
            input >> stock >> people >> rent >> clock.depart >> clock.finish >> clock.return_clock
                  >> clock.root >> degree;
            if (!input || degree >= clocks.size()) throw std::runtime_error("bad clipped-flow vertex");
            inventory[v] = stock * denominator;
            orders[v] = people * numerator;
            primary[v] = a * stock + b * people - rent;
            clock.onward.resize(degree);
            int last_need = -1;
            for (auto& arc : clock.onward) {
                input >> arc.destination >> arc.duration >> arc.need;
                if (!input || arc.destination <= 0 || arc.destination >= n || arc.duration <= 0 ||
                    arc.need < arc.duration || arc.need < last_need) {
                    throw std::runtime_error("bad clipped-flow original arc");
                }
                last_need = arc.need;
            }
        }
        directions.resize(rounds);
        for (Direction& rule : directions) {
            input >> rule.numerator;
            if (!input || rule.numerator < 0 || rule.numerator > scale) {
                throw std::runtime_error("bad clipped-flow direction");
            }
            rule.graph = clocks;
            for (int v = 0; v < n; ++v) {
                Vertex& here = rule.graph[v];
                std::size_t width;
                input >> width;
                if (!input || width > 7) throw std::runtime_error("bad clipped-flow memory width");
                here.memory.resize(width);
                for (auto& node : here.memory) {
                    input >> node;
                    if (!input || node <= 0 || node >= n) throw std::runtime_error("bad clipped-flow memory");
                }
                here.weight = scale * primary[v] + multiplier *
                    (rule.numerator * inventory[v] + (scale - rule.numerator) * orders[v]);
                if (here.depart >= 0) rule.positive += std::max(Integer(0), here.weight);
            }
        }
        for (std::size_t k = 0; k < charge_count; ++k) {
            int a, b, c;
            Integer fee;
            input >> a >> b >> c >> fee;
            if (!input || a <= 0 || a >= b || b >= c || c >= n || fee < 0) {
                throw std::runtime_error("bad three-site charge");
            }
            charges[a].push_back({b, c, fee});
            charges[b].push_back({a, c, fee});
            charges[c].push_back({a, b, fee});
        }
    }

    void execute() {
        for (Direction& rule : directions) timed_table(rule.graph, limit);
        for (int start = 1; start < static_cast<int>(clocks.size()); ++start) {
            const Vertex& here = clocks[start];
            if (!here.root) continue;
            Balances left{};
            for (std::size_t d = 0; d < directions.size(); ++d) {
                const auto& rule = directions[d];
                left[d] = rule.positive - std::max(Integer(0), rule.graph[start].weight);
            }
            used[start] = true;
            path.push_back(start);
            const auto drop = std::min(inventory[start], orders[start]);
            extend(start, 0, limit - here.depart, primary[start], inventory[start] - drop, drop, left);
            path.pop_back();
            used[start] = false;
        }
        std::cout << "DONE " << visits << '\n';
    }
};
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        Search(std::cin).execute();
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
