#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#endif
#define main elementary_pricing_main
#include "pricing_src/core.cpp"
#undef main
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include <array>

namespace {

struct FlowState {
    Score additive = 0;
    Score stock = 0;
    Score delivered = 0;
    std::array<int, 5> masks{};
    std::array<Score, 5> paid{};
};

struct FlowDirection {
    Graph graph;
    std::unique_ptr<Completion> suffix;
    int numerator;
};

class ClockCompletion {
public:
    int cutoff;
    ClockCompletion(const Graph& graph, int cutoff) : cutoff(cutoff), graph(graph) {}

    bool build(Clock::time_point deadline, Score num, Score den, Score weight) {
        if (!graph.positive_core_costs || static_cast<Wide>(graph.limit+1)*graph.n > 5'000'000) {
            return false;
        }
        table.resize((static_cast<std::size_t>(graph.limit)+1)*graph.n);
        std::vector<Score> early(graph.n), late(graph.n);
        for (int u = 1; u < graph.n; ++u) {
            early[u] = 4*(graph.reward[u]+weight*den*graph.stock[u]);
            late[u] = 4*(graph.reward[u]+weight*num*graph.people[u]);
        }
        for (int elapsed = graph.limit; elapsed >= 0; --elapsed) {
            if (Clock::now() >= deadline) return false;
            for (int u = 1; u < graph.n; ++u) {
                if (elapsed < graph.start_time[u] || elapsed > graph.limit-graph.return_time[u]) {
                    continue;
                }
                Best& cell = table[at(elapsed, u)];
                if (graph.customer[u]) cell.add(0, finish);
                for (int v = 1; v < graph.n; ++v) {
                    if (u == v) continue;
                    const int arrival = elapsed+graph.cost[u][v];
                    if (arrival > graph.limit-graph.return_time[v]) continue;
                    const auto cont = table[at(arrival, v)].value(u);
                    if (cont != neg) cell.add(cont+(arrival <= cutoff ? early[v] : late[v]), v);
                }
            }
        }
        return true;
    }

    Score value(int elapsed, int u, int previous) const {
        return table[at(elapsed, u)].value(previous);
    }

private:
    const Graph& graph;
    std::vector<Best> table;

    std::size_t at(int elapsed, int u) const {
        return static_cast<std::size_t>(elapsed)*graph.n+u;
    }
};

struct FlowSearch {
    Graph graph;
    Score num = 0, den = 0, weight = 0, threshold = 0;
    int route_limit = 0;
    std::int64_t node_limit = 0, root_limit = 0, nodes = 0;
    Clock::time_point deadline;
    bool collect = false;
    std::vector<FlowDirection> directions;
    std::vector<ClockCompletion> clocks;
    std::vector<unsigned char> seen;
    std::vector<int> path;
    std::vector<std::vector<int>> catalog;
    RouteStore store;

    explicit FlowSearch(int route_limit) : route_limit(route_limit), store(std::max(1, route_limit)) {}

    FlowState append(FlowState state, int v) const {
        state.additive += graph.reward[v];
        state.stock += den * graph.stock[v];
        const auto delivery = std::min(state.stock, num * graph.people[v]);
        state.stock -= delivery;
        state.delivered += delivery;
        return state;
    }

    Score value(const FlowState& state) const {
        return state.additive + weight * state.delivered;
    }

    Score target() const {
        return collect ? threshold : store.best + 1;
    }

    static Score floor_quarter(Score value) {
        return value >= 0 ? value / 4 : (value - 3) / 4;
    }

    Score upper(int v, int previous, int time, const FlowState& state) const {
        Score cap = std::numeric_limits<Score>::max();
        const auto net = 4 * value(state);
        for (unsigned i = 0; i < directions.size(); ++i) {
            const auto& direction = directions[i];
            Score rest;
            if (direction.suffix) {
                rest = direction.suffix->value(time, v, state.masks[i], previous);
                if (rest == neg) return neg;
                rest += direction.suffix->lambda_sum-state.paid[i];
            } else {
                rest = direction.graph.positive_bound;
                for (int u : path) rest -= std::max(Score(0), direction.graph.reward[u]);
                rest -= std::max(Score(0), direction.graph.reward[v]);
            }
            const auto prefix = net + weight * direction.numerator * state.stock;
            cap = std::min(cap, floor_quarter(prefix + rest));
        }
        const int elapsed = graph.limit-time;
        for (const auto& clock : clocks) {
            const Score rest = clock.value(elapsed, v, previous);
            if (rest == neg) return neg;
            const auto prefix = net+(elapsed <= clock.cutoff ? 4*weight*state.stock : 0);
            cap = std::min(cap, floor_quarter(prefix+rest));
        }
        return cap;
    }

    void offer_relaxation(const Completion& suffix) {
        if (collect) return;
        for (int v = 1; v < graph.n; ++v) {
            const auto relaxed = suffix.walk(v);
            if (relaxed.empty()) continue;
            std::vector<int> core;
            std::vector<int> position(graph.n, -1);
            for (int u : relaxed) {
                if (position[u] < 0) {
                    position[u] = static_cast<int>(core.size());
                    core.push_back(u);
                } else {
                    while (core.back() != u) {
                        position[core.back()] = -1;
                        core.pop_back();
                    }
                }
            }
            int elapsed = graph.start_time[core.front()];
            FlowState state;
            std::vector<int> prefix;
            for (int u : core) {
                if (!prefix.empty()) elapsed += graph.cost[prefix.back()][u];
                prefix.push_back(u);
                state = append(state, u);
                if (graph.customer[u] && elapsed <= graph.limit - graph.return_time[u]) {
                    store.offer(value(state), prefix);
                }
            }
        }
    }

    void setup(const std::vector<int>& cuts) {
        seen.resize(graph.n);
        const auto begin = Clock::now();
        const auto budget = deadline-begin;
        const auto clock_deadline = begin+budget/8;
        for (int i = 1; i < 4; ++i) {
            ClockCompletion clock(graph, i*graph.limit/4);
            if (Clock::now() >= clock_deadline || !clock.build(clock_deadline, num, den, weight)) {
                break;
            }
            clocks.push_back(std::move(clock));
        }
        directions.reserve(cuts.size());
        const auto build_deadline = begin+budget/3;
        for (unsigned direction = 0; direction < cuts.size(); ++direction) {
            const int numerator = cuts[direction];
            directions.push_back({graph, nullptr, numerator});
            auto& current = directions.back();
            current.graph.positive_bound = 0;
            for (int v = 1; v < graph.n; ++v) {
                auto& score = current.graph.reward[v];
                score = 4 * score + weight * (
                    numerator * den * graph.stock[v] + (4 - numerator) * num * graph.people[v]);
                current.graph.positive_bound += std::max(Score(0), score);
            }
            Round round(graph.n);
            const auto now = Clock::now();
            const auto remaining_directions = static_cast<int>(cuts.size()-direction);
            const auto local_deadline = now+(build_deadline-now)/remaining_directions;
            for (int i = 0; i < 12; ++i) {
                auto suffix = std::make_unique<Completion>(current.graph, round);
                if (!suffix->build(local_deadline, 0)) break;
                const auto relaxed = suffix->walk(suffix->best_start);
                const auto bound = suffix->round.bound;
                if (!current.suffix || bound < current.suffix->round.bound) {
                    current.suffix = std::move(suffix);
                }
                const bool memory = add_memory(round, relaxed, 4);
                const bool rents = update_multipliers(round, current.graph, relaxed, bound/3, i);
                if (relaxed.empty() || (!memory && !rents)) break;
            }
            if (current.suffix) offer_relaxation(*current.suffix);
        }
    }

    struct Branch {
        Score upper;
        FlowState state;
        int vertex;
        int time;
    };

    static void sort_branches(std::vector<Branch>& branches) {
        std::sort(branches.begin(), branches.end(), [](const Branch& lhs, const Branch& rhs) {
            if (lhs.upper != rhs.upper) return lhs.upper > rhs.upper;
            return lhs.vertex < rhs.vertex;
        });
    }

    Score open_upper = neg;
    bool stopped = false;
    bool any_stopped = false;

    void walk(const Branch& branch) {
        if (branch.upper < target()) return;
        if (stopped || nodes >= root_limit || ((nodes & 63) == 0 && Clock::now() >= deadline)) {
            stopped = true;
            any_stopped = true;
            open_upper = std::max(open_upper, branch.upper);
            return;
        }
        const int v = branch.vertex;
        ++nodes;
        path.push_back(v);
        seen[v] = true;
        if (graph.customer[v] && value(branch.state) >= target()) {
            if (!collect) {
                store.offer(value(branch.state), path);
            } else if (route_limit < 0 || catalog.size() < static_cast<unsigned>(route_limit)) {
                catalog.push_back(path);
            } else {
                stopped = true;
                any_stopped = true;
            }
        }
        std::vector<Branch> children;
        if (!stopped) {
            for (int u = 1; u < graph.n; ++u) {
                const int remaining = branch.time - graph.cost[v][u];
                if (seen[u] || remaining < graph.return_time[u]) continue;
                auto state = append(branch.state, u);
                for (unsigned i = 0; i < directions.size(); ++i) {
                    if (directions[i].suffix) {
                        state.masks[i] = directions[i].suffix->next_mask(v, u, state.masks[i]);
                        state.paid[i] += directions[i].suffix->round.lambda[u];
                    }
                }
                const auto cap = upper(u, v, remaining, state);
                if (cap >= target()) children.push_back({cap, state, u, remaining});
            }
        }
        sort_branches(children);
        for (const auto& child : children) {
            if (collect && stopped) break;
            walk(child);
        }
        seen[v] = false;
        path.pop_back();
    }

    Score run() {
        std::vector<Branch> starts;
        for (int u = 1; u < graph.n; ++u) {
            const int remaining = graph.limit - graph.start_time[u];
            if (!graph.supplier[u] || remaining < graph.return_time[u]) continue;
            auto state = append({}, u);
            for (unsigned i = 0; i < directions.size(); ++i) {
                if (directions[i].suffix) state.paid[i] = directions[i].suffix->round.lambda[u];
            }
            const auto cap = upper(u, 0, remaining, state);
            if (cap >= target()) starts.push_back({cap, state, u, remaining});
        }
        sort_branches(starts);
        for (unsigned i = 0; i < starts.size(); ++i) {
            if (collect && stopped) break;
            stopped = false;
            root_limit = collect ? node_limit : nodes + (node_limit - nodes) / (starts.size() - i);
            walk(starts[i]);
        }
        return std::max(store.best, open_upper);
    }
};

struct ResourceRow {
    Score num, den, a, b, weight, bound;
};

void resources() {
    Score q_lo, q_hi, h_lo, h_hi, target;
    std::size_t count;
    std::cin >> q_lo >> q_hi >> h_lo >> h_hi >> target >> count;
    std::vector<ResourceRow> rows(count);
    for (auto& row : rows) {
        std::cin >> row.num >> row.den >> row.a >> row.b >> row.weight >> row.bound;
    }
    Score best = target, best_q = 0, best_h = 0;
    for (Score q = q_hi; q >= q_lo && q * h_hi > best; --q) {
        for (Score h = h_hi; h >= h_lo && q * h > best; --h) {
            Score cap = q * h;
            for (const auto& row : rows) {
                const Wide slack = static_cast<Wide>(row.bound)
                    - static_cast<Wide>(row.a) * q - static_cast<Wide>(row.b) * h;
                if (slack < 0) {
                    cap = 0;
                    break;
                }
                if (row.weight == 0) continue;
                const Wide ceiling = slack * std::max(static_cast<Wide>(h) * row.num,
                                                      static_cast<Wide>(q) * row.den);
                const Wide divisor = static_cast<Wide>(row.weight) * row.num * row.den;
                if (ceiling < divisor * cap) cap = static_cast<Score>(ceiling / divisor);
                if (cap <= best) break;
            }
            if (cap > best) {
                best = cap;
                best_q = q;
                best_h = h;
            }
        }
    }
    std::cout << "{\"bound\":" << best << ",\"q\":" << best_q
              << ",\"h\":" << best_h << "}\n";
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    char mode;
    if (!(std::cin >> mode)) return 1;
    if (mode == 'R') {
        resources();
        return 0;
    }
    std::int64_t milliseconds, nodes;
    int route_limit, count;
    Score threshold, num, den, weight;
    if (!(std::cin >> milliseconds >> nodes >> route_limit >> threshold >> num >> den >> weight
                   >> count)) return 1;
    std::vector<int> cuts(count);
    for (int& cut : cuts) std::cin >> cut;
    FlowSearch search(route_limit);
    search.collect = mode == 'C';
    search.num = num;
    search.den = den;
    search.weight = weight;
    search.threshold = threshold;
    search.node_limit = nodes;
    search.graph.read();
    search.deadline = Clock::now() + std::chrono::milliseconds(milliseconds);
    search.setup(cuts);
    const Score bound = search.run();
    if (!search.collect) {
        for (auto& route : search.store.candidates) search.catalog.push_back(std::move(route.core));
    }
    std::cout << "{\"bound\":" << bound << ",\"lower\":" << search.store.best
              << ",\"nodes\":" << search.nodes << ",\"complete\":"
              << ((!search.any_stopped || (!search.collect && bound == search.store.best)) ? "true" : "false")
              << ",\"cores\":";
    emit_vector(search.catalog);
    std::cout << ",\"neighborhoods\":";
    std::vector<std::vector<std::vector<int>>> neighborhoods;
    for (const auto& direction : search.directions) {
        neighborhoods.push_back(direction.suffix ? direction.suffix->round.neighborhoods
                                                 : std::vector<std::vector<int>>{});
    }
    emit_vector(neighborhoods);
    std::cout << ",\"multipliers\":";
    std::vector<std::vector<Score>> multipliers;
    for (const auto& direction : search.directions) {
        multipliers.push_back(direction.suffix ? direction.suffix->round.lambda : std::vector<Score>{});
    }
    emit_vector(multipliers);
    std::cout << ",\"clock_cuts\":";
    std::vector<int> clock_cuts;
    for (const auto& table : search.clocks) clock_cuts.push_back(table.cutoff);
    emit_vector(clock_cuts);
    std::cout << "}\n";
}
