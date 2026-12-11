// Elementary closed tours on the original arcs. Integer suffix inequalities
// allow repeated stops in the upper bound only. The leaf score uses exact cuts.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <queue>
#include <string_view>
#include <vector>

using Score = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr Score unreachable = -(Score{1} << 61);

struct Value {
    Score source = unreachable;
    Score sink = unreachable;

    Score cap(Score a, Score b) const {
        return std::min(a + source, b + sink);
    }
};

struct Arc {
    int to;
    int time;
    bool required;
    Score wage;
};

struct Move {
    int arc;
    int state;
};

struct Label {
    int u = 0;
    int time;
    int mask = 0;
    bool pending;
    Score wage = 0;
    Score delivered = 0;
    Score load = 0;
};

struct Route {
    Score score;
    std::vector<int> path;

    bool operator<(const Route& rhs) const { return score > rhs.score; }
};

class Search {
    int n, horizon;
    int required_from, required_to;
    std::size_t catalog_size;
    Score capacity;
    Score best = 0;
    Score seed_best, cutoff, witness_score;
    std::vector<Score> cutoffs;
    std::vector<int> cutoff_path;
    int states = 0;
    int width = 0;
    int phases;
    Clock::time_point deadline;
    std::vector<Score> supply, demand;
    std::vector<std::vector<Arc>> graph;
    std::vector<int> return_time, home, starts;
    std::vector<Score> return_wage;
    std::vector<bool> return_required, seen;
    std::vector<std::vector<std::pair<std::array<int, 2>, Score>>> charges;
    std::vector<std::vector<int>> remembers;
    std::vector<std::vector<Move>> moves;
    std::vector<Value> table;
    std::vector<int> path, best_path;
    std::vector<std::vector<std::pair<Score, Label>>> candidates;
    std::priority_queue<Route> catalog;
    std::int64_t nodes = 0;
    std::int64_t bound_pruned = 0;

    bool required(int u, int v) const {
        return v == required_to && (u == required_from || required_from == -2);
    }

    bool return_allowed(int u, bool pending, int time) const {
        return return_time[u] <= time && (!pending || return_required[u]);
    }

    int next_state(int u, int v, int mask) const {
        int state = remembers[v][u];
        for (; mask; mask &= mask - 1) {
            int bit = __builtin_ctz(static_cast<unsigned>(mask));
            state |= remembers[v][neighborhoods[u][bit]];
        }
        return state;
    }

    const Value& suffix(int time, int state, bool pending) const {
        return table[(std::size_t(time) * states + state) * phases + int(pending)];
    }

    bool build_table(int& built_layers) {
        moves.resize(states);
        for (int u = 1; u < n; ++u) {
            if (Clock::now() >= deadline) return false;
            for (int mask = 0; mask < (1 << neighborhoods[u].size()); ++mask) {
                auto& row = moves[starts[u] + mask];
                for (int j = 0; j < int(graph[u].size()); ++j) {
                    const Arc& edge = graph[u][j];
                    if (mask & remembers[u][edge.to]) continue;
                    row.push_back({j, starts[edge.to] + next_state(u, edge.to, mask)});
                }
            }
        }
        const std::size_t cells = (std::size_t(horizon) + 1) * states * phases;
        if (cells > 24'000'000 || Clock::now() >= deadline) return false;
        table.resize(cells);
        for (int time = 0; time <= horizon; ++time) {
            if (Clock::now() >= deadline) return false;
            auto* layer = table.data() + std::size_t(time) * states * phases;
            for (int u = 1; u < n; ++u) {
                if (time < home[u]) continue;
                for (int mask = 0; mask < (1 << neighborhoods[u].size()); ++mask) {
                    int state = starts[u] + mask;
                    Value* entry = layer + state * phases;
                    for (int pending = 0; pending < phases; ++pending) {
                        if (return_allowed(u, pending, time)) {
                            entry[pending] = {return_wage[u], return_wage[u]};
                        }
                    }
                    for (const Move& move : moves[state]) {
                        const Arc& edge = graph[u][move.arc];
                        if (edge.time > time - home[edge.to]) continue;
                        for (int pending = 0; pending < phases; ++pending) {
                            const Value& tail = suffix(time - edge.time, move.state, pending && !edge.required);
                            if (tail.source == unreachable) continue;
                            const Score a = tail.source + demand[edge.to];
                            const Score b = tail.sink + supply[edge.to];
                            const Score value = edge.wage;
                            auto& cell = entry[pending];
                            cell.source = std::max(cell.source, value + std::min(a, b + capacity));
                            cell.sink = std::max(cell.sink, value + std::min(a, b));
                        }
                    }
                }
            }
            ++built_layers;
        }
        return true;
    }

    Label extend(const Label& parent, const Arc& edge) const {
        const int v = edge.to;
        const Score carried = std::min(capacity, parent.load + supply[v]);
        const Score dropped = std::min(carried, demand[v]);
        return {v, parent.time - edge.time, next_state(parent.u, v, parent.mask),
                parent.pending && !edge.required, parent.wage + edge.wage,
                parent.delivered + dropped, carried - dropped};
    }

    Score entering_fee(int v) const {
        Score result = 0;
        for (const auto& [others, fee] : charges[v]) {
            if (seen[others[0]] != seen[others[1]]) result += fee;
        }
        return result;
    }

    Score upper(const Label& label) const {
        const Value& tail = suffix(label.time, starts[label.u] + label.mask, label.pending);
        if (tail.source == unreachable) return unreachable;
        return label.wage + tail.cap(label.delivered, label.delivered + label.load);
    }

    void offer(Score score, const std::vector<int>& route) {
        if (score > best) {
            best = score;
            best_path = route;
        }
        if (score >= cutoff) {
            witness_score = score;
            cutoff_path = route;
        }
        if (catalog_size && (catalog.size() < catalog_size || score > catalog.top().score)) {
            if (catalog.size() == catalog_size) catalog.pop();
            catalog.push({score, route});
        }
    }

    Score explore(const Label& label, Score cap, int depth) {
        if (cap <= best) return unreachable;
        if ((nodes & 127) == 0 && Clock::now() >= deadline) return cap;
        ++nodes;
        const int u = label.u;
        seen[u] = true;
        path.push_back(u);
        if (return_allowed(u, label.pending, label.time)) {
            offer(label.wage + return_wage[u] + label.delivered, path);
            if (!cutoff_path.empty()) {
                path.pop_back();
                seen[u] = false;
                return cap;
            }
        }
        auto& next = candidates[depth];
        next.clear();
        for (const Arc& edge : graph[u]) {
            if (seen[edge.to] || edge.time > label.time) continue;
            Label child = extend(label, edge);
            child.wage -= entering_fee(edge.to);
            Score child_cap = upper(child);
            if (child_cap > best) {
                next.emplace_back(child_cap, child);
            } else {
                ++bound_pruned;
            }
        }
        std::sort(next.begin(), next.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first > rhs.first;
        });
        Score frontier = unreachable;
        for (std::size_t j = 0; j < next.size(); ++j) {
            const auto& [child_cap, child] = next[j];
            if (child_cap <= best) break;
            Score deferred = explore(child, child_cap, depth + 1);
            if (deferred != unreachable) {
                frontier = deferred;
                if (j + 1 < next.size()) frontier = std::max(frontier, next[j + 1].first);
                break;
            }
        }
        path.pop_back();
        seen[u] = false;
        return frontier;
    }

    static void print_path(const std::vector<int>& result) {
        std::cout << '[';
        for (std::size_t i = 0; i < result.size(); ++i) {
            if (i) std::cout << ',';
            std::cout << result[i];
        }
        std::cout << ']';
    }

public:
    std::vector<std::vector<int>> neighborhoods;

    bool read() {
        int milliseconds;
        if (!(std::cin >> n >> horizon >> capacity >> required_from >> required_to >> milliseconds
                       >> catalog_size >> seed_best)) return false;
        deadline = Clock::now() + std::chrono::milliseconds(milliseconds);
        int count;
        std::cin >> count;
        cutoffs.resize(n);
        for (auto& value : cutoffs) std::cin >> value;
        charges.resize(n);
        for (int i = 0; i < count; ++i) {
            int a, b, c;
            Score fee;
            std::cin >> a >> b >> c >> fee;
            charges[a].push_back({{b, c}, fee});
            charges[b].push_back({{a, c}, fee});
            charges[c].push_back({{a, b}, fee});
        }
        phases = required_to >= 0 ? 2 : 1;
        supply.resize(n);
        demand.resize(n);
        starts.assign(n, 0);
        remembers.assign(n, std::vector<int>(n));
        neighborhoods.resize(n);
        for (int u = 0; u < n; ++u) {
            std::cin >> supply[u] >> demand[u] >> width;
            neighborhoods[u].resize(width);
            for (int bit = 0; bit < width; ++bit) {
                int& v = neighborhoods[u][bit];
                std::cin >> v;
                remembers[u][v] = 1 << bit;
            }
            if (u) {
                starts[u] = states;
                states += 1 << width;
            }
        }
        graph.resize(n);
        return_time.assign(n, horizon + 1);
        return_wage.resize(n);
        return_required.resize(n);
        for (int u = 0; u < n; ++u) {
            for (int v = 0; v < n; ++v) {
                int time;
                Score wage;
                std::cin >> time >> wage;
                if (time > horizon || u == v) continue;
                if (v) {
                    graph[u].push_back({v, time, required(u, v), wage});
                } else {
                    return_time[u] = time;
                    return_wage[u] = wage;
                    return_required[u] = required(u, v);
                }
            }
        }
        home = return_time;
        home[0] = 0;
        for (int step = 0; step < n - 1; ++step) {
            bool changed = false;
            for (int u = 1; u < n; ++u) {
                for (const auto& arc : graph[u]) {
                    if (home[arc.to] <= horizon - arc.time && arc.time + home[arc.to] < home[u]) {
                        home[u] = arc.time + home[arc.to];
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
        seen.assign(n, false);
        candidates.resize(n);
        for (auto& row : candidates) row.reserve(n);
        return bool(std::cin);
    }

    void run() {
        const auto started = Clock::now();
        auto seconds = [](auto span) { return std::chrono::duration<double>(span).count(); };
        int built_layers = 0;
        if (!build_table(built_layers)) {
            std::cout << "{\"table_complete\":false,\"built_layers\":" << built_layers
                      << ",\"build_seconds\":" << seconds(Clock::now() - started) << "}\n";
            return;
        }
        const auto built = Clock::now();
        Label root{0, horizon, 0, phases == 2, 0, 0, 0};
        best = phases == 2 ? seed_best : std::max(Score{0}, seed_best);
        Score root_cap = best;
        Score frontier = unreachable;
        std::vector<std::pair<Score, Label>> first;
        std::vector<Score> first_cap(n);
        for (const Arc& edge : graph[0]) {
            Label child = extend(root, edge);
            const Score cap = upper(child);
            root_cap = std::max(root_cap, cap);
            first_cap[child.u] = std::max(Score{0}, cap);
            first.emplace_back(cap, child);
        }
        std::sort(first.begin(), first.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first > rhs.first;
        });
        for (std::size_t j = 0; j < first.size(); ++j) {
            const auto& [cap, child] = first[j];
            if (cap <= best) break;
            cutoff = cutoffs[child.u];
            frontier = explore(child, cap, 1);
            if (frontier != unreachable) {
                if (j + 1 < first.size()) frontier = std::max(frontier, first[j + 1].first);
                break;
            }
        }
        if (!cutoff_path.empty()) {
            std::cout << "{\"cutoff_hit\":true,\"best\":" << witness_score
                      << ",\"build_seconds\":" << seconds(built - started) << ",\"path\":";
            print_path(cutoff_path);
            std::cout << "}\n";
            return;
        }
        std::cout << "{\"table_complete\":true,\"exhausted\":" << (frontier <= best ? "true" : "false")
                  << ",\"root_bound\":" << root_cap << ",\"bound\":" << std::max(frontier, best)
                  << ",\"best\":" << best << ",\"states\":" << table.size() << ",\"nodes\":" << nodes
                  << ",\"pruned\":" << bound_pruned << ",\"build_seconds\":" << seconds(built - started)
                  << ",\"search_seconds\":" << seconds(Clock::now() - built) << ",\"path\":";
        print_path(best_path);
        std::cout << ",\"columns\":[";
        bool empty = true;
        while (!catalog.empty()) {
            if (!empty) std::cout << ',';
            empty = false;
            print_path(catalog.top().path);
            catalog.pop();
        }
        std::cout << "],\"first_caps\":[";
        for (int u = 0; u < n; ++u) {
            if (u) std::cout << ',';
            std::cout << first_cap[u];
        }
        std::cout << "]}\n";
    }
};

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const bool serve = argc == 2 && std::string_view(argv[1]) == "--serve";
    do {
        Search job;
        if (!job.read()) break;
        job.run();
        std::cout << std::flush;
    } while (serve);
}
