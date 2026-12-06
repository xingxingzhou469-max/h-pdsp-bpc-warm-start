#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Score = std::int64_t;
using Wide = __int128_t;
using UnsignedWide = __uint128_t;
using Clock = std::chrono::steady_clock;
constexpr Score neg = std::numeric_limits<Score>::lowest() / 4;
constexpr int no_next = -1;
constexpr int finish = 0;

struct DoubleWide {
    UnsignedWide high;
    UnsignedWide low;
};

DoubleWide multiply_wide(UnsignedWide a, UnsignedWide b) {
    const auto a_low = static_cast<std::uint64_t>(a);
    const auto b_low = static_cast<std::uint64_t>(b);
    const auto a_high = a >> 64;
    const auto b_high = b >> 64;
    const auto bottom = static_cast<UnsignedWide>(a_low) * b_low;
    const auto cross = a_high * b_low + (bottom >> 64);
    const auto upper_low = static_cast<UnsignedWide>(a_low) * b_high
        + static_cast<std::uint64_t>(cross);
    return {
        a_high * b_high + (cross >> 64) + (upper_low >> 64),
        (upper_low << 64) | static_cast<std::uint64_t>(bottom),
    };
}

Score sqrt_floor(Wide square) {
    auto root = static_cast<Score>(std::sqrt(static_cast<long double>(square)));
    while (static_cast<Wide>(root + 1) * (root + 1) <= square) ++root;
    while (static_cast<Wide>(root) * root > square) --root;
    return root;
}

struct Sector {
    std::uint64_t cosine_num = 1;
    std::uint64_t cosine_den = 1;
    std::uint64_t sine_num = 1;
    std::uint64_t sine_den = 1;

    void read() {
        std::uint64_t z0, d0, z1, d1;
        std::cin >> z0 >> d0 >> z1 >> d1;
        cosine_num = d0 * d0 - z0 * z0;
        cosine_den = d0 * d0 + z0 * z0;
        sine_num = 2 * z1 * d1;
        sine_den = d1 * d1 + z1 * z1;
    }

    Score wage(Wide square, Score projection) const {
        const Score length_floor = sqrt_floor(square);
        const Score norm = length_floor + (static_cast<Wide>(length_floor) * length_floor < square);
        if (cosine_num == cosine_den && sine_num == sine_den) return norm;
        const Wide perpendicular = square - static_cast<Wide>(projection) * projection;
        if (perpendicular < 0) throw std::logic_error("sector projection exceeds its norm");
        const Score root = sqrt_floor(perpendicular);
        const Wide root_square = static_cast<Wide>(root) * root;
        const auto tail = static_cast<UnsignedWide>(perpendicular - root_square);
        const UnsignedWide den = static_cast<UnsignedWide>(cosine_den) * sine_den;
        const UnsignedWide offset = static_cast<UnsignedWide>(cosine_num) * sine_den * projection;
        const UnsignedWide radical = static_cast<UnsignedWide>(sine_num) * cosine_den;

        // Rounding sqrt up can change the final ceiling by at most one.
        const auto numerator = offset + radical * (root + (tail != 0));
        const Score rounded = static_cast<Score>((numerator + den - 1) / den);
        const Score upper = std::min(norm, rounded);
        if (upper == 0 || radical == 0 || tail == 0) return upper;
        const auto below = den * (upper - 1);
        if (below < offset) return upper;
        const auto quotient = (below - offset) / radical;
        const auto unsigned_root = static_cast<UnsignedWide>(root);
        if (quotient != unsigned_root) return upper - (quotient > unsigned_root);

        // Compare sqrt(root^2 + tail) with root + remainder/radical.
        const auto remainder = below - offset - quotient * radical;
        const auto lhs = tail * radical;
        const auto rhs = 2 * static_cast<UnsignedWide>(root) * remainder;
        if (lhs <= rhs) return upper - 1;
        const auto difference = lhs - rhs;
        if (difference > remainder) return upper;
        if (radical <= std::numeric_limits<std::uint64_t>::max()) {
            return upper - (difference * radical <= remainder * remainder);
        }
        const auto left = multiply_wide(difference, radical);
        const auto right = multiply_wide(remainder, remainder);
        const bool covered = left.high < right.high
            || (left.high == right.high && left.low <= right.low);
        return upper - covered;
    }
};

template <typename T>
void emit_vector(const std::vector<T>& values);

template <typename T>
void emit_value(const T& value) {
    std::cout << value;
}

template <typename T>
void emit_value(const std::vector<T>& values) {
    emit_vector(values);
}

template <typename T>
void emit_vector(const std::vector<T>& values) {
    std::cout << '[';
    for (unsigned i = 0; i < values.size(); ++i) {
        if (i != 0) std::cout << ',';
        emit_value(values[i]);
    }
    std::cout << ']';
}

struct Graph {
    int n = 0;
    int limit = 0;
    Score positive_bound = 0;
    std::vector<int> start_time;
    std::vector<int> return_time;
    std::vector<bool> supplier;
    std::vector<bool> customer;
    std::vector<Score> stock;
    std::vector<Score> people;
    std::vector<Score> reward;
    std::vector<std::vector<int>> cost;
    bool positive_core_costs = true;
    char metric = 'L';
    Sector sector;

    void read() {
        std::cin >> n >> limit;
        start_time.resize(n);
        return_time.resize(n);
        supplier.resize(n);
        customer.resize(n);
        stock.resize(n);
        people.resize(n);
        reward.resize(n);
        cost.assign(n, std::vector<int>(n));
        for (int u = 0; u < n; ++u) {
            std::cin >> start_time[u] >> return_time[u] >> stock[u] >> people[u] >> reward[u];
            supplier[u] = stock[u] != 0;
            customer[u] = people[u] != 0;
            if (u != 0) positive_bound += std::max(Score(0), reward[u]);
        }
        for (int u = 0; u < n; ++u) {
            for (int v = 0; v < n; ++v) {
                std::cin >> cost[u][v];
                if (u != 0 && v != 0 && u != v && cost[u][v] == 0) {
                    positive_core_costs = false;
                }
            }
        }
    }
};

struct Block {
    Score stock;
    Score people;
};

Score price_core(const Graph& graph, const std::vector<int>& core, Score linear_net,
                 std::vector<Block>& blocks) {
    if (graph.metric == 'L') return linear_net;
    blocks.clear();
    Score pending = 0;
    Score gross = 0;
    for (int u : core) {
        pending += graph.stock[u];
        const Score people = graph.people[u];
        gross += graph.stock[u] + people;
        if (people == 0) continue;
        Block next{pending, people};
        pending = 0;
        while (!blocks.empty()
               && static_cast<Wide>(blocks.back().stock) * next.people
                    >= static_cast<Wide>(next.stock) * blocks.back().people) {
            next.stock += blocks.back().stock;
            next.people += blocks.back().people;
            blocks.pop_back();
        }
        blocks.push_back(next);
    }
    Score higher = 0;
    Score projection = 0;
    Wide energy = 0;
    for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
        energy += static_cast<Wide>(block->stock) * (block->people + 2 * higher);
        higher += block->people;
        projection += 2 * std::min(block->stock, block->people);
    }
    const Wide square = 4 * energy;
    if (graph.metric == 'S') return linear_net - gross + graph.sector.wage(square, projection);
    const Score root = sqrt_floor(square);
    const Score wage = root + (static_cast<Wide>(root) * root < square);
    return linear_net - gross + wage;
}

struct Round {
    std::vector<Score> lambda;
    std::vector<std::vector<int>> neighborhoods;
    Score bound = 0;
    std::vector<std::vector<int>> relaxed_walks;

    explicit Round(int n) : lambda(n, 0), neighborhoods(n) {}

    void read() {
        for (Score& entry : lambda) std::cin >> entry;
        for (auto& neighborhood : neighborhoods) {
            unsigned count;
            std::cin >> count;
            neighborhood.resize(count);
            for (int& u : neighborhood) std::cin >> u;
        }
    }

    void emit() const {
        std::cout << "{\"lambda\":";
        emit_vector(lambda);
        std::cout << ",\"neighborhoods\":";
        emit_vector(neighborhoods);
        std::cout << ",\"bound\":" << bound << ",\"relaxed_walks\":";
        emit_vector(relaxed_walks);
        std::cout << '}';
    }
};

void emit_value(const Round& round) {
    round.emit();
}

struct Best {
    Score first = neg;
    Score second = neg;
    int first_destination = no_next;
    int second_destination = no_next;

    void add(Score value, int destination) {
        if (value > first) {
            second = first;
            second_destination = first_destination;
            first = value;
            first_destination = destination;
        } else if (value > second) {
            second = value;
            second_destination = destination;
        }
    }

    Score value(int predecessor) const {
        return first_destination == predecessor && predecessor != finish ? second : first;
    }

    int destination(int predecessor) const {
        return first_destination == predecessor && predecessor != finish
            ? second_destination : first_destination;
    }
};

struct Move {
    int destination;
    int target_state;
    int cost;
    Score reward;
};

class Completion {
public:
    const Graph& graph;
    Round round;
    std::vector<Score> root_values;
    Score lambda_sum = 0;
    int best_start = no_next;

    Completion(const Graph& graph, const Round& specification)
        : graph(graph), round(specification), root_values(graph.n, neg),
          starts(graph.n, 0), neighborhood_bits(graph.n, std::vector<int>(graph.n, 0)) {
        for (int u = 1; u < graph.n; ++u) {
            starts[u] = state_count;
            const auto& neighborhood = round.neighborhoods[u];
            state_count += 1 << neighborhood.size();
            for (unsigned i = 0; i < neighborhood.size(); ++i) {
                neighborhood_bits[u][neighborhood[i]] = 1 << i;
            }
            lambda_sum += round.lambda[u];
        }
    }

    bool build(Clock::time_point deadline, int relaxed_walk_limit) {
        if (!graph.positive_core_costs) return false;
        if (state_count == 0) return true;
        constexpr std::size_t max_entries = 5'000'000;
        if (static_cast<std::size_t>(graph.limit) + 1 > max_entries / state_count) return false;
        std::vector<std::vector<Move>> transitions(state_count);
        for (int u = 1; u < graph.n; ++u) {
            const int masks = 1 << round.neighborhoods[u].size();
            for (int mask = 0; mask < masks; ++mask) {
                if (Clock::now() >= deadline) return false;
                auto& row = transitions[starts[u] + mask];
                for (int v = 1; v < graph.n; ++v) {
                    if (v == u || (mask & neighborhood_bits[u][v])) continue;
                    const int cost = graph.cost[u][v];
                    if (cost > graph.limit - graph.return_time[v]) continue;
                    row.push_back({v, starts[v] + next_mask(u, v, mask), cost,
                                   graph.reward[v] - round.lambda[v]});
                }
            }
        }
        table.resize((static_cast<std::size_t>(graph.limit) + 1) * state_count);
        for (int remaining = 0; remaining <= graph.limit; ++remaining) {
            if (Clock::now() >= deadline) return false;
            Best* layer = table.data() + static_cast<std::size_t>(remaining) * state_count;
            for (int u = 1; u < graph.n; ++u) {
                if (remaining < graph.return_time[u]) continue;
                const int masks = 1 << round.neighborhoods[u].size();
                for (int mask = 0; mask < masks; ++mask) {
                    const int state = starts[u] + mask;
                    Best& cell = layer[state];
                    if (graph.customer[u]) cell.add(0, finish);
                    for (const auto& move : transitions[state]) {
                        if (move.cost > remaining) continue;
                        const Best& child = layer[
                            move.target_state - static_cast<std::ptrdiff_t>(move.cost) * state_count];
                        const Score continuation = child.value(u);
                        if (continuation != neg) cell.add(move.reward + continuation, move.destination);
                    }
                }
            }
        }
        Score best_value = neg;
        for (int u = 1; u < graph.n; ++u) {
            if (!graph.supplier[u] || graph.start_time[u] > graph.limit) continue;
            const Score tail = value(graph.limit - graph.start_time[u], u, 0, finish);
            if (tail == neg) continue;
            root_values[u] = graph.reward[u] - round.lambda[u] + tail;
            if (root_values[u] > best_value) {
                best_value = root_values[u];
                best_start = u;
            }
        }
        if (best_value != neg) round.bound = std::max(Score(0), best_value + lambda_sum);
        std::vector<int> starts_with_tail;
        for (int u = 1; u < graph.n; ++u) {
            if (root_values[u] != neg) starts_with_tail.push_back(u);
        }
        std::stable_sort(starts_with_tail.begin(), starts_with_tail.end(), [&](int a, int b) {
            return root_values[a] > root_values[b];
        });
        const auto count = relaxed_walk_limit < 0 ? starts_with_tail.size()
            : std::min(static_cast<std::size_t>(relaxed_walk_limit), starts_with_tail.size());
        for (unsigned i = 0; i < count; ++i) {
            round.relaxed_walks.push_back(walk(starts_with_tail[i]));
        }
        return true;
    }

    int next_mask(int u, int v, int mask) const {
        int inherited = neighborhood_bits[v][u];
        const auto& neighborhood = round.neighborhoods[u];
        for (unsigned i = 0; i < neighborhood.size(); ++i) {
            if (mask & (1 << i)) inherited |= neighborhood_bits[v][neighborhood[i]];
        }
        return inherited;
    }

    Score value(int remaining, int u, int mask, int previous) const {
        return at(remaining, u, mask).value(previous);
    }

    std::vector<int> walk(int start) const {
        if (start <= 0 || root_values[start] == neg) return {};
        std::vector<int> result{start};
        int remaining = graph.limit - graph.start_time[start];
        int u = start, mask = 0, previous = finish;
        for (;;) {
            const int v = at(remaining, u, mask).destination(previous);
            if (v <= 0) return result;
            result.push_back(v);
            mask = next_mask(u, v, mask);
            remaining -= graph.cost[u][v];
            previous = u;
            u = v;
        }
    }

private:
    int state_count = 0;
    std::vector<int> starts;
    std::vector<std::vector<int>> neighborhood_bits;
    std::vector<Best> table;

    const Best& at(int remaining, int u, int mask) const {
        return table[static_cast<std::size_t>(remaining) * state_count + starts[u] + mask];
    }
};

struct Candidate {
    Score score;
    std::vector<int> core;
};

class RouteStore {
public:
    Score best = 0;
    std::vector<Candidate> candidates;

    explicit RouteStore(int limit) : limit(limit) {}

    void offer(Score score, const std::vector<int>& core) {
        if (score > best) best = score;
        if (limit == 0) return;
        if (candidates.size() >= static_cast<unsigned>(limit)
            && score < candidates.back().score) return;
        if (std::any_of(candidates.begin(), candidates.end(), [&](const Candidate& item) {
            return item.core == core;
        })) return;
        const Candidate candidate{score, core};
        const auto before = std::lower_bound(candidates.begin(), candidates.end(), candidate,
            [](const Candidate& lhs, const Candidate& rhs) {
                if (lhs.score != rhs.score) return lhs.score > rhs.score;
                return lhs.core < rhs.core;
            });
        candidates.insert(before, candidate);
        if (candidates.size() > static_cast<unsigned>(limit)) candidates.pop_back();
    }

    void offer_walk(const Graph& graph, const std::vector<int>& walk) {
        std::vector<int> simple;
        std::vector<int> position(graph.n, -1);
        for (int v : walk) {
            if (position[v] >= 0) {
                while (simple.back() != v) {
                    position[simple.back()] = -1;
                    simple.pop_back();
                }
            } else {
                position[v] = static_cast<int>(simple.size());
                simple.push_back(v);
            }
        }
        if (simple.empty()) return;
        Score score = 0;
        int time = graph.start_time[simple.front()];
        std::vector<int> prefix;
        for (int v : simple) {
            if (!prefix.empty()) time += graph.cost[prefix.back()][v];
            prefix.push_back(v);
            score += graph.reward[v];
            if (graph.customer[v] && time + graph.return_time[v] <= graph.limit) {
                offer(price_core(graph, prefix, score, blocks), prefix);
            }
        }
    }

    void improve_seeds(const Graph& graph, Clock::time_point deadline) {
        std::vector<Candidate> seeds;
        for (unsigned k = 0; k < std::min(std::size_t(6), candidates.size()); ++k) {
            seeds.push_back(candidates[k]);
        }
        for (auto& seed : seeds) {
            auto& core = seed.core;
            std::vector<bool> used(graph.n, false);
            int time = graph.start_time[core.front()] + graph.return_time[core.back()];
            Score linear_net = 0;
            for (unsigned i = 0; i < core.size(); ++i) {
                used[core[i]] = true;
                linear_net += graph.reward[core[i]];
                if (i != 0) time += graph.cost[core[i - 1]][core[i]];
            }
            while (Clock::now() < deadline) {
                Score best_gain = 0;
                long double best_priority = -1;
                int best_cost = 0;
                int best_vertex = no_next;
                unsigned best_index = 0;
                for (int v = 1; v < graph.n; ++v) {
                    if (used[v] || graph.reward[v] < 0) continue;
                    const Score gain = graph.reward[v];
                    for (unsigned i = 0; i <= core.size(); ++i) {
                        int extra;
                        if (i == 0) {
                            if (!graph.supplier[v]) continue;
                            extra = graph.start_time[v] + graph.cost[v][core.front()]
                                - graph.start_time[core.front()];
                        } else if (i == core.size()) {
                            if (!graph.customer[v]) continue;
                            extra = graph.cost[core.back()][v] + graph.return_time[v]
                                - graph.return_time[core.back()];
                        } else {
                            extra = graph.cost[core[i - 1]][v] + graph.cost[v][core[i]]
                                - graph.cost[core[i - 1]][core[i]];
                        }
                        if (time + extra > graph.limit || (gain == 0 && extra >= 0)) continue;
                        const auto priority = static_cast<long double>(gain) / std::max(1, extra);
                        if (priority > best_priority
                            || (priority == best_priority && extra < best_cost)) {
                            best_priority = priority;
                            best_gain = gain;
                            best_vertex = v;
                            best_cost = extra;
                            best_index = i;
                        }
                    }
                }
                if (best_vertex == no_next) break;
                core.insert(core.begin() + best_index, best_vertex);
                used[best_vertex] = true;
                time += best_cost;
                linear_net += best_gain;
                if (graph.metric != 'L') offer(price_core(graph, core, linear_net, blocks), core);
            }
            if (graph.metric == 'L') offer(linear_net, core);
        }
    }

private:
    int limit;
    std::vector<Block> blocks;
};

class ElementarySearch {
public:
    std::vector<std::vector<int>> catalog;
    std::int64_t nodes = 0;
    Score pending_bound = 0;

    ElementarySearch(const Graph& graph, const Completion* suffix, Clock::time_point deadline,
                     std::int64_t node_limit, int route_limit, Score threshold, RouteStore* store)
        : graph(graph), suffix(suffix), deadline(deadline), node_limit(node_limit),
          route_limit(route_limit), threshold(threshold), store(store),
          seen(graph.n, false), ordered_arcs(graph.n) {
        for (int u = 0; u < graph.n; ++u) {
            for (int v = 1; v < graph.n; ++v) {
                if (v != u && graph.cost[u][v] <= graph.limit - graph.return_time[v]) {
                    ordered_arcs[u].push_back(v);
                }
            }
            std::stable_sort(ordered_arcs[u].begin(), ordered_arcs[u].end(), [&](int a, int b) {
                return graph.reward[a] > graph.reward[b];
            });
        }
    }

    bool run() {
        const Score lambda_sum = suffix ? suffix->lambda_sum : 0;
        std::vector<int> roots;
        for (int u = 1; u < graph.n; ++u) {
            if (graph.supplier[u] && graph.start_time[u] <= graph.limit - graph.return_time[u]) {
                roots.push_back(u);
            }
        }
        if (suffix) {
            std::stable_sort(roots.begin(), roots.end(), [&](int a, int b) {
                return suffix->root_values[a] > suffix->root_values[b];
            });
        } else {
            std::stable_sort(roots.begin(), roots.end(), [&](int a, int b) {
                return graph.reward[a] > graph.reward[b];
            });
        }
        bool exhausted = true;
        for (int u : roots) {
            const auto time = graph.limit - graph.start_time[u];
            const auto unused_reward = graph.positive_bound - std::max(Score(0), graph.reward[u]);
            const auto unused_lambda = lambda_sum - (suffix ? suffix->round.lambda[u] : 0);
            if (exhausted) {
                exhausted = visit(u, finish, time, 0, graph.reward[u], unused_reward, unused_lambda);
            } else if (store) {
                pending_bound = std::max(
                    pending_bound, upper(u, finish, time, 0, graph.reward[u], unused_reward, unused_lambda));
            }
        }
        return exhausted;
    }

private:
    const Graph& graph;
    const Completion* suffix;
    Clock::time_point deadline;
    std::int64_t node_limit;
    int route_limit;
    Score threshold;
    RouteStore* store;
    std::vector<bool> seen;
    std::vector<int> core;
    std::vector<std::vector<int>> ordered_arcs;
    std::vector<Block> blocks;

    Score target() const {
        return store ? store->best + 1 : threshold;
    }

    Score upper(int u, int predecessor, int remaining, int mask, Score score,
                Score remaining_positive, Score remaining_lambda) const {
        Score result = score + remaining_positive;
        if (suffix) {
            const Score tail = suffix->value(remaining, u, mask, predecessor);
            if (tail == neg) return neg;
            result = std::min(result, score + tail + remaining_lambda);
        }
        return result;
    }

    bool visit(int u, int predecessor, int remaining, int mask, Score score,
               Score remaining_positive, Score remaining_lambda) {
        const auto node_bound = upper(u, predecessor, remaining, mask, score,
                                      remaining_positive, remaining_lambda);
        if (node_bound < target()) return true;
        if (nodes >= node_limit || ((nodes & 63) == 0 && Clock::now() >= deadline)) {
            pending_bound = std::max(pending_bound, node_bound);
            return false;
        }
        ++nodes;
        seen[u] = true;
        core.push_back(u);
        bool exhausted = true;
        if (graph.customer[u] && graph.return_time[u] <= remaining && score >= target()) {
            const Score route_net = price_core(graph, core, score, blocks);
            if (route_net >= target()) {
                if (store) {
                    store->offer(route_net, core);
                } else {
                    if (route_limit >= 0 && catalog.size() >= static_cast<unsigned>(route_limit)) {
                        exhausted = false;
                    } else {
                        catalog.push_back(core);
                    }
                }
            }
        }
        for (int v : ordered_arcs[u]) {
            if (!exhausted && !store) break;
            const int next_remaining = remaining - graph.cost[u][v];
            if (seen[v] || next_remaining < graph.return_time[v]) continue;
            const int next_mask = suffix ? suffix->next_mask(u, v, mask) : 0;
            const auto next_score = score + graph.reward[v];
            const auto unused_reward = remaining_positive - std::max(Score(0), graph.reward[v]);
            const auto unused_lambda = remaining_lambda - (suffix ? suffix->round.lambda[v] : 0);
            if (exhausted) {
                exhausted = visit(v, u, next_remaining, next_mask, next_score, unused_reward, unused_lambda);
            } else {
                pending_bound = std::max(pending_bound, upper(
                    v, u, next_remaining, next_mask, next_score, unused_reward, unused_lambda));
            }
        }
        core.pop_back();
        seen[u] = false;
        return exhausted;
    }
};

bool add_memory(Round& spec, const std::vector<int>& walk, unsigned width) {
    bool changed = false;
    for (unsigned end = 3; end < walk.size(); ++end) {
        const int repeated = walk[end];
        for (int start = static_cast<int>(end) - 3; start >= 0; --start) {
            if (walk[start] != repeated) continue;
            if (end - start > width + 2) break;
            bool has_space = true;
            for (unsigned i = start + 1; i < end; ++i) {
                const auto& row = spec.neighborhoods[walk[i]];
                if (row.size() >= width && std::find(row.begin(), row.end(), repeated) == row.end()) {
                    has_space = false;
                    break;
                }
            }
            if (!has_space) break;
            for (unsigned i = start + 1; i < end; ++i) {
                auto& row = spec.neighborhoods[walk[i]];
                if (std::find(row.begin(), row.end(), repeated) == row.end()) {
                    row.push_back(repeated);
                    changed = true;
                }
            }
            break;
        }
    }
    return changed;
}

bool update_multipliers(Round& spec, const Graph& graph, const std::vector<int>& walk,
                        Score gap, int iteration) {
    std::vector<int> counts(graph.n, 0);
    for (int v : walk) ++counts[v];
    Score length_squared = 0;
    for (int u = 1; u < graph.n; ++u) {
        const Score direction = counts[u] - 1;
        if (direction > 0 || spec.lambda[u] > 0) length_squared += direction * direction;
    }
    if (length_squared == 0) return false;
    const Score relaxation = 3 + iteration / 5;
    const Score step = std::max(Score(1), gap / length_squared / relaxation);
    bool changed = false;
    for (int u = 1; u < graph.n; ++u) {
        const Score updated = std::min(graph.positive_bound,
                                     std::max(Score(0), spec.lambda[u] + step * (counts[u] - 1)));
        changed |= updated != spec.lambda[u];
        spec.lambda[u] = updated;
    }
    return changed;
}

void emit_result(Score bound, const std::vector<std::vector<int>>& routes,
                 const std::vector<Round>& rounds, int active, bool exhausted, std::int64_t nodes,
                 Score frontier = neg) {
    std::cout << "{\"bound\":" << bound << ",\"cores\":";
    emit_vector(routes);
    std::cout << ",\"rounds\":";
    emit_vector(rounds);
    std::cout << ",\"active_round\":";
    if (active < 0) std::cout << "null";
    else std::cout << active;
    std::cout << ",\"exhausted\":" << (exhausted ? "true" : "false")
              << ",\"search_nodes\":" << nodes << ",\"frontier_bound\":";
    if (frontier == neg) std::cout << "null";
    else std::cout << frontier;
    std::cout << "}\n";
}

void run_pricing(const Graph& graph, Clock::time_point deadline, int round_limit, int width,
                 std::int64_t node_limit, int route_limit, int relaxed_walk_limit, Round spec) {
    RouteStore store(route_limit);
    Score bound = graph.positive_bound;
    std::vector<Round> rounds;
    std::unique_ptr<Completion> active;
    int active_index = -1;
    for (int i = 0; i < round_limit && Clock::now() < deadline; ++i) {
        auto next = std::make_unique<Completion>(graph, spec);
        if (!next->build(deadline, relaxed_walk_limit)) break;
        rounds.push_back(next->round);
        for (int u = 1; u < graph.n; ++u) {
            if (next->root_values[u] != neg) store.offer_walk(graph, next->walk(u));
        }
        const auto best_walk = next->walk(next->best_start);
        const Score round_bound = next->round.bound;
        if (!active || round_bound < active->round.bound) {
            active_index = i;
            active = std::move(next);
        }
        bound = std::min(bound, round_bound);
        if (i == 0 && node_limit > 0) store.improve_seeds(graph, deadline);
        if (bound <= store.best || best_walk.empty()) break;
        const bool changed_memory = width > 0 && add_memory(spec, best_walk, width);
        const bool changed_multipliers = update_multipliers(
            spec, graph, best_walk, round_bound - store.best, i);
        if (!changed_memory && !changed_multipliers) break;
    }
    if (node_limit > 0 && bound > store.best) store.improve_seeds(graph, deadline);
    bool exhausted = bound == store.best;
    std::int64_t nodes = 0;
    Score frontier = neg;
    if (!exhausted && node_limit > 0 && Clock::now() < deadline) {
        ElementarySearch search(graph, active.get(), deadline, node_limit, -1, 0, &store);
        search.run();
        nodes = search.nodes;
        frontier = std::max(store.best, search.pending_bound);
        bound = std::min(bound, frontier);
        exhausted = bound == store.best;
    }
    std::vector<std::vector<int>> routes;
    for (auto& candidate : store.candidates) routes.push_back(std::move(candidate.core));
    emit_result(bound, routes, rounds, active_index, exhausted, nodes, frontier);
}

void run_catalog(const Graph& graph, Clock::time_point deadline, std::int64_t node_limit,
                 int route_limit, Score threshold, const Round& spec) {
    std::vector<Round> rounds;
    std::unique_ptr<Completion> active;
    if (threshold <= graph.positive_bound && graph.positive_core_costs && Clock::now() < deadline) {
        const auto build_budget = (deadline - Clock::now()) / 3;
        auto next = std::make_unique<Completion>(graph, spec);
        if (next->build(Clock::now() + build_budget, 4)) {
            rounds.push_back(next->round);
            active = std::move(next);
        }
    }
    const Score bound = active ? std::min(graph.positive_bound, active->round.bound)
                               : graph.positive_bound;
    ElementarySearch search(graph, active.get(), deadline, node_limit, route_limit, threshold, nullptr);
    const bool exhausted = threshold > bound || search.run();
    emit_result(bound, search.catalog, rounds, active ? 0 : -1, exhausted, search.nodes);
}
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    char mode, metric;
    int rounds, width, route_limit, relaxed_walk_limit;
    std::int64_t node_limit, milliseconds;
    Score threshold;
    if (!(std::cin >> mode >> metric >> milliseconds >> rounds >> width >> node_limit >> route_limit
                   >> relaxed_walk_limit >> threshold)) return 1;
    Graph graph;
    graph.metric = metric;
    graph.sector.read();
    graph.read();
    Round spec(graph.n);
    spec.read();
    const auto deadline = Clock::now() + std::chrono::milliseconds(milliseconds);
    if (mode == 'P') run_pricing(graph, deadline, rounds, width, node_limit, route_limit,
                                 relaxed_walk_limit, spec);
    else if (mode == 'C') run_catalog(graph, deadline, node_limit, route_limit, threshold, spec);
    else return 1;
}
