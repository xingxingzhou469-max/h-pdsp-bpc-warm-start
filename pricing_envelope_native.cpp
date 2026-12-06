#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// The original-arc shape kernel owns the safe rectangular suffix bounds.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#endif
namespace rectangular {
#include "pricing_shape_native.cpp"
}
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace {
using namespace rectangular;

struct Ray {
    Score intercept;
    Score slope;
};

struct AffineTail {
    Score supply;
    Score people;
    Graph graph;
    std::unique_ptr<Completion> suffix;
};

struct WedgePrefix {
    std::array<Score, 2> stock{};
    Score delivered = 0;
};

struct AffinePrefix {
    std::array<int, 2> mask{};
    std::array<Score, 2> paid{};
};

struct EnvelopeBranch : FlowSearch::Branch {
    Score people;
    WedgePrefix wedge;
    AffinePrefix affine;
};

struct EnvelopeSearch : FlowSearch {
    Score q_ceiling = 0;
    Score h_ceiling = 0;
    std::vector<Ray> rays;
    std::vector<Block> blocks;
    std::vector<AffineTail> affine;
    std::array<Score, 2> wedge_num{}, wedge_den{};
    bool has_wedge = false;

    explicit EnvelopeSearch(int keep) : FlowSearch(keep) {}

    Score gross_envelope() {
        blocks.clear();
        Score pending = 0;
        for (int u : path) {
            pending += graph.stock[u];
            if (graph.people[u] == 0) continue;
            Block block{pending, graph.people[u]};
            pending = 0;
            while (!blocks.empty() && static_cast<Wide>(blocks.back().stock)*block.people
                                     >= static_cast<Wide>(block.stock)*blocks.back().people) {
                block.stock += blocks.back().stock;
                block.people += blocks.back().people;
                blocks.pop_back();
            }
            blocks.push_back(block);
        }
        Score gross = 0;
        for (const auto& block : blocks) {
            Score limit = std::min(h_ceiling*block.stock, q_ceiling*block.people);
            for (const auto& ray : rays) {
                limit = std::min(limit, std::max(ray.intercept*block.people, ray.slope*block.stock));
            }
            gross += limit;
        }
        return gross;
    }

    void seed() {
        if (collect) return;
        for (const auto& dir : directions) {
            if (!dir.suffix) continue;
            for (int u = 1; u < graph.n; ++u) {
                const auto relaxed = dir.suffix->walk(u);
                for (int v : relaxed) {
                    const auto hit = std::find(path.begin(), path.end(), v);
                    if (hit == path.end()) path.push_back(v);
                    else path.erase(hit+1, path.end());
                }
                if (path.empty()) continue;
                Score additive = 0;
                int elapsed = graph.start_time[path.front()];
                const auto core = std::move(path);
                path.clear();
                for (int v : core) {
                    if (!path.empty()) elapsed += graph.cost[path.back()][v];
                    path.push_back(v);
                    additive += graph.reward[v];
                    if (graph.customer[v] && elapsed <= graph.limit - graph.return_time[v]) {
                        store.offer(additive + gross_envelope(), path);
                    }
                }
                path.clear();
            }
        }
    }

    FlowState extension(const FlowState& prefix, int previous, int u) const {
        auto state = append(prefix, u);
        for (unsigned i = 0; i < directions.size(); ++i) {
            if (directions[i].suffix) {
                state.masks[i] = directions[i].suffix->next_mask(previous, u, state.masks[i]);
                state.paid[i] += directions[i].suffix->round.lambda[u];
            }
        }
        return state;
    }

    void build_affine(const std::vector<Ray>& lines, Clock::time_point clock) {
        affine.reserve(lines.size());
        for (const auto& line : lines) {
            if (!has_wedge && static_cast<Wide>(line.slope)*q_ceiling
                    + static_cast<Wide>(line.intercept)*h_ceiling
                    < static_cast<Wide>(q_ceiling)*h_ceiling) {
                has_wedge = true;
                wedge_num = {line.intercept, q_ceiling-line.intercept};
                wedge_den = {h_ceiling-line.slope, line.slope};
            }
            affine.push_back({line.slope, line.intercept, graph, nullptr});
            auto& tail = affine.back();
            tail.graph.positive_bound = 0;
            for (int u = 1; u < graph.n; ++u) {
                tail.graph.reward[u] += tail.supply*graph.stock[u]+tail.people*graph.people[u];
                tail.graph.positive_bound += std::max(Score(0), tail.graph.reward[u]);
            }
            const auto now = Clock::now();
            const auto remaining = static_cast<int>(lines.size()-affine.size()+1);
            const auto cut = now+(clock-now)/remaining;
            Round round(graph.n);
            for (int step = 0; step < 10; ++step) {
                auto dp = std::make_unique<Completion>(tail.graph, round);
                if (!dp->build(cut, 0)) break;
                const auto relaxed = dp->walk(dp->best_start);
                const auto bound = dp->round.bound;
                if (!tail.suffix || bound < tail.suffix->round.bound) tail.suffix = std::move(dp);
                if (relaxed.empty()) break;
                const bool memory = add_memory(round, relaxed, 4);
                const bool credits = update_multipliers(round, tail.graph, relaxed, bound/3, step);
                if (!memory && !credits) break;
            }
        }
    }

    AffinePrefix affine_extension(AffinePrefix state, int previous, int u) const {
        for (unsigned j = 0; j < affine.size(); ++j) {
            const auto& dp = affine[j].suffix;
            if (!dp) continue;
            if (previous != 0) state.mask[j] = dp->next_mask(previous, u, state.mask[j]);
            state.paid[j] += dp->round.lambda[u];
        }
        return state;
    }

    WedgePrefix wedge_extension(WedgePrefix state, int u) const {
        if (!has_wedge) return state;
        for (unsigned j = 0; j < 2; ++j) {
            if (wedge_num[j] == 0 || wedge_den[j] == 0) continue;
            state.stock[j] += wedge_den[j]*graph.stock[u];
            const auto amount = std::min(state.stock[j], wedge_num[j]*graph.people[u]);
            state.stock[j] -= amount;
            state.delivered += amount;
        }
        return state;
    }

    Score envelope_upper(int u, int previous, int time, const FlowState& state, Score people,
                         const WedgePrefix& wedge, const AffinePrefix& credits) const {
        auto combined = state;
        if (has_wedge) {
            combined.stock = wedge.stock[0]+wedge.stock[1];
            combined.delivered = wedge.delivered;
        }
        Score cap = upper(u, previous, time, combined);
        const Score stock = (state.stock+state.delivered)/den;
        for (unsigned j = 0; j < affine.size(); ++j) {
            const auto& tail = affine[j];
            if (!tail.suffix) continue;
            const auto suffix = tail.suffix->value(time, u, credits.mask[j], previous);
            if (suffix == neg) return neg;
            cap = std::min(cap, state.additive+tail.supply*stock+tail.people*people+suffix
                                +tail.suffix->lambda_sum-credits.paid[j]);
        }
        return cap;
    }

    static void order(std::vector<EnvelopeBranch>& branches) {
        std::sort(branches.begin(), branches.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.upper != rhs.upper ? lhs.upper > rhs.upper : lhs.vertex < rhs.vertex;
        });
    }

    void visit_envelope(const EnvelopeBranch& branch) {
        if (branch.upper < target()) return;
        if (stopped || nodes >= root_limit || ((nodes & 63) == 0 && Clock::now() >= deadline)) {
            stopped = any_stopped = true;
            open_upper = std::max(open_upper, branch.upper);
            return;
        }
        const int v = branch.vertex;
        ++nodes;
        path.push_back(v);
        seen[v] = true;
        const Score terminal_cap = branch.state.additive
            + (has_wedge ? branch.wedge.delivered : branch.state.delivered);
        if (graph.customer[v] && terminal_cap >= target()) {
            const Score scored = branch.state.additive + gross_envelope();
            if (scored >= target()) {
                if (!collect) {
                    store.offer(scored, path);
                } else if (route_limit < 0 || catalog.size() < static_cast<unsigned>(route_limit)) {
                    catalog.push_back(path);
                } else {
                    stopped = any_stopped = true;
                }
            }
        }
        std::vector<EnvelopeBranch> children;
        if (!stopped) {
            for (int u = 1; u < graph.n; ++u) {
                const int remaining = branch.time - graph.cost[v][u];
                if (seen[u] || remaining < graph.return_time[u]) continue;
                const auto state = extension(branch.state, v, u);
                const auto people = branch.people+graph.people[u];
                const auto wedge = wedge_extension(branch.wedge, u);
                const auto credits = affine_extension(branch.affine, v, u);
                const auto cap = envelope_upper(u, v, remaining, state, people, wedge, credits);
                if (cap >= target()) children.push_back({{cap, state, u, remaining}, people, wedge, credits});
            }
        }
        order(children);
        for (const auto& child : children) {
            if (collect && stopped) break;
            visit_envelope(child);
        }
        seen[v] = false;
        path.pop_back();
    }

    Score solve() {
        std::vector<EnvelopeBranch> roots;
        for (int u = 1; u < graph.n; ++u) {
            const int remaining = graph.limit - graph.start_time[u];
            if (!graph.supplier[u] || remaining < graph.return_time[u]) continue;
            auto state = append({}, u);
            for (unsigned i = 0; i < directions.size(); ++i) {
                if (directions[i].suffix) state.paid[i] = directions[i].suffix->round.lambda[u];
            }
            const auto people = graph.people[u];
            const auto wedge = wedge_extension({}, u);
            const auto credits = affine_extension({}, 0, u);
            const auto cap = envelope_upper(u, 0, remaining, state, people, wedge, credits);
            if (cap >= target()) roots.push_back({{cap, state, u, remaining}, people, wedge, credits});
        }
        order(roots);
        for (unsigned i = 0; i < roots.size(); ++i) {
            if (collect && stopped) break;
            stopped = false;
            root_limit = collect ? node_limit : nodes + (node_limit-nodes)/(roots.size()-i);
            visit_envelope(roots[i]);
        }
        return std::max(store.best, open_upper);
    }
};
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    char mode;
    std::int64_t milliseconds, node_limit;
    int route_limit;
    Score threshold, q_ceiling, h_ceiling, scale;
    std::size_t count, line_count;
    if (!(std::cin >> mode >> milliseconds >> node_limit >> route_limit >> threshold
                   >> q_ceiling >> h_ceiling >> scale >> count >> line_count)) return 1;
    EnvelopeSearch search(route_limit);
    search.collect = true;
    search.threshold = threshold;
    search.node_limit = node_limit;
    search.q_ceiling = scale*q_ceiling;
    search.h_ceiling = scale*h_ceiling;
    search.num = search.q_ceiling;
    search.den = search.h_ceiling;
    search.weight = 1;
    search.rays.resize(count);
    for (auto& ray : search.rays) std::cin >> ray.intercept >> ray.slope;
    std::vector<Ray> lines(line_count);
    for (auto& line : lines) std::cin >> line.intercept >> line.slope;
    search.graph.read();
    const auto begin = Clock::now();
    search.deadline = begin + std::chrono::milliseconds(milliseconds);
    search.setup({0, 1, 2, 3, 4});
    search.build_affine(lines, begin+std::chrono::milliseconds(milliseconds)/2);
    search.collect = mode == 'C';
    search.seed();
    const Score bound = search.solve();
    if (!search.collect) {
        for (auto& route : search.store.candidates) search.catalog.push_back(std::move(route.core));
    }
    std::cout << "{\"bound\":" << bound << ",\"lower\":" << search.store.best
              << ",\"nodes\":" << search.nodes << ",\"complete\":"
              << ((!search.any_stopped || (!search.collect && bound == search.store.best)) ? "true" : "false")
              << ",\"cores\":";
    emit_vector(search.catalog);
    std::cout << "}\n";
    return 0;
}
