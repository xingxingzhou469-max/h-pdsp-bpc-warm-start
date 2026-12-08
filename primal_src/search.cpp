#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {
using Integer = std::int64_t;
using Wide = __int128_t;
using Stops = std::vector<int>;
using Mask = std::vector<std::uint64_t>;
using Clock = std::chrono::steady_clock;

struct Level {
    Integer stock, people;
    double rate() const { return double(stock) / people; }
};
using Profile = std::vector<Level>;

bool lowerRate(Level a, Level b) {
    return Wide(a.stock) * b.people < Wide(b.stock) * a.people;
}

Wide exactNorm(const Profile& profile) {
    Integer remaining = 0;
    for (auto level : profile) remaining += level.people;
    Wide result = 0;
    for (auto level : profile) {
        remaining -= level.people;
        result += Wide(level.stock) * (level.people + 2 * remaining);
    }
    return result;
}

struct Curve {
    Profile levels;
    std::vector<Integer> prefixPeople{0}, prefixStock{0};

    explicit Curve(Profile points) : levels(std::move(points)) {
        std::sort(levels.begin(), levels.end(), lowerRate);
        for (auto level : levels) {
            prefixPeople.push_back(prefixPeople.back() + level.people);
            prefixStock.push_back(prefixStock.back() + level.stock);
        }
    }

    double integral(double rate) const {
        const auto end = std::upper_bound(levels.begin(), levels.end(), rate,
            [](double value, Level level) { return value < level.rate(); });
        const auto i = end - levels.begin();
        return prefixStock[i] + rate * (prefixPeople.back() - prefixPeople[i]);
    }

    double dot(const Profile& other) const {
        double result = 0;
        for (auto level : other) result += level.people * integral(level.rate());
        return result;
    }
};

double dotSmall(const Profile& a, const Profile& b) {
    double value = 0;
    for (auto left : a)
        for (auto right : b)
            value += std::min(double(left.stock) * right.people,
                              double(right.stock) * left.people);
    return value;
}

class WaterFill {
    using Selection = std::vector<unsigned char>;
    const std::vector<Integer>& supply;
    const std::vector<Integer>& population;
    Integer capacity;
    std::vector<Level> groups;
    std::vector<unsigned char> previous;

    struct Totals { Integer rank, people; };

    Totals totals(const Selection& selected) const {
        Totals result{};
        Integer load = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            load = std::min(capacity, load + groups[i].stock);
            if (selected[i]) {
                result.rank += load;
                result.people += groups[i].people;
                load = 0;
            }
        }
        return result;
    }

    // A two-state minimum cut on the pickup/delivery chain. Scale costs by
    // the population difference so the chord comparison stays integral.
    void split(const Selection& left, const Selection& right,
               Totals lo, Totals hi, int count, Profile& result) {
        const Level level{hi.rank - lo.rank, hi.people - lo.people};
        if (count > 1) {
            const Wide carry = Wide(capacity) * level.people;
            const Wide chord = Wide(hi.rank) * level.people;
            const Wide forbidden = (Wide(1) + capacity * Wide(groups.size())) * level.people;
            Wide outside = 0, inside = 0;
            previous.resize(2 * groups.size());
            for (std::size_t i = 0; i < groups.size(); ++i) {
                for (int delivery = 0; delivery <= 1; ++delivery) {
                    const bool cutCarry = inside + carry < outside;
                    const bool stayInside = inside <= outside;
                    const Wide nextOutside = (cutCarry ? inside + carry : outside)
                        + (delivery ? 0 : Wide(groups[i].stock) * level.people);
                    Wide nextInside = std::min(inside, outside);
                    if (delivery && left[i]) nextInside = forbidden;
                    else if (delivery && right[i])
                        nextInside += Wide(level.stock) * groups[i].people;
                    previous[2 * i + delivery] = cutCarry | (stayInside << 1);
                    outside = nextOutside;
                    inside = nextInside;
                }
            }
            if (std::min(outside, inside) < chord) {
                Selection middle(groups.size());
                unsigned side = inside < outside;
                int added = 0;
                for (std::size_t step = previous.size(); step-- > 0;) {
                    if (step % 2) {
                        middle[step / 2] = !side && right[step / 2];
                        added += middle[step / 2] && !left[step / 2];
                    }
                    side = (previous[step] >> side) & 1U;
                }
                const auto mid = totals(middle);
                split(left, middle, lo, mid, added, result);
                split(middle, right, mid, hi, count - added, result);
                return;
            }
        }
        if (level.stock) result.push_back(level);
    }

public:
    WaterFill(const std::vector<Integer>& stock, const std::vector<Integer>& people,
              Integer truckCapacity) : supply(stock), population(people), capacity(truckCapacity) {}

    void score(const Stops& stops, Profile& result) {
        result.clear();
        if (stops.empty() || capacity == 0) return;
        groups.clear();
        Integer pending = 0, totalStock = 0, totalPeople = 0;
        for (int node : stops) {
            if (supply[node]) {
                pending = std::min(capacity, pending + supply[node]);
            }
            if (population[node]) {
                if (pending || groups.empty()) {
                    groups.push_back({pending, 0});
                    totalStock += pending;
                    pending = 0;
                }
                groups.back().people += population[node];
                totalPeople += population[node];
            }
        }
        if (totalStock <= capacity) {
            for (auto block : groups) {
                while (!result.empty() && !lowerRate(result.back(), block)) {
                    block.stock += result.back().stock;
                    block.people += result.back().people;
                    result.pop_back();
                }
                result.push_back(block);
            }
            return;
        }
        const Selection empty(groups.size()), all(groups.size(), 1);
        split(empty, all, {}, {totalStock, totalPeople}, int(groups.size()), result);
    }
};

double norm(const Profile& profile) { return double(exactNorm(profile)); }

struct Route {
    Stops stops;
    Profile profile;
    double self = 0;
    Integer time = 0;
};
using Fleet = std::vector<Route>;
using Valid = int (*)(const int*, int);
using Candidate = void (*)(const int*, int);

bool intersects(const Mask& a, const Mask& b) {
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i] & b[i]) return true;
    return false;
}

void addMask(Mask& a, const Mask& b) {
    for (std::size_t i = 0; i < a.size(); ++i) a[i] |= b[i];
}

bool better(double a, double b) {
    return a > b + 1e-12 * std::max(1.0, std::abs(b));
}

class Search {
    const int n, vehicles;
    const Integer limit;
    Clock::time_point deadline = Clock::time_point::max();
    std::vector<Integer> supply, population, edges;
    std::mt19937_64 rng;
    WaterFill water;
    const Valid exactTime;
    const Candidate candidate;
    const std::size_t maskSize;
    // A bounded pool of original paths used by the integer packing neighborhood.
    struct Column { Route route; Mask used; };
    static constexpr int poolLimit = 4200;
    std::vector<Column> pool;
    std::map<Stops, std::size_t> poolIndex;
    std::size_t nextColumn = 0;
    std::vector<Column> anchors;
    std::vector<Stops> fragments;
    Fleet incumbent, active, trial;
    Wide incumbentValue = 0;
    double activeValue = 0;
    std::vector<int> routeOrder;
    int iteration = 0, editCount = 0, cursor = 0, pass = 0, stale = 0;
    Wide trialFloor = 0;
    bool needPacking = false, inTrial = false;

    bool stopped() const { return Clock::now() >= deadline; }
    double uniform() { return std::generate_canonical<double, 40>(rng); }

    Integer edge(int i, int j) const { return edges[std::size_t(i) * n + j]; }

    Integer elapsed(const Stops& stops) const {
        Integer result = 0;
        int prev = 0;
        for (int node : stops) {
            result += edge(prev, node);
            prev = node;
        }
        return result + (prev ? edge(prev, 0) : 0);
    }

    Mask maskOf(const Stops& stops) const {
        Mask mask(maskSize);
        for (int node : stops) mask[node / 64] |= std::uint64_t(1) << (node % 64);
        return mask;
    }

    bool available(const Stops& stops, const std::vector<unsigned char>& used) const {
        for (int node : stops)
            if (used[node]) return false;
        return true;
    }

    bool evaluate(Route& route, Integer time) {
        if (time > limit) return false;
        if (exactTime && !exactTime(route.stops.data(), int(route.stops.size()))) return false;
        route.time = time;
        water.score(route.stops, route.profile);
        route.self = norm(route.profile);
        return true;
    }

    static Profile points(const Fleet& fleet, int skipA = -1, int skipB = -1) {
        Profile result;
        for (int i = 0; i < int(fleet.size()); ++i)
            if (i != skipA && i != skipB)
                result.insert(result.end(), fleet[i].profile.begin(), fleet[i].profile.end());
        return result;
    }

    static Wide value(const Fleet& fleet) {
        auto levels = points(fleet);
        std::sort(levels.begin(), levels.end(), lowerRate);
        return exactNorm(levels);
    }

    static int writeFleet(const Fleet& fleet, int* output) {
        int size = 0;
        for (const auto& route : fleet) {
            if (route.stops.empty()) continue;
            output[size++] = int(route.stops.size());
            for (int v : route.stops) output[size++] = v;
        }
        return size;
    }

    void publish(const Fleet& fleet) {
        if (std::any_of(fleet.begin(), fleet.end(), [&](const Route& route) { return route.time > limit; }))
            return;
        const auto score = value(fleet);
        if (candidate) {
            std::vector<int> packed(n + vehicles);
            candidate(packed.data(), writeFleet(fleet, packed.data()));
        }
        if (score <= incumbentValue) return;
        incumbentValue = score;
        incumbent = fleet;
    }

    bool archive(const Route& route) {
        if (route.stops.empty() || poolIndex.count(route.stops)) return false;
        Column column{route, maskOf(route.stops)};
        if (pool.size() < poolLimit) {
            poolIndex.emplace(route.stops, pool.size());
            pool.push_back(std::move(column));
        } else {
            poolIndex.erase(pool[nextColumn].route.stops);
            poolIndex.emplace(route.stops, nextColumn);
            pool[nextColumn] = std::move(column);
            nextColumn = (nextColumn + 1) % poolLimit;
        }
        return true;
    }

    std::vector<unsigned char> usedNodes(const Fleet& fleet, int omit = -1) const {
        std::vector<unsigned char> used(n);
        for (int i = 0; i < int(fleet.size()); ++i) {
            if (i == omit) continue;
            for (int node : fleet[i].stops) used[node] = 1;
        }
        return used;
    }

    static double marginal(const Route& route, const Curve& background) {
        return route.self + 2.0 * background.dot(route.profile);
    }

    Integer insertionTime(const Stops& base, Integer time, int position, int node) const {
        const int prev = position ? base[position - 1] : 0;
        const int next = position < int(base.size()) ? base[position] : 0;
        return time + edge(prev, node) + edge(node, next)
            - (base.empty() ? 0 : edge(prev, next));
    }

    void makeFragments() {
        // Nearby two-station blocks repair a route when neither one-stop edit serves more.
        constexpr int neighborsToKeep = 6;
        std::set<Stops> pairs;
        for (int i = 1; i < n; ++i) {
            Stops outgoing, incoming;
            for (int j = 1; j < n; ++j) {
                if (i == j) continue;
                if (supply[i] && population[j] && edge(i, j) <= limit) outgoing.push_back(j);
                if (population[i] && supply[j] && edge(j, i) <= limit) incoming.push_back(j);
            }
            const auto append = [&](Stops& neighbors, bool pickup) {
                const auto distance = [&](int j) { return pickup ? edge(i,j) : edge(j,i); };
                const int keep = std::min(neighborsToKeep, int(neighbors.size()));
                std::partial_sort(neighbors.begin(), neighbors.begin() + keep, neighbors.end(),
                    [&](int a, int b) {
                        return std::pair(distance(a), a) < std::pair(distance(b), b);
                    });
                for (int j = 0; j < keep; ++j)
                    pairs.insert(pickup ? Stops{i, neighbors[j]} : Stops{neighbors[j], i});
            };
            append(outgoing, true);
            append(incoming, false);
        }
        fragments.assign(pairs.begin(), pairs.end());
    }

    void makeAnchors() {
        // A closure is used only to propose elementary paths; replay every original arc.
        std::vector<Integer> distance = edges;
        Stops next(edges.size());
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) next[i * n + j] = j;
        for (int via = 1; via < n; ++via)
            for (int i = 0; i < n; ++i) {
                if (i == via || distance[i * n + via] > limit) continue;
                for (int j = 0; j < n; ++j) {
                    if (j == via || i == j) continue;
                    const Integer cost = distance[i * n + via] + distance[via * n + j];
                    if (cost >= distance[i * n + j]) continue;
                    distance[i * n + j] = cost;
                    next[i * n + j] = next[i * n + via];
                }
            }
        std::set<Stops> seen;
        const auto keep = [&](Stops path) {
            Route route{std::move(path), {}, 0, 0};
            if (!seen.insert(route.stops).second || !evaluate(route, elapsed(route.stops))) return;
            if (route.self) anchors.push_back({route, maskOf(route.stops)});
        };
        for (int s = 1; s < n; ++s) {
            if (!supply[s]) continue;
            for (int p = 1; p < n; ++p) {
                if (!population[p] || s == p) continue;
                if (edge(0, s) + edge(s, p) + edge(p, 0) <= limit) keep({s, p});
                if (distance[s] + distance[s * n + p] + distance[p * n] > limit) continue;
                int tail = 0;
                Stops path;
                std::vector<unsigned char> used(n);
                bool valid = true;
                for (int target : {s, p, 0}) {
                    while (tail != target) {
                        tail = next[tail * n + target];
                        if (!tail) break;
                        if (used[tail]) { valid = false; break; }
                        used[tail] = true;
                        path.push_back(tail);
                    }
                    if (!valid || tail != target) { valid = false; break; }
                }
                if (valid) keep(std::move(path));
            }
        }
    }

    void seedRoute(Fleet& fleet, int index, bool randomize) {
        const Curve background(points(fleet, index));
        const auto used = usedNodes(fleet, index);
        const double balance = randomize ? 0.20 + 0.6 * uniform() : 0.05;
        Route best;
        double selected = 0;
        const auto examine = [&](const Column& column) {
            const Route& route = column.route;
            if (!available(route.stops, used)) return;
            const double relativeTime = double(route.time) / std::max<Integer>(1, limit);
            const double rank = marginal(route, background);
            const double weight = rank * (randomize ? 0.60 + 0.40 * uniform() : 1.0)
                / (1.0 + balance * relativeTime);
            if (better(weight, selected)) {
                best = route;
                selected = weight;
            }
        };
        for (const auto& column : pool) examine(column);
        for (const auto& anchor : anchors) examine(anchor);
        if (best.stops.empty()) return;
        fleet[index] = std::move(best);
        archive(fleet[index]);
        publish(fleet);
    }

    // All edits use original directed arc costs. In particular, a route
    // obtained by deleting a stop is allowed to become longer.
    bool improveRoute(Fleet& fleet, int index, int rounds, bool randomize = false) {
        if (fleet[index].stops.empty()) seedRoute(fleet, index, randomize);
        if (fleet[index].stops.empty()) return false;
        const Curve background(points(fleet, index));
        auto used = usedNodes(fleet);
        Route trial;
        bool changed = false;
        for (int round = 0; round < rounds && !stopped(); ++round) {
            const auto& current = fleet[index];
            const auto& path = current.stops;
            const int length = int(path.size());
            Route best = current;
            const double bias = round < 2 && randomize && iteration % 4 == 2 ? 0.16 : 0;
            const auto prioritize = [&](const Route& route) {
                const double score = marginal(route, background);
                // Some rebuilt lanes first use a shorter path, leaving room for
                // subsequent insertions. Publication still uses the whole fleet.
                const double timeRatio = double(route.time) / std::max<Integer>(1, limit);
                return score / (1 + bias * timeRatio);
            };
            double bestValue = prioritize(current);
            Route alternate;
            double alternateValue = 0;
            const auto consider = [&](Integer time) {
                if (!evaluate(trial, time)) return;
                const double score = prioritize(trial);
                if (better(score, bestValue)
                    || (!better(bestValue, score) && time < best.time)) {
                    bestValue = score;
                    best = trial;
                }
                if (score > alternateValue) {
                    alternateValue = score;
                    alternate = trial;
                }
            };

            for (int out = -1; out < length && !stopped(); ++out) {
                alternateValue = 0;
                Stops base = path;
                if (out >= 0) base.erase(base.begin() + out);
                const Integer baseTime = elapsed(base);
                trial.stops = base;
                consider(baseTime);
                for (int in = 1; in < n; ++in) {
                    if (used[in]) continue;
                    for (int p = 0; p <= int(base.size()); ++p) {
                        const auto time = insertionTime(base, baseTime, p, in);
                        if (time > limit) continue;
                        trial.stops = base;
                        trial.stops.insert(trial.stops.begin() + p, in);
                        consider(time);
                    }
                }
                if (out >= 0 && alternateValue > bestValue * 0.925)
                    archive(alternate);
            }

            for (int a = 0; a < length && !stopped(); ++a) {
                for (int b = a + 1; b < length; ++b) {
                    trial.stops = path;
                    std::reverse(trial.stops.begin() + a, trial.stops.begin() + b + 1);
                    consider(elapsed(trial.stops));
                    if (b - a <= 1) continue;
                    trial.stops = path;
                    std::rotate(trial.stops.begin() + a, trial.stops.begin() + a + 1,
                                trial.stops.begin() + b + 1);
                    consider(elapsed(trial.stops));
                    trial.stops = path;
                    std::rotate(trial.stops.begin() + a, trial.stops.begin() + b,
                                trial.stops.begin() + b + 1);
                    consider(elapsed(trial.stops));
                    trial.stops = path;
                    std::swap(trial.stops[a], trial.stops[b]);
                    consider(elapsed(trial.stops));
                }
            }

            if ((iteration % 3 == 1 || best.stops == path) && !stopped()) {
                for (const auto& block : fragments) {
                    if (stopped()) break;
                    if (!available(block, used)) continue;
                    for (int p = 0; p <= length; ++p) {
                        const int previous = p ? path[p - 1] : 0;
                        const int next = p == length ? 0 : path[p];
                        const Integer time = current.time + edge(previous, block.front())
                            + edge(block.front(), block.back()) + edge(block.back(), next)
                            - edge(previous, next);
                        if (time > limit) continue;
                        trial.stops = path;
                        trial.stops.insert(trial.stops.begin() + p, block.begin(), block.end());
                        consider(time);
                    }
                }
            }
            if (best.stops == path) break;
            for (int node : path) used[node] = 0;
            for (int node : best.stops) used[node] = 1;
            fleet[index] = std::move(best);
            archive(fleet[index]);
            publish(fleet);
            changed = true;
        }
        return changed;
    }

    struct Variant { Route route; double marginal; };

    void exchangeVariants(const Stops& path, int remove, int insert,
                          const Curve& background, std::vector<Variant>& candidates) {
        candidates.clear();
        Stops base = path;
        if (remove >= 0) base.erase(base.begin() + remove);
        const Integer baseTime = elapsed(base);
        Route candidate;
        for (int p = 0; p <= int(base.size()); ++p) {
            if (!insert && p != 0) break;
            const auto time = insert ? insertionTime(base, baseTime, p, insert) : baseTime;
            if (time > limit) continue;
            candidate.stops = base;
            if (insert) candidate.stops.insert(candidate.stops.begin() + p, insert);
            if (!evaluate(candidate, time)) continue;
            candidates.push_back({candidate, marginal(candidate, background)});
        }
    }

    bool improvePair(Fleet& fleet, int a, int b) {
        const auto& first = fleet[a];
        const auto& second = fleet[b];
        const Curve background(points(fleet, a, b));
        const auto pairValue = [&](const Route& left, const Route& right) {
            return marginal(left, background) + marginal(right, background)
                + 2.0 * dotSmall(left.profile, right.profile);
        };
        double bestValue = pairValue(first, second);
        Route bestA = first, bestB = second;
        std::vector<Variant> va, vb;
        for (int x = -1; x < int(first.stops.size()) && !stopped(); ++x) {
            const int nodeA = x < 0 ? 0 : first.stops[x];
            for (int y = -1; y < int(second.stops.size()); ++y) {
                if (x < 0 && y < 0) continue;
                const int nodeB = y < 0 ? 0 : second.stops[y];
                exchangeVariants(first.stops, x, nodeB, background, va);
                if (va.empty()) continue;
                exchangeVariants(second.stops, y, nodeA, background, vb);
                for (const auto& left : va)
                    for (const auto& right : vb) {
                        const double bound = left.marginal + right.marginal
                            + left.route.self + right.route.self;
                        if (better(bestValue, bound)) continue;
                        const double score = left.marginal + right.marginal
                            + 2.0 * dotSmall(left.route.profile, right.route.profile);
                        const Integer time = left.route.time + right.route.time;
                        if (better(score, bestValue)
                            || (!better(bestValue, score) && time < bestA.time + bestB.time)) {
                            bestValue = score;
                            bestA = left.route;
                            bestB = right.route;
                        }
                    }
            }
        }
        if (bestA.stops == first.stops && bestB.stops == second.stops) return false;
        fleet[a] = std::move(bestA);
        fleet[b] = std::move(bestB);
        archive(fleet[a]);
        archive(fleet[b]);
        publish(fleet);
        return true;
    }

    // Inspect every eligible column for a one-route exchange with the incumbent.
    void coordinate(Fleet& fleet, int slot) {
        const Curve background(points(fleet, slot));
        const auto used = usedNodes(fleet, slot);
        double best = marginal(fleet[slot], background);
        const Route* selected = nullptr;
        const auto examine = [&](const Column& col) {
            const double score = marginal(col.route, background);
            if (better(score, best) && available(col.route.stops, used)) {
                best = score;
                selected = &col.route;
            }
        };
        for (const auto& col : pool) examine(col);
        if (selected) {
            fleet[slot] = *selected;
            publish(fleet);
        }
    }

    struct Choice {
        const Route* route;
        Mask used;
        double weight;
    };

    // A bounded integer set-packing neighborhood. A projection of the current
    // fleet curve orders the search; every selected fleet is scored directly.
    bool repack(Fleet& fleet, const std::vector<int>& slots) {
        const Fleet base = fleet;
        Mask fixed(maskSize);
        std::vector<Mask> conflicted;
        for (int i = 0; i < vehicles; ++i)
            if (std::find(slots.begin(), slots.end(), i) == slots.end())
                addMask(fixed, maskOf(base[i].stops));
        for (int slot : slots) conflicted.push_back(maskOf(base[slot].stops));

        const Curve direction(points(base));
        const auto weight = [&](const Route& route) {
            return direction.dot(route.profile) + 0.12 * route.self;
        };
        std::vector<Choice> choices;
        for (int slot : slots) {
            const Route& route = base[slot];
            if (route.self) choices.push_back({&route, maskOf(route.stops), weight(route)});
        }
        for (const auto& col : pool) {
            if (!col.route.self || intersects(col.used, fixed)) continue;
            choices.push_back({&col.route, col.used, weight(col.route)});
        }
        std::stable_sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) {
            return a.weight > b.weight;
        });

        std::vector<Choice> retained;
        std::vector<int> alternatives(slots.size());
        std::set<Mask> seen;
        for (std::size_t i = 0; i < choices.size(); ++i) {
            auto& choice = choices[i];
            if (choice.weight <= 0) break;
            if (!seen.insert(choice.used).second) continue;
            int conflicts = 0, only = -1;
            for (int j = 0; j < int(conflicted.size()); ++j) {
                if (intersects(choice.used, conflicted[j])) {
                    ++conflicts;
                    only = j;
                }
            }
            if (seen.size() <= 160 || (conflicts == 1 && alternatives[only]++ < 22))
                retained.push_back(std::move(choice));
        }

        const int count = int(retained.size());
        std::vector<double> prefix(1);
        for (const auto& col : retained) prefix.push_back(prefix.back() + col.weight);
        double bestWeight = 0;
        Wide bestValue = value(base);
        bool changed = false;
        int visits = 0;
        constexpr int nodeBudget = 12000;
        std::vector<int> picked;
        const auto search = [&](const auto& self, int start, const Mask& used, double sum) -> void {
            if (++visits > nodeBudget || stopped()) return;
            if (better(sum, bestWeight) || int(picked.size()) == int(slots.size())) {
                bestWeight = std::max(sum, bestWeight);
                Fleet result = base;
                for (int i : slots) result[i] = {};
                for (std::size_t j = 0; j < picked.size(); ++j)
                    result[slots[j]] = *retained[picked[j]].route;
                const Wide score = value(result);
                if (score > bestValue) {
                    bestValue = score;
                    fleet = std::move(result);
                    publish(fleet);
                    changed = true;
                }
            }
            const int places = int(slots.size() - picked.size());
            if (!places) return;
            for (int i = start; i < count && visits <= nodeBudget && !stopped(); ++i) {
                const double bound = sum + prefix[std::min(count, i + places)] - prefix[i];
                if (!better(bound, bestWeight)) break;
                const auto& col = retained[i];
                if (intersects(used, col.used)) continue;
                Mask next = used;
                addMask(next, col.used);
                picked.push_back(i);
                self(self, i + 1, next, sum + col.weight);
                picked.pop_back();
            }
        };
        search(search, 0, fixed, 0);
        return changed;
    }

    void rebuild(Fleet& fleet) {
        // Delete consecutive blocks from a shared fleet budget, preserving
        // temporarily expensive stubs so the repair can reconnect them.
        const int visits = std::accumulate(fleet.begin(), fleet.end(), 0,
            [](int count, const Route& route) { return count + int(route.stops.size()); });
        const int small = std::min(visits, 1 + int(std::sqrt(visits)));
        const int width = small + (visits-small)*std::min(stale, 128)/128;
        const double draw = uniform();
        int release = visits ? 1 + int(draw*draw*width) : 0;
        int left = visits;
        std::vector<Stops> blocks = fragments;
        for (int slot : routeOrder) {
            auto& route = fleet[slot];
            const int size = int(route.stops.size());
            left -= size;
            const int lo = std::max(0, release-left), hi = std::min(size, release);
            const int take = lo + rng() % (hi-lo+1);
            if (!take) continue;
            release -= take;
            const int at = rng() % (size-take+1);
            for (int i = at; i < at+take; ++i)
                for (int j = i+2; j <= at+take && j <= i+4; ++j) {
                    blocks.emplace_back(route.stops.begin()+i, route.stops.begin()+j);
                    blocks.emplace_back(route.stops.rbegin()+size-j, route.stops.rbegin()+size-i);
                }
            route.stops.erase(route.stops.begin()+at, route.stops.begin()+at+take);
            route.time = elapsed(route.stops);
            if (!evaluate(route, route.time)) {
                route.profile.clear();
                route.self = 0;
            }
        }
        auto used = usedNodes(fleet);
        for (int v = 1; v < n; ++v)
            if (!used[v]) blocks.push_back({v});
        std::vector<Integer> internal;
        for (const auto& block : blocks) {
            Integer t = 0;
            for (int i = 1; i < int(block.size()); ++i) t += edge(block[i-1], block[i]);
            internal.push_back(t);
        }
        const double timeScale = double(std::max<Integer>(1, limit));
        const double penalty = double(incumbentValue) * (0.015 + 0.13 * uniform());
        const double preference = 0.7 + 1.5 * uniform();
        std::vector<double> noise(n);
        for (auto& weight : noise) weight = 0.7 + 0.6 * uniform();
        while (!stopped()) {
            int selected = -1;
            double best = 0;
            Route replacement;
            bool emptyExamined = false;
            for (int slot : routeOrder) {
                const auto& route = fleet[slot];
                const auto& path = route.stops;
                const Curve context(points(fleet, slot));
                const double base = marginal(route, context);
                const auto rank = [&](double gain, double cost, int first) {
                    return (gain-penalty*cost)*noise[first]/(.035 + preference*std::max(0.,cost));
                };
                const auto keep = [&](const Route& candidate, double score) {
                    if (better(score, best)) {
                        best = score;
                        selected = slot;
                        replacement = candidate;
                    }
                };
                if (path.empty()) {
                    if (emptyExamined) continue;
                    emptyExamined = true;
                    for (const auto& column : anchors) {
                        const auto& anchor = column.route;
                        if (available(anchor.stops, used))
                            keep(anchor, rank(marginal(anchor,context),anchor.time/timeScale,anchor.stops[0]));
                    }
                    continue;
                }
                Route candidate;
                for (int f = 0; f < int(blocks.size()) && !stopped(); ++f) {
                    const auto& block = blocks[f];
                    if (!available(block, used)) continue;
                    for (int pos = 0; pos <= int(path.size()); ++pos) {
                        const int a = pos ? path[pos-1] : 0;
                        const int b = pos == int(path.size()) ? 0 : path[pos];
                        const Integer delta = edge(a,block.front())+internal[f]+edge(block.back(),b)-edge(a,b);
                        if (route.time+delta > limit) continue;
                        candidate.stops = path;
                        candidate.stops.insert(candidate.stops.begin()+pos,block.begin(),block.end());
                        if (evaluate(candidate, route.time+delta))
                            keep(candidate,rank(marginal(candidate,context)-base,delta/timeScale,block.front()));
                    }
                }
            }
            if (selected < 0) break;
            for (int node : replacement.stops) used[node] = 1;
            fleet[selected] = std::move(replacement);
        }
        for (auto& route : fleet)
            if (route.time > limit || (exactTime && !exactTime(route.stops.data(), int(route.stops.size()))))
                route = {};
        for (const auto& route : fleet) archive(route);
        publish(fleet);
    }

    void newTrial() {
        ++iteration;
        std::shuffle(routeOrder.begin(), routeOrder.end(), rng);
        trial = iteration == 1 || uniform() < .13 ? incumbent : active;
        trialFloor = incumbentValue;
        editCount = vehicles;
        cursor = 0;
        pass = 0;
        inTrial = true;
        rebuild(trial);
    }

    bool readPath(const int*& data, const int* end, Route& route) {
        const int length = *data++;
        if (length < 0 || end - data < length) return false;
        route.stops.assign(data, data + length);
        data += length;
        std::vector<unsigned char> seen(n);
        for (int node : route.stops) {
            if (node <= 0 || node >= n || seen[node]) return false;
            seen[node] = 1;
        }
        return evaluate(route, elapsed(route.stops));
    }

public:
    Search(int n, int k, Integer limit, Integer capacity, const Integer* s, const Integer* p,
           const Integer* t, Valid exactTime, Candidate candidate)
        : n(n), vehicles(std::min(k, n-1)), limit(limit), supply(s, s+n), population(p, p+n),
          edges(t, t+std::size_t(n)*n), rng(0x7c703e222fe7c947ULL), water(supply, population, capacity),
          exactTime(exactTime), candidate(candidate), maskSize((n+63)/64), incumbent(vehicles),
          active(vehicles), routeOrder(vehicles) {
        std::iota(routeOrder.begin(), routeOrder.end(), 0);
        if (vehicles && capacity) {
            makeAnchors();
            makeFragments();
        }
    }

    int offer(const int* data, int count, bool isFleet) {
        const int* end = data + count;
        Fleet offered;
        Mask used(maskSize);
        while (data != end) {
            Route route;
            if (!readPath(data, end, route)) return 0;
            if (route.stops.empty()) continue;
            if (isFleet) {
                const Mask mask = maskOf(route.stops);
                if (intersects(used, mask) || int(offered.size()) == vehicles) return 0;
                addMask(used, mask);
            }
            offered.push_back(std::move(route));
        }
        for (const auto& route : offered) needPacking = archive(route) || needPacking;
        if (isFleet) {
            offered.resize(vehicles);
            if (value(offered) > incumbentValue) {
                inTrial = false;
                active = offered;
                activeValue = double(value(offered));
                stale = 0;
            }
            publish(offered);
        }
        return 1;
    }

    void step(double seconds) {
        deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(seconds));
        if (!vehicles || (anchors.empty() && pool.empty())) return;
        if (needPacking && !stopped()) {
            // The incumbent can absorb pricing columns as soon as they enter this node's pool.
            const Wide before = incumbentValue;
            Fleet packed = incumbent;
            for (int slot = 0; slot < vehicles && !stopped(); ++slot) coordinate(packed, slot);
            if (!stopped()) repack(packed, routeOrder);
            if (incumbentValue > before) inTrial = false;
            needPacking = false;
        }
        while (!stopped()) {
            if (!inTrial) newTrial();
            if (cursor < vehicles) {
                const int rounds = pass == 0 && cursor < editCount ? 5 : 2;
                improveRoute(trial, routeOrder[cursor], rounds, iteration > 1);
                ++cursor;
                continue;
            }
            const int pair = cursor - vehicles;
            if (pair + 1 < vehicles) {
                improvePair(trial, routeOrder[pair], routeOrder[pair+1]);
                cursor += 2;
                continue;
            }
            if (pass == 0) {
                ++pass;
                cursor = 0;
                continue;
            }
            const double score = double(value(trial));
            stale = incumbentValue > trialFloor ? 0 : std::min(stale+1, 256);
            const double loss = double(incumbentValue) * (.015 + .125 * stale / 256);
            if (score >= activeValue || (score >= double(incumbentValue)-loss && uniform() < .30)) {
                active = trial;
                activeValue = score;
            }
            inTrial = false;
        }
    }

    int read(int* out) const { return writeFleet(incumbent, out); }

    int seeds(int* out, int capacity, int maxRoutes) const {
        std::set<Stops> seen;
        int size = 0;
        const auto write = [&](const Route& route) {
            const int count = int(route.stops.size());
            if (!count || size+count+1 > capacity || !maxRoutes || !seen.insert(route.stops).second)
                return;
            out[size++] = count;
            for (int node : route.stops) out[size++] = node;
            --maxRoutes;
        };
        for (const auto& route : incumbent) write(route);
        if (!maxRoutes) return size;
        const Curve direction(points(incumbent));
        std::vector<std::pair<double, const Route*>> ordered;
        const auto rank = [&](const Column& col) {
            const Route& route = col.route;
            ordered.emplace_back(route.self + 2.0 * direction.dot(route.profile), &route);
        };
        for (const auto& col : pool) rank(col);
        if (int(pool.size()) < maxRoutes)
            for (const auto& col : anchors) rank(col);
        std::stable_sort(ordered.begin(), ordered.end(), [](auto a, auto b) { return a.first > b.first; });
        for (const auto& entry : ordered) {
            write(*entry.second);
            if (!maxRoutes) break;
        }
        return size;
    }
};
}  // namespace

extern "C" {
void* primal_new(int n, int k, Integer limit, Integer capacity, const Integer* supply,
                 const Integer* people, const Integer* edge, Valid exactTime, Candidate candidate) {
    return new Search(n, k, limit, capacity, supply, people, edge, exactTime, candidate);
}
void primal_free(void* state) { delete static_cast<Search*>(state); }
int primal_offer(void* state, const int* paths, int count, int fleet) {
    return static_cast<Search*>(state)->offer(paths, count, fleet != 0);
}
void primal_step(void* state, double seconds) {
    static_cast<Search*>(state)->step(seconds);
}
int primal_read(void* state, int* out) { return static_cast<Search*>(state)->read(out); }
int primal_seeds(void* state, int* out, int capacity, int maxRoutes) {
    return static_cast<Search*>(state)->seeds(out, capacity, maxRoutes);
}
}
