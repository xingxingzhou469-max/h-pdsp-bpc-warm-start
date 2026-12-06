"""Independent original-arc replay of route price bounds and threshold sets."""

from array import array
from fractions import Fraction
from heapq import heapify, heappop, heappush

from . import native as native_core
from .original import integer, require, station
from .packing import ceil_sqrt
from .profiles import energy, inner_product, unlimited_profile


def _distances(step, seeds, *, reverse=False, allow_depot=True):
    """Dijkstra from given timed seeds; the depot can be excluded internally."""
    distance = list(seeds)
    queue = [(value, node) for node, value in enumerate(distance) if value is not None]
    heapify(queue)
    nodes = range(0 if allow_depot else 1, len(step))
    while queue:
        elapsed, current = heappop(queue)
        if elapsed != distance[current]:
            continue
        for node in nodes:
            if node == current:
                continue
            duration = step[node][current] if reverse else step[current][node]
            if duration is None:
                continue
            candidate = elapsed + duration
            if distance[node] is None or candidate < distance[node]:
                distance[node] = candidate
                heappush(queue, (candidate, node))
    return distance


class Network:
    def __init__(self, graph):
        self.graph = graph
        seeds = [0] + [None] * (graph.n - 1)
        self.depart = _distances(graph.step, seeds)
        self.return_home = _distances(graph.step, seeds, reverse=True)
        self.stop = [value if graph.population[v] else None for v, value in enumerate(self.return_home)]
        self.finish = _distances(graph.step, self.stop, reverse=True, allow_depot=False)
        self.nodes = [v for v in range(1, graph.n)
                      if self.depart[v] is not None and self.finish[v] is not None
                      and self.depart[v] + self.finish[v] <= graph.limit]
        self.roots = [v for v in self.nodes if graph.supply[v]]
        self.edges = [[] for _ in range(graph.n)]
        for source in self.nodes:
            self.edges[source] = sorted(
                (duration + self.finish[dest], duration, dest, 1 << dest)
                for dest in self.nodes
                if dest != source and (duration := graph.step[source][dest]) is not None
                and self.depart[source] + duration + self.finish[dest] <= graph.limit
            )
        self.positive_steps = all(duration > 0 for edges in self.edges for _, duration, _, _ in edges)

    def can_end(self, node, remaining):
        stop = self.stop[node]
        return stop is not None and stop <= remaining


class Relaxation:
    """A backward walk relaxation with first-step exclusions for every predecessor."""

    def __init__(self, network, weight, penalty, masks):
        require(network.positive_steps, "the timed walk relaxation requires positive internal durations")
        self.network = network
        self.penalty = penalty
        self.penalty_total = sum(penalty)
        self.rewards = [value - loss for value, loss in zip(weight, penalty)]
        self.masks = masks
        self._table = None
        self._memo = {}
        self._hop_limit = None
        # Dense arrays cheaply cover native integer clocks with no ng memory. A
        # sparse store is needed for large fractional-clock denominators.
        if (not any(masks) and network.graph.limit <= 10000
                and max(map(abs, self.rewards)) <= (2**61) // (network.graph.limit + 1)):
            self._dense()
        else:
            fastest = min((duration for edges in network.edges for _, duration, _, _ in edges),
                          default=network.graph.limit + 1)
            # A fine clock can make a short relaxed cycle repeat billions of
            # times. Limiting its hops to the longest elementary core keeps
            # every original candidate while preventing that expansion.
            if network.graph.limit // fastest > 300:
                self._hop_limit = len(network.nodes) - 1

    def _dense(self):
        network = self.network
        limit = network.graph.limit
        missing = -(2**62)
        first = [array("q", [missing]) * (limit - network.depart[v] + 1) if v in network.nodes else ()
                 for v in range(network.graph.n)]
        second = [row[:] for row in first]
        through = [array("i", [-1]) * len(row) for row in first]
        self._table = first, second, through, missing
        # Edge cost and finish threshold are already sorted. Destination arrays
        # are evaluated at lower budgets because internal clocks are positive.
        inbound = {
            v: [(need, duration, dest, self.rewards[dest], first[dest], second[dest], through[dest])
                for need, duration, dest, _ in network.edges[v]]
            for v in network.nodes
        }
        for remaining in range(limit + 1):
            for node in network.nodes:
                if not network.finish[node] <= remaining < len(first[node]):
                    continue
                best = 0 if network.can_end(node, remaining) else missing
                alternative = missing
                best_dest = -1
                for need, duration, dest, reward, f, s, t in inbound[node]:
                    if need > remaining:
                        break
                    after = remaining - duration
                    value = s[after] if t[after] == node else f[after]
                    if value == missing:
                        continue
                    value += reward
                    if value > best:
                        best, alternative, best_dest = value, best, dest
                    elif value > alternative:
                        alternative = value
                first[node][remaining], second[node][remaining], through[node][remaining] = (
                    best, alternative, best_dest)

    def suffix(self, remaining, node, remembered, previous, hops=None):
        if self._table is not None:
            first, second, through, missing = self._table
            value = (second if through[node][remaining] == previous else first)[node][remaining]
            return None if value == missing else value
        if hops is None:
            hops = self._hop_limit
        best, alternative, best_dest = self._sparse(remaining, node, remembered, hops)
        return alternative if previous == best_dest else best

    def _sparse(self, remaining, node, remembered, hops):
        key = remaining, node, remembered, hops
        if key in self._memo:
            return self._memo[key]
        network = self.network
        best = 0 if network.can_end(node, remaining) else None
        alternative = None
        best_dest = -1
        forward_memory = remembered | (1 << node)
        edges = network.edges[node] if hops != 0 else ()
        for need, duration, dest, bit in edges:
            if need > remaining:
                break
            if remembered & bit:
                continue
            value = self.suffix(remaining - duration, dest, forward_memory & self.masks[dest], node,
                                hops - 1 if hops is not None else None)
            if value is None:
                continue
            value += self.rewards[dest]
            if best is None or value > best:
                best, alternative, best_dest = value, best, dest
            elif alternative is None or value > alternative:
                alternative = value
        self._memo[key] = best, alternative, best_dest
        return best, alternative, best_dest

    def global_bound(self):
        network = self.network
        limit = network.graph.limit
        best = 0
        for root in network.roots:
            tail = self.suffix(limit - network.depart[root], root, 0, 0)
            if tail is not None:
                best = max(best, self.penalty_total + self.rewards[root] + tail)
        return best


def parse_price(graph, proof):
    a = integer(proof["a"], "supply coefficient", 1)
    b = integer(proof["b"], "population coefficient", 1)
    bound = integer(proof["B"], "net route-price bound")
    rent = tuple(integer(x, "station rent") for x in proof["rent"])
    require(len(rent) == graph.n and rent[0] == 0, "invalid rent array or depot rent")
    return a, b, rent, bound


def sector_interval(raw):
    require(isinstance(raw, (list, tuple)) and len(raw) == 4, "invalid half-angle endpoints")
    lo_num, lo_den, hi_num, hi_den = raw
    lo = Fraction(integer(lo_num, "half-angle lower numerator"), integer(lo_den, "half-angle lower denominator", 1))
    hi = Fraction(integer(hi_num, "half-angle upper numerator"), integer(hi_den, "half-angle upper denominator", 1))
    require(0 <= lo <= hi <= 1, "half-angle sector outside [0,1] or reversed")
    return lo, hi


def _cosine(half_tangent):
    square = half_tangent * half_tangent
    return (1 - square) / (1 + square)


def _sine(half_tangent):
    return 2 * half_tangent / (1 + half_tangent * half_tangent)


def _sector_wage(norm_square, projection, cosine, sine):
    residual = norm_square - projection * projection
    assert residual >= 0
    # For integer m, comparing the true positive radical to integer m is
    # equivalent to comparing its integer ceiling to m.
    radical = ceil_sqrt(residual * (sine.numerator * cosine.denominator)**2)
    numerator = cosine.numerator * projection * sine.denominator + radical
    denominator = cosine.denominator * sine.denominator
    return min(ceil_sqrt(norm_square), -(-numerator // denominator))


def _rounds(graph, oracle, positive_weight):
    require(oracle["kind"] == "original-arc-ng-v1", "unsupported route-price evidence")
    require(integer(oracle["positive_bound"], "positive-part price bound") == positive_weight,
            "positive-part price bound differs from the original data")
    rounds = oracle["rounds"]
    active = oracle["active_round"]
    require(active is None or integer(active, "active price round") < len(rounds),
            "active round does not exist")
    options = []
    for index, row in enumerate(rounds):
        penalties = tuple(integer(x, "relaxed repeat penalty") for x in row["lambda"])
        neighborhood = row["neighborhoods"]
        require(len(penalties) == len(neighborhood) == graph.n and not penalties[0] and not neighborhood[0],
                "invalid relaxation penalties or neighborhoods")
        masks = []
        for node, adjacent in enumerate(neighborhood):
            ids = [station(graph, v) for v in adjacent]
            require(node not in ids and len(ids) == len(set(ids)), "invalid repeated or self neighborhood node")
            masks.append(sum(1 << v for v in ids))
        options.append((integer(row["bound"], "relaxation bound"), index != active, index,
                        penalties, tuple(masks)))
    return sorted(options)


class PriceReplay:
    def __init__(self, network, a, b, rent, oracle, cache=None, *, metric="linear",
                 covered_sector=None, native=None):
        self.network = network
        require(metric in ("linear", "norm", "sector"), f"unknown route-price metric {metric!r}")
        require(oracle.get("metric", "linear") == metric, "oracle and proof metrics differ")
        self.metric = metric
        self.covered_sector = covered_sector
        self.discriminant = 4 * a * b
        self.a, self.b = a, b
        self.rent = rent
        self.weight = tuple(a * s + b * h - p
                            for s, h, p in zip(network.graph.supply, network.graph.population, rent))
        self.positive = tuple(max(0, x) for x in self.weight)
        self.relaxation = None
        self.cap = sum(self.positive[v] for v in network.nodes)
        self.options = _rounds(network.graph, oracle, sum(self.positive))
        self.cache = cache
        self.native = native
        self.native_calls = 0
        self.states = 0
        self._norms = {}
        self._profiles = {}
        self.wage_sector = None
        if metric == "sector":
            self.wage_sector = sector_interval(oracle["sector"])
            expected = covered_sector if covered_sector is not None else (Fraction(0), Fraction(1))
            lo, hi = self.wage_sector
            require(lo <= expected[0] and expected[1] <= hi, "oracle sector does not cover the certified leaf")
            self.cosine, self.sine = _cosine(lo), _sine(hi)

    def _signature(self, path):
        graph = self.network.graph
        return tuple((graph.supply[v], graph.population[v]) for v in path
                     if graph.supply[v] or graph.population[v])

    def _profile(self, path, roles):
        if roles not in self._profiles:
            self._profiles[roles] = unlimited_profile(roles)
        return self._profiles[roles]

    def _projection(self, profile):
        return 2 * sum(min(self.a * quantity, self.b * people) for quantity, people in profile)

    def wage(self, path):
        """Independent uncapped profile wage; the linear wage bounds it on every path."""
        if self.metric == "linear":
            graph = self.network.graph
            return sum(self.a * graph.supply[v] + self.b * graph.population[v] for v in path)
        roles = self._signature(path)
        if roles not in self._norms:
            profile = self._profile(path, roles)
            norm_square = self.discriminant * inner_product(profile, profile)
            if self.metric == "sector":
                wage = _sector_wage(norm_square, self._projection(profile), self.cosine, self.sine)
            else:
                wage = ceil_sqrt(norm_square)
            self._norms[roles] = wage
        return self._norms[roles]

    def fleet_in_sector(self, paths):
        if self.covered_sector is None:
            return True
        profiles = [self._profile(path, self._signature(path)) for path in paths]
        norm_square = self.discriminant * energy(profiles)
        if not norm_square:
            return True
        projection_square = sum(self._projection(profile) for profile in profiles)**2
        lo, hi = map(_cosine, self.covered_sector)
        return (projection_square * lo.denominator**2 <= norm_square * lo.numerator**2
                and norm_square * hi.numerator**2 <= projection_square * hi.denominator**2)

    def _get_relaxation(self, penalties, masks):
        key = self.network, self.weight, penalties, masks
        if self.cache is not None and self.cache and self.cache[0] == key:
            return self.cache[1]
        relaxation = Relaxation(self.network, self.weight, penalties, masks)
        if self.cache is not None:
            self.cache[:] = [key, relaxation]
        return relaxation

    def prepare(self, target, *, for_catalog=False):
        """Use the best claimed round as a hint, independent of its claimed value."""
        if self.cap <= target and not for_catalog:
            return "positive-part"
        if self.options and self.network.positive_steps:
            _, _, _, penalties, masks = self.options[0]
            self.relaxation = self._get_relaxation(penalties, masks)
            if not for_catalog and self.relaxation.global_bound() <= target:
                return "walk-relaxation"
        return None

    def cover(self, threshold):
        """Enumerate every elementary relaxed-end path at or above threshold."""
        network = self.network
        if self.cap < threshold:
            return
        relaxation = self.relaxation
        weights, positive = self.weight, self.positive
        if (self.native and relaxation
                and native_core.supports(network, weights, relaxation.penalty, relaxation.masks, threshold)):
            self.native_calls += 1

            def counted(states):
                self.states += states

            candidates = native_core.core_paths(self.native, network, weights, relaxation.penalty,
                                                relaxation.masks, threshold, counted)
            try:
                for candidate in candidates:
                    if self.metric == "linear" or self.wage(candidate) - sum(
                        self.rent[v] for v in candidate
                    ) >= threshold:
                        yield candidate
            finally:
                candidates.close()
            return
        path = []

        def extend(node, previous, remaining, visited, net, available, loss, rent_paid):
            self.states += 1
            if net + available < threshold:
                return
            if relaxation:
                tail = relaxation.suffix(remaining, node, visited & relaxation.masks[node], previous)
                if tail is None or net + tail + relaxation.penalty_total - loss < threshold:
                    return
            path.append(node)
            if (net >= threshold and network.can_end(node, remaining)
                    and (self.metric == "linear" or self.wage(path) - rent_paid >= threshold)):
                yield tuple(path)
            for need, duration, dest, bit in network.edges[node]:
                if need > remaining:
                    break
                if not (visited & bit):
                    yield from extend(dest, node, remaining - duration, visited | bit,
                                      net + weights[dest], available - positive[dest],
                                      loss + (relaxation.penalty[dest] if relaxation else 0),
                                      rent_paid + self.rent[dest])
            path.pop()

        for root in network.roots:
            yield from extend(root, 0, network.graph.limit - network.depart[root], 1 << root,
                              weights[root], self.cap - positive[root],
                              relaxation.penalty[root] if relaxation else 0, self.rent[root])
