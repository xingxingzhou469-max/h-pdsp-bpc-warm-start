"""Independent original-arc replay of route price bounds and threshold sets."""

from array import array
from heapq import heapify, heappop, heappush

from . import native as native_core
from .original import integer, require, station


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
        memo = self._memo
        if key in memo:
            return memo[key]
        network = self.network

        def frame(state):
            remaining, node, remembered, hops = state
            best = 0 if network.can_end(node, remaining) else None
            alternative = None
            best_dest = -1
            forward_memory = remembered | (1 << node)
            edges = network.edges[node] if hops != 0 else ()
            next_hops = hops - 1 if hops is not None else None
            for need, duration, dest, bit in edges:
                if need > remaining:
                    break
                if remembered & bit:
                    continue
                child = remaining - duration, dest, forward_memory & self.masks[dest], next_hops
                child_best, child_alternative, child_dest = yield child
                value = child_alternative if node == child_dest else child_best
                if value is None:
                    continue
                value += self.rewards[dest]
                if best is None or value > best:
                    best, alternative, best_dest = value, best, dest
                elif alternative is None or value > alternative:
                    alternative = value
            return best, alternative, best_dest

        # Evaluate unresolved suffixes in postorder and resume their parents with the memoized values.
        pending = [(key, frame(key))]
        value = None
        while pending:
            state, work = pending[-1]
            try:
                child = work.send(value)
            except StopIteration as done:
                value = memo[state] = done.value
                pending.pop()
            else:
                value = memo.get(child)
                if value is None:
                    pending.append((child, frame(child)))
        return memo[key]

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
    require(isinstance(proof["rent"], (list, tuple)), "invalid rent array")
    rent = tuple(integer(x, "station rent") for x in proof["rent"])
    require(len(rent) == graph.n and rent[0] == 0, "invalid rent array or depot rent")
    oracle = proof["oracle"]
    require(isinstance(oracle, dict), "invalid linear price oracle")
    if "search_nodes" in oracle:
        integer(oracle["search_nodes"], "linear price search nodes")
    if "frontier_bound" in oracle:
        frontier = oracle["frontier_bound"]
        require(frontier is None or type(frontier) is int, "invalid linear price frontier bound")
    if "exhausted" in oracle:
        require(type(oracle["exhausted"]) is bool, "invalid linear price exhaustion flag")
    return a, b, rent, bound


def _rounds(graph, oracle, positive_weight):
    require(oracle["kind"] == "original-arc-ng-v1", "unsupported route-price evidence")
    require(integer(oracle["positive_bound"], "positive-part price bound") == positive_weight,
            "positive-part price bound differs from the original data")
    rounds = oracle["rounds"]
    require(isinstance(rounds, (list, tuple)), "invalid price rounds")
    active = oracle["active_round"]
    require(active is None or integer(active, "active price round") < len(rounds),
            "active round does not exist")
    options = []
    for index, row in enumerate(rounds):
        require(isinstance(row, dict) and isinstance(row["lambda"], (list, tuple)),
                "invalid price round or relaxation penalties")
        penalties = tuple(integer(x, "relaxed repeat penalty") for x in row["lambda"])
        neighborhood = row["neighborhoods"]
        require(isinstance(neighborhood, (list, tuple)) and
                all(isinstance(adjacent, (list, tuple)) for adjacent in neighborhood),
                "invalid relaxation neighborhoods")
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
    def __init__(self, network, a, b, rent, oracle, cache=None, *, native=None):
        self.network = network
        require(oracle.get("metric", "linear") == "linear", "expected a linear price oracle")
        self.weight = tuple(a * s + b * h - p
                            for s, h, p in zip(network.graph.supply, network.graph.population, rent))
        self.positive = tuple(max(0, x) for x in self.weight)
        self.relaxation = None
        self.relaxation_spec = None
        self.cap = sum(self.positive[v] for v in network.nodes)
        self.options = _rounds(network.graph, oracle, sum(self.positive))
        self.cache = cache
        self.native = native
        self.native_calls = 0
        self.states = 0

    def _get_relaxation(self, penalties, masks):
        key = self.network, self.weight, penalties, masks
        if self.cache is not None and self.cache and self.cache[0] == key:
            return self.cache[1]
        relaxation = Relaxation(self.network, self.weight, penalties, masks)
        if self.cache is not None:
            self.cache[:] = [key, relaxation]
        return relaxation

    def prepare(self, target):
        """Use the best claimed round as a hint, independent of its claimed value."""
        if self.cap <= target:
            return "positive-part"
        if self.options and self.network.positive_steps:
            _, _, _, penalties, masks = self.options[0]
            self.relaxation_spec = penalties, masks
            # The independent native enumerator builds its own exact suffix table.
            if self.native and native_core.supports(self.network, self.weight, penalties, masks, target+1):
                return None
            self.relaxation = self._get_relaxation(penalties, masks)
            if self.relaxation.global_bound() <= target:
                return "walk-relaxation"
        return None

    def cover(self, threshold):
        """Enumerate every elementary relaxed-end path at or above threshold."""
        network = self.network
        if self.cap < threshold:
            return
        weights, positive = self.weight, self.positive
        spec = self.relaxation_spec
        if self.native and spec and native_core.supports(network, weights, *spec, threshold):
            penalties, masks = spec
            self.native_calls += 1

            def counted(states):
                self.states += states

            candidates = native_core.core_paths(self.native, network, weights, penalties,
                                                masks, threshold, counted)
            try:
                yield from candidates
            finally:
                candidates.close()
            return
        relaxation = self.relaxation
        if relaxation is None and spec is not None:
            relaxation = self.relaxation = self._get_relaxation(*spec)
        path = []

        def children(node, remaining, visited, net, available, loss):
            for need, duration, dest, bit in network.edges[node]:
                if need > remaining:
                    break
                if not (visited & bit):
                    yield (dest, node, remaining - duration, visited | bit,
                           net + weights[dest], available - positive[dest],
                           loss + (relaxation.penalty[dest] if relaxation else 0))

        pending = [(
            (root, 0, network.graph.limit - network.depart[root], 1 << root,
             weights[root], self.cap - positive[root], relaxation.penalty[root] if relaxation else 0)
            for root in network.roots
        )]
        while pending:
            state = next(pending[-1], None)
            if state is None:
                pending.pop()
                if path:
                    path.pop()
                continue
            node, previous, remaining, visited, net, available, loss = state
            self.states += 1
            if net + available < threshold:
                continue
            if relaxation:
                tail = relaxation.suffix(remaining, node, visited & relaxation.masks[node], previous)
                if tail is None or net + tail + relaxation.penalty_total - loss < threshold:
                    continue
            path.append(node)
            if net >= threshold and network.can_end(node, remaining):
                yield tuple(path)
            pending.append(children(node, remaining, visited, net, available, loss))
