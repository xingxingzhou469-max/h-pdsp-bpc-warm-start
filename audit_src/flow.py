"""Independent original-arc verification of clipped-flow support rows."""

from math import gcd

from . import native as native_core
from .original import integer, require, station
from .pricing import Relaxation


def triple_charges(graph, entries):
    require(isinstance(entries, (list, tuple)), "invalid three-site charges")
    taxes = []
    for row in entries:
        require(isinstance(row, (list, tuple)) and len(row) == 4, "invalid three-site charge")
        nodes = tuple(sorted(station(graph, v) for v in row[:3]))
        require(len(set(nodes)) == 3, "three-site charge requires distinct stations")
        taxes.append((*nodes, integer(row[3], "three-site charge")))
    return tuple(sorted(taxes))


def charge_masks(graph, triples):
    by_vertex = [[] for _ in range(graph.n)]
    for a, b, c, fee in triples:
        for v, x, y in ((a, b, c), (b, a, c), (c, a, b)):
            by_vertex[v].append(((1 << x) | (1 << y), fee))
    return by_vertex


class FlowReplay:
    def __init__(self, network, row, rent, oracle, native=None, triples=()):
        self.network = network
        self.row = row
        self.rent = rent
        self.native = native
        self.num, self.den, self.a, self.b, self.w = row
        graph = network.graph
        self.triples = triples
        self.charge_masks = charge_masks(graph, triples)
        self.station_sum = oracle["bound_kind"] == "station-sum"
        require(oracle["bound_kind"] in ("time-dp", "station-sum"), "unsupported contact clock bound")
        self.base = tuple(self.a * s + self.b * h - p
                          for s, h, p in zip(graph.supply, graph.population, rent))
        scale = 256
        require(isinstance(oracle["directions"], (list, tuple)), "invalid clipped-flow directions")
        directions = [_direction(x, scale) for x in oracle["directions"]]
        require(directions and len(set(directions)) == len(directions), "invalid clipped-flow directions")
        divisor = gcd(scale, *directions)
        self.scale = scale // divisor
        directions = [j // divisor for j in directions]
        neighborhoods = oracle.get("neighborhoods", [None] * len(directions))
        require(isinstance(neighborhoods, (list, tuple)) and len(neighborhoods) == len(directions),
                "clipped-flow directions and neighborhoods differ")
        self.directions = []
        self.bounds = None
        for j, declared in zip(directions, neighborhoods):
            score = tuple(self.scale * base + self.w * (j * self.den * s + (self.scale - j) * self.num * h)
                          for base, s, h in zip(self.base, graph.supply, graph.population))
            require(declared is None or (isinstance(declared, (list, tuple)) and
                    all(isinstance(row, (list, tuple)) for row in declared)),
                    "invalid clipped-flow neighborhood rows")
            memory = None
            if declared is None or declared:
                masks = [0] * graph.n
                if declared is not None:
                    require(len(declared) == graph.n and not declared[0], "invalid clipped-flow neighborhood rows")
                    for vertex, neighbors in enumerate(declared):
                        entries = [station(graph, node) for node in neighbors]
                        require(vertex not in entries and len(set(entries)) == len(entries),
                                "duplicate or self clipped-flow neighborhood station")
                        masks[vertex] = sum(1 << v for v in entries)
                memory = tuple(masks)
            self.directions.append((j, score, memory))
        self.states = 0
        self.native_calls = 0

    def _python_bounds(self):
        network = self.network
        if self.bounds is None:
            self.bounds = []
            for j, score, memory in self.directions:
                savings = tuple(max(0, value) for value in score)
                relax = None
                if memory is not None and network.positive_steps:
                    relax = Relaxation(network, score, (0,) * network.graph.n, memory)
                self.bounds.append((self.w * j, savings, relax, sum(savings[v] for v in network.nodes)))
        return self.bounds

    def advance(self, vertex, stock):
        graph = self.network.graph
        stock += self.den * graph.supply[vertex]
        delivery = min(stock, self.num * graph.population[vertex])
        return stock - delivery, delivery

    def static_bound(self):
        return min(sum(max(0, w[v]) for v in self.network.nodes) // self.scale
                   for _, w, _ in self.directions)

    def extra_fee(self, vertex, used):
        return sum(fee for pair, fee in self.charge_masks[vertex] if (pair & used).bit_count() == 1)

    def cover(self, threshold):
        graph, network = self.network.graph, self.network
        if self.native and native_core.supports_flow(network, self.row, self.rent, self.directions, threshold,
                                                     self.scale, self.triples):
            self.native_calls += 1

            def counted(states):
                self.states += states

            source = native_core.flow_paths(self.native, network, self.row, self.rent,
                                            self.directions, threshold, counted, self.scale, self.triples)
            try:
                for candidate in source:
                    stock = served = 0
                    fees = used = 0
                    for node in candidate:
                        stock, picked = self.advance(node, stock)
                        served += picked
                        fees += self.extra_fee(node, used)
                        used |= 1 << node
                    net = sum(self.base[node] for node in candidate) + self.w * served - fees
                    require(net >= threshold, "independent native clipped-flow path score differs")
                    yield candidate
            finally:
                source.close()
            return
        bounds = self._python_bounds()
        path = []

        def children(v, remaining, used, base, stock, served, available):
            for need, duration, dest, bit in network.edges[v]:
                if need > remaining:
                    break
                if not (used & bit):
                    new_stock, quantity = self.advance(dest, stock)
                    yield (dest, v, remaining - duration, used | bit,
                           base + self.base[dest] - self.extra_fee(dest, used), new_stock, served + quantity,
                           tuple(room - bound[1][dest] for room, bound in zip(available, bounds)))

        pending = [(
            (start, 0, graph.limit - network.depart[start], 1 << start, self.base[start],
             *self.advance(start, 0), tuple(bound[3] - bound[1][start] for bound in bounds))
            for start in network.roots
        )]
        while pending:
            state = next(pending[-1], None)
            if state is None:
                pending.pop()
                if path:
                    path.pop()
                continue
            v, previous, remaining, used, base, stock, served, available = state
            self.states += 1
            net = base + self.w * served
            prefix = self.scale * net
            for (load_price, _, relax, _), tail in zip(bounds, available):
                if relax is not None:
                    value = relax.suffix(remaining, v, used & relax.masks[v], previous)
                    if value is None:
                        break
                    tail = min(tail, value)
                if prefix + load_price * stock + tail < self.scale * threshold:
                    break
            else:
                path.append(v)
                if net >= threshold and network.can_end(v, remaining):
                    yield tuple(path)
                pending.append(children(v, remaining, used, base, stock, served, available))


def _direction(value, scale):
    value = integer(value, "clipped-flow direction")
    require(value <= scale, "clipped-flow direction outside its interpolation interval")
    return value


def reprice_flow(network, proof, cache=None):
    graph = network.graph
    require(isinstance(proof["row"], (list, tuple)), "invalid clipped-flow row")
    raw = tuple(proof["row"])
    require(len(raw) == 5 and all(type(x) is int for x in raw), "invalid clipped-flow row")
    num, den, _, _, w = raw
    require(num > 0 and den > 0 and w > 0, "invalid clipped-flow threshold or coefficient")
    require(isinstance(proof["pi"], (list, tuple)), "invalid shape rents")
    rent = tuple(integer(x, "shape station rent") for x in proof["pi"])
    require(len(rent) == graph.n and rent[0] == 0, "invalid shape rents or depot rent")
    bound = proof["B"]
    require(type(bound) is int, "invalid shape price maximum")
    oracle = proof["oracle"]
    triple = triple_charges(graph, proof.get("triples", ()))
    require(isinstance(oracle, dict) and oracle["kind"] == "original-arc-contact-v1",
            "unsupported clipped-flow oracle")
    for name, expected in (("row", raw), ("pi", rent)):
        if name in oracle:
            require(isinstance(oracle[name], (list, tuple)), f"invalid clipped-flow oracle {name}")
            declared = tuple(oracle[name])
            require(all(type(x) is int for x in declared) and declared == expected,
                    f"clipped-flow oracle {name} differs from proof")
    if "search_nodes" in oracle:
        integer(oracle["search_nodes"], "clipped-flow search nodes")
    if "complete" in oracle:
        require(type(oracle["complete"]) is bool, "invalid clipped-flow completion flag")
    total = sum(rent) + sum(fee for _, _, _, fee in triple) + graph.vehicles * max(0, bound)
    if "total" in proof:
        require(type(proof["total"]) is int and proof["total"] == total, "shape total differs from original units")
    native = cache.get("native_flow") if cache is not None else None
    replay = FlowReplay(network, raw, rent, oracle, native, triple)
    key = ("shape-price", network, raw, rent, triple, bound)
    if cache is None or key not in cache:
        if not replay.station_sum or replay.static_bound() > bound:
            violation = next(replay.cover(bound + 1), None)
            require(violation is None, f"shape route-price violation at {violation}")
        if cache is not None:
            cache[key] = True
    return raw, rent, bound, total
