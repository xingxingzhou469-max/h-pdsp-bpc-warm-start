"""Single-route price bounds on original arcs."""

from collections.abc import Mapping
import heapq
import json
from operator import index
import os
from pathlib import Path
import subprocess
import tempfile


_SOURCE = Path(__file__).resolve().parent / "pricing_src" / "core.cpp"
_BINARY = _SOURCE.with_name("pricing_core")
_CERT_KIND = "original-arc-ng-v1"
from graph_model import NativeRangeError

_SCORE_LIMIT = 2**60


def build_native():
    """Compile the native recurrence and search into the private pricing directory."""
    if _BINARY.exists() and _BINARY.stat().st_mtime_ns >= _SOURCE.stat().st_mtime_ns:
        return _BINARY
    with tempfile.NamedTemporaryFile(prefix="pricing-build-", dir=_SOURCE.parent, delete=False) as tmp:
        output = Path(tmp.name)
    try:
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-DNDEBUG",
             str(_SOURCE), "-o", str(output)],
            check=True,
            capture_output=True,
            text=True,
        )
        output.replace(_BINARY)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"native pricing compilation failed: {error.stderr}") from error
    finally:
        output.unlink(missing_ok=True)
    return _BINARY


def _field(graph, name):
    return graph[name] if isinstance(graph, Mapping) else getattr(graph, name)


def _distances(cost, limit, reverse):
    distances = [limit + 1] * len(cost)
    links = [-1] * len(cost)
    distances[0] = 0
    queue = [(0, 0)]
    while queue:
        distance, u = heapq.heappop(queue)
        if distance != distances[u]:
            continue
        for v in range(1, len(cost)):
            if v == u:
                continue
            edge = cost[v][u] if reverse else cost[u][v]
            new_distance = distance + edge
            if new_distance < distances[v]:
                distances[v] = new_distance
                links[v] = u
                heapq.heappush(queue, (new_distance, v))
    return distances, links


class _Problem:
    def __init__(self, graph, a, b, pi):
        self.a, self.b = index(a), index(b)
        self.limit = index(_field(graph, "limit"))
        self.supply = [index(value) for value in _field(graph, "supply")]
        self.population = [index(value) for value in _field(graph, "population")]
        service = [index(value) for value in _field(graph, "service")]
        travel = [[index(value) for value in row] for row in _field(graph, "travel")]
        self.pi = [index(value) for value in pi]
        self.n = len(self.supply)
        if self.a <= 0 or self.b <= 0:
            raise ValueError("a and b must be positive")
        if not 0 <= self.limit < 2**29 or self.n >= 2**29:
            raise NativeRangeError("root linear pricing exceeds the native clock or station range")
        if self.n == 0 or not (
            len(self.population) == len(service) == len(self.pi) == len(travel) == self.n
            and all(len(row) == self.n for row in travel)
        ):
            raise ValueError("graph arrays and rents must use the same depot-inclusive indexing")
        if min(self.supply + self.population + service + self.pi) < 0 or any(
            min(row) < 0 for row in travel
        ):
            raise ValueError("supply, population, service, travel and rents must be nonnegative")
        self.stock = [self.a * s for s in self.supply]
        self.people = [self.b * h for h in self.population]
        if sum(self.stock) + sum(self.people) >= _SCORE_LIMIT:
            raise NativeRangeError("root linear gross score exceeds the native signed range")
        self.reward = [
            s + h - rent for s, h, rent in zip(self.stock, self.people, self.pi)
        ]
        self.reward[0] = 0
        self.positive_bound = sum(max(0, reward) for reward in self.reward)
        self.cost = [
            [
                min(self.limit + 1, edge + service[v])
                for v, edge in enumerate(row)
            ]
            for row in travel
        ]
        self.start_time, self.prefix_link = _distances(self.cost, self.limit, reverse=False)
        self.return_time, self.suffix_link = _distances(self.cost, self.limit, reverse=True)

    def parameters(self, neighborhoods):
        neighborhoods = (
            [[] for _ in range(self.n)] if neighborhoods is None
            else [[index(v) for v in row] for row in neighborhoods]
        )
        if len(neighborhoods) != self.n or neighborhoods[0]:
            raise ValueError("neighborhoods must include an empty depot row")
        for u, row in enumerate(neighborhoods):
            if len(row) > 8 or len(set(row)) != len(row) or any(
                v == u or not 1 <= v < self.n for v in row
            ):
                raise ValueError("a neighborhood needs at most eight distinct nondepot neighbors")
        term_bound = max(abs(value) for value in self.reward) + self.positive_bound
        if term_bound * (self.limit + 2 * self.n + 2) >= _SCORE_LIMIT:
            raise NativeRangeError("root linear route score exceeds the native signed range")
        return neighborhoods

    def native_input(self, milliseconds, node_limit, route_limit, neighborhoods):
        header = f"{milliseconds} {node_limit} {route_limit}"
        nodes = [
            f"{p} {q} {int(bool(s))} {int(bool(h))} {reward}"
            for p, q, s, h, reward in zip(
                self.start_time, self.return_time, self.stock, self.people, self.reward
            )
        ]
        costs = [" ".join(map(str, row)) for row in self.cost]
        memory = [" ".join(map(str, [len(row), *row])) for row in neighborhoods]
        return "\n".join([header, f"{self.n} {self.limit}", *nodes, *costs, *memory]) + "\n"

    def materialize(self, core):
        prefix = [core[0]]
        while prefix[-1] != 0:
            prefix.append(self.prefix_link[prefix[-1]])
        prefix.reverse()
        suffix = [core[-1]]
        while suffix[-1] != 0:
            suffix.append(self.suffix_link[suffix[-1]])
        return {"walk": prefix[:-1] + core + suffix[1:]}

    def result(self, native):
        routes = [self.materialize(core) for core in native["cores"]]
        cert = {
            "kind": _CERT_KIND,
            "metric": "linear",
            "positive_bound": self.positive_bound,
            "rounds": native["rounds"],
            "active_round": native["active_round"],
            "exhausted": native["exhausted"],
            "search_nodes": native["search_nodes"],
            "frontier_bound": native["frontier_bound"],
        }
        return routes, cert


def price(g, a, b, pi, *, seconds, neighborhoods, node_limit, max_routes):
    """Bound the best elementary core's linear net price, with idle score zero."""
    if not 0 <= seconds <= 86400 or not 0 <= node_limit < 2**62 or not 0 < max_routes < 2**30:
        raise ValueError("invalid native pricing budget")
    problem = _Problem(g, a, b, pi)
    packet = problem.native_input(int(seconds * 1000), node_limit, max_routes,
                                  problem.parameters(neighborhoods))
    result = subprocess.run([str(build_native())], input=packet, check=True, capture_output=True, text=True)
    native = json.loads(result.stdout)
    routes, cert = problem.result(native)
    return dict(bound=native["bound"], routes=routes, complete=cert["exhausted"], cert=cert)
