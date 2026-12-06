"""Single-route price bounds and complete threshold catalogues on original arcs."""

from collections.abc import Mapping
import heapq
import json
from math import isqrt
from operator import index
import os
from pathlib import Path
import subprocess
import tempfile


_SOURCE = Path(__file__).resolve().parent / "pricing_src" / "core.cpp"
_BINARY = _SOURCE.with_name("pricing_core")
_CERT_KIND = "original-arc-ng-v1"
_SCORE_LIMIT = 2**60
_SECTOR_DEN_LIMIT = 2**16
_FULL_SECTOR = (0, 1, 1, 1)


def _sector_spec(sector):
    if sector is None:
        raise ValueError("metric='sector' requires rational half-angle endpoints")
    spec = tuple(index(value) for value in sector)
    if len(spec) != 4:
        raise ValueError("sector must provide two numerator-denominator pairs")
    z0, d0, z1, d1 = spec
    if not (
        0 <= z0 <= d0 <= _SECTOR_DEN_LIMIT and 0 <= z1 <= d1 <= _SECTOR_DEN_LIMIT
        and d0 > 0 and d1 > 0 and z0 * d1 <= z1 * d0
    ):
        raise ValueError("sector endpoints must be ordered in [0,1] with denominators <= 65536")
    return spec


def _sector_terms(sector):
    z0, d0, z1, d1 = sector
    cosine_num, cosine_den = d0 * d0 - z0 * z0, d0 * d0 + z0 * z0
    sine_num, sine_den = 2 * z1 * d1, d1 * d1 + z1 * z1
    return cosine_num * sine_den, sine_num * cosine_den, cosine_den * sine_den


def _ceil_sqrt(square):
    root = isqrt(square)
    return root + (root * root < square)


def _sector_wage(square, projection, terms):
    perpendicular = square - projection * projection
    if perpendicular < 0:
        raise ValueError("sector projection exceeds its norm")
    cosine, sine, den = terms
    offset = cosine * projection
    cap = (offset + sine * _ceil_sqrt(perpendicular) + den - 1) // den
    wage = min(cap, _ceil_sqrt(square))
    if wage > 0:
        below = (wage - 1) * den - offset
        if below >= 0 and below * below >= sine * sine * perpendicular:
            return wage - 1
    return wage


def sector_wage(a, b, energy, projection, sector):
    """Return the integer gross sector wage from E_infty and p=2*a*D_infty(b/a)."""
    a, b, energy, projection = map(index, (a, b, energy, projection))
    if a <= 0 or b <= 0 or energy < 0 or projection < 0:
        raise ValueError("sector pricing needs positive coefficients and nonnegative energy/projection")
    return _sector_wage(4 * a * b * energy, projection, _sector_terms(_sector_spec(sector)))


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
    def __init__(self, graph, a, b, pi, metric, sector):
        self.a, self.b = index(a), index(b)
        self.limit = index(_field(graph, "limit"))
        self.supply = [index(value) for value in _field(graph, "supply")]
        self.population = [index(value) for value in _field(graph, "population")]
        service = [index(value) for value in _field(graph, "service")]
        travel = [[index(value) for value in row] for row in _field(graph, "travel")]
        self.pi = [index(value) for value in pi]
        self.n = len(self.supply)
        if self.a <= 0 or self.b <= 0 or not 0 <= self.limit < 2**29:
            raise ValueError("a and b must be positive and the time limit must fit an integer")
        if self.n == 0 or not (
            len(self.population) == len(service) == len(self.pi) == len(travel) == self.n
            and all(len(row) == self.n for row in travel)
        ):
            raise ValueError("graph arrays and rents must use the same depot-inclusive indexing")
        if min(self.supply + self.population + service + self.pi) < 0 or any(
            min(row) < 0 for row in travel
        ):
            raise ValueError("supply, population, service, travel and rents must be nonnegative")
        if metric not in ("linear", "norm", "sector"):
            raise ValueError("metric must be linear, norm or sector")
        if sector is not None and metric != "sector":
            raise ValueError("sector endpoints require metric='sector'")
        self.metric = metric
        self.sector = _sector_spec(sector) if metric == "sector" else None
        self.sector_terms = _sector_terms(self.sector) if self.sector is not None else None
        self.stock = [self.a * s for s in self.supply]
        self.people = [self.b * h for h in self.population]
        if sum(self.stock) + sum(self.people) >= _SCORE_LIMIT:
            raise ValueError("gross score scale is too large for exact native integer pricing")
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

    def parameters(self, neighborhoods, multipliers, ng_width):
        lambda_ = [0] * self.n if multipliers is None else [index(v) for v in multipliers]
        if len(lambda_) != self.n or lambda_[0] != 0 or min(lambda_) < 0:
            raise ValueError("multipliers must be nonnegative, with zero at the depot")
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
        if not 0 <= ng_width <= 8:
            raise ValueError("ng_width must be between zero and eight")
        term_bound = max(abs(value) for value in self.reward) + max(
            max(lambda_), self.positive_bound
        )
        if term_bound * (self.limit + 2 * self.n + 2) >= _SCORE_LIMIT:
            raise ValueError("score scale is too large for exact native integer pricing")
        return neighborhoods, lambda_

    def native_input(self, mode, milliseconds, max_rounds, ng_width, node_limit, route_limit,
                     relaxed_walk_limit, threshold, neighborhoods, lambda_):
        metric_flag = {"linear": "L", "norm": "N", "sector": "S"}[self.metric]
        header = (
            f"{mode} {metric_flag} {milliseconds} {max_rounds} {ng_width} "
            f"{node_limit} {route_limit} {relaxed_walk_limit} {threshold}"
        )
        nodes = [
            f"{p} {q} {s} {h} {reward}"
            for p, q, s, h, reward in zip(
                self.start_time, self.return_time, self.stock, self.people, self.reward
            )
        ]
        costs = [" ".join(map(str, row)) for row in self.cost]
        memory = [" ".join(map(str, [len(row), *row])) for row in neighborhoods]
        sector = " ".join(map(str, self.sector or _FULL_SECTOR))
        return "\n".join(
            [header, sector, f"{self.n} {self.limit}", *nodes, *costs,
             " ".join(map(str, lambda_)), *memory]
        ) + "\n"

    def norm_terms(self, core):
        blocks = []
        pending = 0
        for u in core:
            pending += self.supply[u]
            population = self.population[u]
            if population == 0:
                continue
            stock, pending = pending, 0
            while blocks and blocks[-1][0] * population >= stock * blocks[-1][1]:
                left_stock, left_population = blocks.pop()
                stock += left_stock
                population += left_population
            blocks.append((stock, population))
        numerator = higher = projection = 0
        for stock, population in reversed(blocks):
            numerator += stock * (population + 2 * higher)
            higher += population
            projection += 2 * min(self.a * stock, self.b * population)
        return numerator, projection

    def materialize(self, core):
        prefix = [core[0]]
        while prefix[-1] != 0:
            prefix.append(self.prefix_link[prefix[-1]])
        prefix.reverse()
        suffix = [core[-1]]
        while suffix[-1] != 0:
            suffix.append(self.suffix_link[suffix[-1]])
        walk = prefix[:-1] + core + suffix[1:]
        energy, projection = self.norm_terms(core)
        square = 4 * self.a * self.b * energy
        norm = _ceil_sqrt(square)
        linear_net = sum(self.reward[v] for v in core)
        rent = sum(self.pi[v] for v in core)
        norm_net = norm - rent
        result = {
            "core": core,
            "walk": walk,
            "s": sum(self.supply[v] for v in core),
            "h": sum(self.population[v] for v in core),
            "net": norm_net if self.metric == "norm" else linear_net,
            "linear_net": linear_net,
            "norm": norm,
            "norm_net": norm_net,
            "e_infty": energy,
            "projection": projection,
            "time": sum(self.cost[u][v] for u, v in zip(walk, walk[1:])),
        }
        if self.sector_terms is not None:
            wage = _sector_wage(square, projection, self.sector_terms)
            result["sector"] = wage
            result["sector_net"] = result["net"] = wage - rent
        return result

    def result(self, native):
        routes = [self.materialize(core) for core in native["cores"]]
        cert = {
            "kind": _CERT_KIND,
            "metric": self.metric,
            "positive_bound": self.positive_bound,
            "rounds": native["rounds"],
            "active_round": native["active_round"],
            "exhausted": native["exhausted"],
            "search_nodes": native["search_nodes"],
            "frontier_bound": native["frontier_bound"],
        }
        if self.sector is not None:
            cert["sector"] = list(self.sector)
        return routes, cert


def _native(problem, mode, seconds, max_rounds, ng_width, node_limit, route_limit,
            relaxed_walk_limit, threshold, neighborhoods, multipliers):
    if seconds is None:
        milliseconds = 24 * 60 * 60 * 1000
    elif 0 <= seconds <= 24 * 60 * 60:
        milliseconds = int(seconds * 1000)
    else:
        raise ValueError("seconds must be between zero and 86400")
    if not 0 <= max_rounds < 2**30 or not 0 <= node_limit < 2**62:
        raise ValueError("invalid pricing search limit")
    if not -1 <= route_limit < 2**30 or not -_SCORE_LIMIT < threshold < _SCORE_LIMIT:
        raise ValueError("invalid route limit or pricing threshold")
    if not -1 <= relaxed_walk_limit < 2**30:
        raise ValueError("invalid relaxed walk limit")
    neighborhoods, lambda_ = problem.parameters(neighborhoods, multipliers, ng_width)
    native_input = problem.native_input(
        mode, milliseconds, max_rounds, ng_width, node_limit, route_limit, relaxed_walk_limit, threshold,
        neighborhoods, lambda_,
    )
    result = subprocess.run(
        [str(build_native())], input=native_input, check=True, capture_output=True, text=True
    )
    return json.loads(result.stdout)


def price(g, a, b, pi, *, seconds=None, max_rounds=14, ng_width=5, neighborhoods=None,
          multipliers=None, node_limit=50_000, max_routes=24, metric="linear",
          relaxed_walk_limit=4, sector=None):
    """Bound the best elementary core's net price, including the zero-price idle choice.

    Use max_rounds=1 and node_limit=0 to evaluate a fixed relaxation.
    The first relaxed walk in each certificate round attains its linear DP maximum.
    Use relaxed_walk_limit=None to keep a maximizing relaxed walk for each supplier root.
    Use metric="norm" to evaluate each elementary core by its uncapacitated PAVA norm.
    Use metric="sector" with sector=(z0_num,z0_den,z1_num,z1_den) for an angular restriction.
    """
    problem = _Problem(g, a, b, pi, metric, sector)
    max_routes = index(max_routes)
    if max_routes <= 0:
        raise ValueError("price must keep at least one witness")
    native = _native(
        problem, "P", seconds, index(max_rounds), index(ng_width), index(node_limit), max_routes,
        -1 if relaxed_walk_limit is None else index(relaxed_walk_limit), 0, neighborhoods, multipliers,
    )
    routes, cert = problem.result(native)
    return {
        "bound": native["bound"],
        "lower": max(0, routes[0]["net"]) if routes else 0,
        "route": routes[0] if routes else None,
        "routes": routes,
        "complete": cert["exhausted"],
        "cert": cert,
    }


def catalog(g, a, b, pi, threshold, *, seconds=None, max_routes=None, node_limit=None,
            pricing_certificate=None, neighborhoods=None, multipliers=None, metric="linear",
            sector=None):
    """Enumerate every elementary original-arc core whose net meets threshold."""
    problem = _Problem(g, a, b, pi, metric, sector)
    threshold = index(threshold)
    if pricing_certificate is not None and pricing_certificate["active_round"] is not None:
        if neighborhoods is not None or multipliers is not None:
            raise ValueError("supply either a pricing certificate or fixed relaxation parameters")
        best = pricing_certificate["rounds"][pricing_certificate["active_round"]]
        neighborhoods = best["neighborhoods"]
        multipliers = best["lambda"]
    native = _native(
        problem, "C", seconds, 1, 0, (2**62 - 1) if node_limit is None else index(node_limit),
        -1 if max_routes is None else index(max_routes), 4, threshold, neighborhoods, multipliers,
    )
    routes, cert = problem.result(native)
    return {
        "threshold": threshold,
        "routes": routes,
        "complete": cert["exhausted"],
        "cert": cert,
    }
