"""Original-graph fleet incumbent and shared route pool for exact search."""

from collections.abc import Mapping
import ctypes as c
from functools import lru_cache
from math import gcd, isfinite
from operator import index
import os
from pathlib import Path
import subprocess
import tempfile
from weakref import finalize

_SOURCE = Path(__file__).resolve().parent / "primal_src" / "search.cpp"
_BINARY = _SOURCE.with_name("search.so")
_INT_PTR = c.POINTER(c.c_int)
_WIDE_PTR = c.POINTER(c.c_int64)
_PRICE_PTR = c.POINTER(c.c_double)
_TIME_TEST = c.CFUNCTYPE(c.c_int, _INT_PTR, c.c_int)
_CANDIDATE = c.CFUNCTYPE(None, _INT_PTR, c.c_int)


def build_native():
    """Build the independent C++ search library when its source changes."""
    if _BINARY.exists() and _BINARY.stat().st_mtime_ns >= _SOURCE.stat().st_mtime_ns:
        return _BINARY
    with tempfile.NamedTemporaryFile(prefix="primal-build-", dir=_SOURCE.parent, delete=False) as tmp:
        output = Path(tmp.name)
    try:
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC",
             str(_SOURCE), "-o", str(output)],
            check=True, capture_output=True, text=True,
        )
        output.replace(_BINARY)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"native fleet search compilation failed: {error.stderr}") from error
    finally:
        output.unlink(missing_ok=True)
    return _BINARY


@lru_cache(maxsize=1)
def _library():
    lib = c.CDLL(str(build_native()))
    declarations = {
        "primal_new": (c.c_void_p, c.c_int, c.c_int, c.c_int64, c.c_int64,
                       _WIDE_PTR, _WIDE_PTR, _WIDE_PTR, _TIME_TEST, _CANDIDATE),
        "primal_free": (None, c.c_void_p),
        "primal_offer": (c.c_int, c.c_void_p, _INT_PTR, c.c_int, c.c_int),
        "primal_step": (None, c.c_void_p, c.c_double, _PRICE_PTR),
        "primal_read": (c.c_int, c.c_void_p, _INT_PTR),
        "primal_seeds": (c.c_int, c.c_void_p, _INT_PTR, c.c_int, c.c_int),
    }
    for name, (result, *args) in declarations.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = args
    return lib


def _field(graph, name):
    return graph[name] if isinstance(graph, Mapping) else getattr(graph, name)


def _scaled(values):
    """Use exact common units unless the aggregate exceeds the native workspace."""
    unit = gcd(*values) or 1
    quotient = [value // unit for value in values]
    shift = max(0, sum(quotient).bit_length() - 50)
    if shift:
        quotient = [max(1, value >> shift) if value else 0 for value in quotient]
    return quotient, unit << shift, not shift


def _paths(buffer, size):
    routes = []
    cursor = 0
    while cursor < size:
        end = cursor + 1 + buffer[cursor]
        routes.append(buffer[cursor + 1:end])
        cursor = end
    return routes


def _packed(routes):
    values = []
    for route in routes:
        path = [index(node) for node in route]
        values.extend((len(path), *path))
    return (c.c_int * len(values))(*values)


class Primal:
    """Maintain an incumbent and search pool across bounded advance calls.

    Paths are depot-free station sequences. Incoming columns are checked on the
    original graph. The restricted packing and route moves supply feasible
    candidates only; the surrounding exact search owns all upper bounds.
    """

    def __init__(self, g):
        stock = [index(v) for v in _field(g, "supply")]
        people = [index(v) for v in _field(g, "population")]
        service = [index(v) for v in _field(g, "service")]
        travel = [[index(v) for v in row] for row in _field(g, "travel")]
        limit = index(_field(g, "limit"))
        capacity = index(_field(g, "capacity"))
        vehicles = index(_field(g, "vehicles"))
        self.n = n = len(stock)
        if not n or not (len(people) == len(travel) == len(service) == n
                         and all(len(row) == n for row in travel)):
            raise ValueError("primal graph arrays must use depot-inclusive indexing")
        if min([capacity, limit, vehicles, *stock, *people, *service]) < 0 or any(
            min(row) < 0 for row in travel
        ):
            raise ValueError("primal graph requires nonnegative integer data")
        if stock[0] or people[0] or service[0] or any(s and h for s, h in zip(stock, people)):
            raise ValueError("primal graph requires disjoint station roles and a zero-role depot")
        self._vehicles = min(n - 1, vehicles)
        stock = [min(v, capacity) for v in stock]
        capacity = min(capacity, sum(stock))
        (native_capacity, *native_stock), stock_unit, exact_stock = _scaled([capacity, *stock])
        native_people, people_unit, exact_people = _scaled(people)
        self._price_unit = stock_unit * people_unit
        original = [[travel[u][v] + service[v] for v in range(n)] for u in range(n)]
        bounded = [[min(limit + 1, value) for value in row] for row in original]
        time_unit = gcd(limit, *(v for row in bounded for v in row)) or 1
        clock_limit = limit // time_unit
        shift = max(0, ((n + 3) * (clock_limit + 1)).bit_length() - 61)
        native_limit = clock_limit >> shift
        native_time = [
            (value // time_unit) >> shift if value <= limit else native_limit + 1
            for row in bounded for value in row
        ]

        def original_time(path, length):
            last = 0
            elapsed = 0
            for j in range(length):
                node = path[j]
                elapsed += original[last][node]
                last = node
            return not length or elapsed + original[last][0] <= limit

        self._original_time = original_time
        self._exact_time = _TIME_TEST(original_time) if shift else _TIME_TEST()
        self._exact_best = None
        exact_callback = _CANDIDATE()
        if not (exact_stock and exact_people):
            from model import energy, route_profile

            exact_graph = dict(supply=stock, population=people, capacity=capacity)
            best = self._exact_best = {"score": 0, "routes": [], "error": None}

            def score_fleet(buffer, length):
                try:
                    paths = _paths(buffer, length)
                    score = energy(atom for path in paths for atom in route_profile(exact_graph, path))
                    if score > best["score"]:
                        best.update(score=score, routes=paths)
                except Exception as error:
                    best["error"] = error

            exact_callback = _CANDIDATE(score_fleet)
        self._exact_callback = exact_callback
        self._lib = _library()
        self._state = self._lib.primal_new(
            n, self._vehicles, native_limit, native_capacity,
            (c.c_int64 * n)(*native_stock), (c.c_int64 * n)(*native_people),
            (c.c_int64 * (n*n))(*native_time), self._exact_time, exact_callback,
        )
        self._close = finalize(self, self._lib.primal_free, self._state)

    def _validated(self, routes):
        valid = []
        for route in routes:
            path = [index(node) for node in route]
            if len(path) != len(set(path)) or any(not 0 < node < self.n for node in path):
                raise ValueError("primal column has invalid or repeated stations")
            if not self._original_time(path, len(path)):
                raise ValueError("primal column exceeds the original route time limit")
            if path:
                valid.append(path)
        return valid

    def offer_fleet(self, routes):
        """Validate and offer a complete, station-disjoint incumbent candidate."""
        packed = _packed(self._validated(routes))
        if not self._lib.primal_offer(self._state, packed, len(packed), 1):
            raise ValueError("primal fleet violates station disjointness or vehicle count")

    def advance(self, seconds, columns=(), prices=None):
        """Import routes and return the best fleet found so far, using the given time slice."""
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("primal search duration must be finite and nonnegative")
        routes = self._validated(columns)
        if routes:
            packed = _packed(routes)
            if not self._lib.primal_offer(self._state, packed, len(packed), 0):
                raise ValueError("original graph column could not enter primal search")
        if prices is None:
            prices = [0] * self.n
        if len(prices) != self.n:
            raise ValueError("primal prices must include depot slot 0")
        max_price = 10**30 * self._price_unit
        native_prices = [max(-max_price, min(max_price, index(p))) / self._price_unit for p in prices]
        self._lib.primal_step(self._state, float(seconds), (c.c_double * self.n)(*native_prices))
        if self._exact_best is not None:
            if self._exact_best["error"] is not None:
                raise self._exact_best["error"]
            return [route.copy() for route in self._exact_best["routes"]]
        buffer = (c.c_int * (self.n + self._vehicles))()
        return _paths(buffer, self._lib.primal_read(self._state, buffer))

    def seeds(self, limit=32, forbidden=()):
        """Return known routes for original-graph repricing, optionally avoiding stations."""
        limit = index(limit)
        if limit <= 0:
            return []
        blocked = set(forbidden)
        capacity = min(limit, 4200 + self._vehicles)
        if blocked:
            capacity = 4200 + self._vehicles
        buffer = (c.c_int * (self.n * capacity))()
        size = self._lib.primal_seeds(self._state, buffer, len(buffer), capacity)
        routes = _paths(buffer, size)
        if self._exact_best is not None:
            exact = self._exact_best["routes"]
            known = {tuple(path) for path in exact}
            routes = [*exact, *(path for path in routes if tuple(path) not in known)]
        return [route for route in routes if blocked.isdisjoint(route)][:limit]
