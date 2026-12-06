"""Cold ordered-flow pricing proposals and certified bounds on original arcs."""

from collections import OrderedDict
import ctypes as ct
from fractions import Fraction
from hashlib import sha256
from heapq import heappop, heappush, nlargest
from itertools import combinations
from math import gcd, isfinite
from operator import index
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from threading import RLock
from time import monotonic
from warnings import catch_warnings, filterwarnings

_SOURCE = Path(__file__).with_name("core.cpp")
_BINARY = _SOURCE.with_name("contact_core.so")
_DIRECTIONS = (0, 64, 128, 192, 256)
_SCHEMA = "original-arc-contact-v1"
_LOCK = RLock()
_LIBRARY = None
_ACTIVE_MARKER = None
_IP = ct.POINTER(ct.c_int)
_LP = ct.POINTER(ct.c_int64)


def build_native():
    """Compile the independent native quote and column-guidance routines."""
    if _BINARY.exists() and _BINARY.stat().st_mtime_ns >= _SOURCE.stat().st_mtime_ns:
        return _BINARY
    with NamedTemporaryFile(prefix="contact-build-", dir=_SOURCE.parent, delete=False) as f:
        output = Path(f.name)
    try:
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC",
             "-DNDEBUG", str(_SOURCE), "-o", str(output)],
            check=True, capture_output=True, text=True,
        )
        output.replace(_BINARY)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"contact pricing compilation failed: {error.stderr}") from error
    finally:
        output.unlink(missing_ok=True)
    return _BINARY


def native_fingerprint():
    return sha256(_SOURCE.read_bytes()).hexdigest()


def _ints(values):
    values = tuple(values)
    if any(not -(1 << 31) <= v < 1 << 31 for v in values):
        raise OverflowError("contact coefficient is outside signed 32-bit range")
    return (ct.c_int * len(values))(*values)


def _lib():
    global _LIBRARY
    if _LIBRARY is None:
        lib = ct.CDLL(str(build_native()))
        lib.setup.argtypes = [ct.c_int] * 3 + [_IP] * 4
        lib.setup.restype = None
        lib.set_triples.argtypes = [ct.c_int, _IP]
        lib.set_triples.restype = None
        lib.quote.argtypes = [_IP] + [ct.c_int] * 7 + [
            _IP, ct.c_int, ct.c_int64, ct.c_int64, ct.c_int, ct.c_int, _LP, _IP,
        ]
        lib.quote.restype = ct.c_int
        lib.columns.argtypes = [_IP] + [ct.c_int] * 7 + [ct.c_double, ct.c_int, _IP, ct.c_int]
        lib.columns.restype = ct.c_int
        _LIBRARY = lib
    return _LIBRARY


def _distance(cost, bound, *, reverse=False, origin=0, blocked=()):
    distances = [bound + 1] * len(cost)
    predecessor = [-1] * len(cost)
    distances[origin] = 0
    todo = [(0, origin)]
    while todo:
        elapsed, at = heappop(todo)
        if elapsed != distances[at]:
            continue
        for node in range(len(cost)):
            if node in blocked or node == 0 or node == at:
                continue
            nxt = elapsed + (cost[node][at] if reverse else cost[at][node])
            if nxt < distances[node]:
                distances[node] = nxt
                predecessor[node] = at
                heappush(todo, (nxt, node))
    return distances, predecessor


def _blocks(path, supply, population):
    pending, atoms = 0, []
    for v in path:
        pending += supply[v]
        h = population[v]
        if h:
            q, pending = pending, 0
            while atoms and atoms[-1][0] * h >= q * atoms[-1][1]:
                stock, people = atoms.pop()
                q, h = q + stock, h + people
            atoms.append((q, h))
    return tuple(atoms)


def _fee(mask, masks):
    return sum(charge for triple, charge in masks if (mask & triple).bit_count() >= 2)


def _ceiling(supply, people, row, rent, directions=_DIRECTIONS):
    tn, td, aa, bb, cc = row
    return min(sum(
        max(0, aa*s + bb*h + (cc*(d*td*s+(256-d)*tn*h)+255)//256 - p)
        for s, h, p in zip(supply[1:], people[1:], rent[1:])
    ) for d in directions)


def _triple_cuts(paths, terms, installed, count):
    """Find violated sets of three on the current sparse fractional support."""
    if not count:
        return []
    support = [(mask, slots, x) for (mask, slots), x in zip(paths, terms)
               if x > 1e-8]
    if not any(x < 1-1e-7 for _, _, x in support):
        return []
    pairs, triples = {}, {}
    partners = {}
    for _, slots, x in support:
        for i, j in combinations(slots, 2):
            pairs[i, j] = pairs.get((i, j), 0.0) + x
            partners.setdefault(i, set()).add(j)
        for t in combinations(slots, 3):
            triples[t] = triples.get(t, 0.0) + x

    def candidates():
        for (i, j), ij in pairs.items():
            for k in partners.get(i, set()) & partners.get(j, set()):
                t = (i, j, k)
                if t in installed:
                    continue
                amount = ij + pairs[(i, k)] + pairs[(j, k)] - 2*triples.get(t, 0.0)
                if amount > 1 + 1e-7:
                    yield amount, t

    selected, patterns = [], set()
    for _, t in nlargest(8*count, candidates()):
        mask = sum(1 << v for v in t)
        pattern = tuple(i for i, (used, _, _) in enumerate(support) if (used & mask).bit_count() >= 2)
        if pattern not in patterns:
            selected.append(t)
            patterns.add(pattern)
        if len(selected) == count:
            break
    return selected


class Contact:
    """A stateful restricted master with independently closed quote rows."""

    def __init__(self, g):
        self.g = g
        self.s = tuple(map(index, g["supply"]))
        self.h = tuple(map(index, g["population"]))
        self.n, self.k = len(self.s), index(g["vehicles"])
        self.limit = index(g["limit"])
        self.S, self.H = sum(self.s), sum(self.h)
        service = tuple(map(index, g["service"]))
        self.cost = [[min(self.limit+1, index(cost)+service[j])
                      for j, cost in enumerate(row)] for row in g["travel"]]
        self.start, self.prev = _distance(self.cost, self.limit)
        self.back, self.next = _distance(self.cost, self.limit, reverse=True)
        self.native_clock = (self.n <= 128 and max(self.S, self.H, self.limit) < 2**27 and
                             (self.limit+1)*self.n <= 500_000 and
                             (self.limit+1)*self.n*self.n <= 12_000_000 and
                             all(self.cost[u][v] > 0 for u in range(1, self.n)
                                 for v in range(1, self.n) if u != v))
        self.bank = OrderedDict()
        self.flow_cache = OrderedDict()
        self.seen_paths = set()
        self.column_keys = set()
        self.warm_triples = OrderedDict()
        self.active = set()
        self.marker = object()
        self.calls = 0

    def _parse(self, path):
        try:
            path = tuple(map(index, path))
        except TypeError:
            return ()
        if not path or len(set(path)) != len(path) or any(not 0 < v < self.n for v in path):
            return ()
        first = next((i for i, v in enumerate(path) if self.s[v]), len(path))
        last = next((i for i in range(len(path)-1, -1, -1) if self.h[path[i]]), -1)
        return path[first:last+1] if first < last else ()

    def _physical(self, path):
        walk = (0, *path, 0)
        return len(set(path)) == len(path) and sum(
            self.cost[u][v] for u, v in zip(walk, walk[1:])) <= self.limit

    def _attach(self, path):
        if self._physical(path):
            return path
        front, tail = [path[0]], [path[-1]]
        while front[-1] > 0:
            front.append(self.prev[front[-1]])
        while tail[-1] > 0:
            tail.append(self.next[tail[-1]])
        if front[-1] == tail[-1] == 0:
            walk = (*front[-2:0:-1], *path, *tail[1:-1])
            if self._physical(walk):
                return walk
        return ()

    def _add(self, path):
        if not path or path in self.bank:
            return
        if self.start[path[0]] + self.back[path[-1]] + sum(
            self.cost[u][v] for u, v in zip(path, path[1:])) > self.limit:
            return
        atoms = _blocks(path, self.s, self.h)
        mask = sum(1 << v for v in path)
        signature = mask, atoms
        if signature in self.column_keys:
            return
        self.column_keys.add(signature)
        self.bank[path] = (sum(self.s[v] for v in path), sum(self.h[v] for v in path),
                           mask, tuple(sorted(path)), atoms)
        if len(self.bank) > 18000:
            removed, (_, _, old_mask, _, old_atoms) = self.bank.popitem(last=False)
            self.column_keys.discard((old_mask, old_atoms))
            self.active.discard(removed)

    def add_paths(self, paths):
        for path in paths:
            path = self._parse(path)
            if path:
                self._add(path)

    def _native_ok(self, row, rent, triples):
        tn, td, aa, bb, cc = row
        coefficients = (*row, *rent, *(f for _, _, _, f in triples))
        magnitude = (abs(aa) * self.S + abs(bb) * self.H + cc*(td*self.S+tn*self.H)
                     + sum(rent) + sum(row[-1] for row in triples))
        return (self.native_clock and not any(abs(v) >= 2**31 for v in coefficients)
                and 512 * magnitude < 2**60 and (self.limit + self.n + 1)*magnitude < 2**60)

    def _native(self, row, rent, triples, *, seconds=None, cut=0, variant=0, keep=240):
        global _ACTIVE_MARKER
        arrays = (ct.c_int * (129*max(1, keep)))()
        info = (ct.c_int64 * 4)()
        with _LOCK:
            lib = _lib()
            if _ACTIVE_MARKER is not self.marker:
                lib.setup(self.n, self.limit, self.S, _ints(self.s), _ints(self.h),
                          _ints([0]*self.n), _ints(c for line in self.cost for c in line))
                _ACTIVE_MARKER = self.marker
            lib.set_triples(len(triples), _ints(v for t in triples for v in t))
            args = (_ints(rent), 1, 1, *row)
            if seconds is None:
                count = lib.columns(*args, self.S / self.H, variant, arrays, keep)
            else:
                millis = max(1, min(int(seconds*1000), 2**31-1))
                count = lib.quote(*args, _ints(_DIRECTIONS), len(_DIRECTIONS),
                                  cut, 2**60, millis, keep, info, arrays)
        cores = [tuple(arrays[j*129+1:j*129+1+arrays[j*129]]) for j in range(count)]
        return cores, tuple(info)

    def _take(self, cores, output):
        for core in cores:
            self._add(core)
            if core in self.seen_paths:
                continue
            path = self._attach(core)
            if path:
                output[path] = None
            self.seen_paths.add(core)
        if len(self.seen_paths) > 50000:
            self.seen_paths.clear()

    def _flow(self, paths, tn, td):
        key = tn, td
        cache = self.flow_cache.setdefault(key, {})
        self.flow_cache.move_to_end(key)
        while len(self.flow_cache) > 3:
            self.flow_cache.popitem(last=False)
        output = []
        for path in paths:
            if path not in cache:
                cache[path] = sum(min(td*q, tn*h) for q, h in self.bank[path][4])
            output.append(cache[path])
        return output

    def _suggest(self, q, h, row, deadline):
        import numpy as np
        from scipy.optimize import OptimizeWarning, linprog
        from scipy.sparse import csc_matrix

        tn, td, _, _, cc = row
        paths = list(self.bank)
        if not paths:
            return row, [0]*self.n, [], 0
        flow = self._flow(paths, tn, td)
        S, H, n = self.S, self.H, self.n
        flow_unit = max(1, tn*H, td*S)
        unit = cc*flow_unit
        resources = [self.bank[path] for path in paths]
        scaled_s = np.array([stock/S for stock, _, _, _, _ in resources])
        scaled_h = np.array([people/H for _, people, _, _, _ in resources])
        wages = np.array([value/flow_unit for value in flow])
        largest = nlargest(min(len(paths), 220), range(len(paths)), key=wages.__getitem__)
        working = set(largest)
        working.update(j for j, path in enumerate(paths) if path in self.active)
        limit = 18 if n <= 160 else 0
        triples = list(self.warm_triples)[-min(8, limit):] if limit else []
        installed = set(triples)
        elastic = np.array(((1, -1, 0, 0), (0, 0, 1, -1)))
        damping = (1.0, 1.6, 2.4, .72)[self.calls % 4]
        penalty = np.r_[np.repeat(damping*(td*S/flow_unit), 2),
                        np.repeat(damping*(tn*H/flow_unit), 2)]
        best = None

        for passes in range(16):
            time_left = deadline - monotonic()
            if time_left <= .012:
                break
            ix = np.array(sorted(working))
            masks = [sum(1 << v for v in triple) for triple in triples]
            station_ids, offsets = [], [0]
            for j in ix:
                _, _, mask, slots, _ = resources[j]
                station_ids.extend((0, *slots))
                station_ids.extend(n+t for t, subset in enumerate(masks)
                                   if (mask & subset).bit_count() >= 2)
                offsets.append(len(station_ids))
            matrix = csc_matrix((np.ones(len(station_ids)), station_ids, [*offsets, *([offsets[-1]]*4)]),
                                shape=(n+len(triples), len(ix)+4))
            equality = np.hstack((np.vstack((scaled_s[ix], scaled_h[ix])), elastic))
            rhs = np.r_[self.k, np.ones(n-1+len(triples))]
            with catch_warnings():
                filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
                res = linprog(
                    np.r_[-wages[ix], penalty], A_ub=matrix, b_ub=rhs,
                    A_eq=equality, b_eq=[q/S, h/H], method="highs-ds",
                    options={"threads": 1, "parallel": False, "time_limit": max(.002, time_left*.90)},
                )
            if not res.success:
                break

            y = -res.ineqlin.marginals
            rounded = lambda value, div=1: round(Fraction(float(value))*unit/div)
            aa, bb = (rounded(val, denominator) for val, denominator in zip(res.eqlin.marginals, (S, H)))
            rent = [0, *(max(0, rounded(value)) for value in y[1:n])]
            fees = [max(0, rounded(value)) for value in y[n:]]
            cuts = [[*triple, fee] for triple, fee in zip(triples, fees) if fee]
            active_masks = [(mask, fee) for mask, fee in zip(masks, fees) if fee]
            net = [
                aa*stock + bb*people + cc*wage - sum(rent[v] for v in slots) - _fee(mask, active_masks)
                for (stock, people, mask, slots, _), wage in zip(resources, flow)
            ]
            cut = max(0, *net)
            total = sum(rent)+sum(fees)+self.k*cut
            contact = total-aa*q-bb*h
            if best is None or contact < best[0]:
                best = contact, (tn, td, aa, bb, cc), rent, cuts, cut
            x = res.x[:len(ix)]
            positive = set(ix[x > 1e-8])
            self.active.update(paths[j] for j in positive)
            if len(self.active) > 480:
                self.active = set(paths[j] for j in positive)

            if monotonic() >= deadline:
                break
            separation = _triple_cuts([(resources[j][2], resources[j][3]) for j in ix],
                                      x, installed, max(0, min(4, limit-len(triples))))
            for triple in separation:
                self.warm_triples[triple] = None
                self.warm_triples.move_to_end(triple)
            while len(self.warm_triples) > 36:
                self.warm_triples.popitem(last=False)
            triples.extend(separation)
            installed.update(separation)
            rounded_base = max(0, rounded(y[0]))
            missing = nlargest(58, (j for j in range(len(paths)) if j not in working),
                               key=net.__getitem__)
            missing = [j for j in missing if net[j] > rounded_base + max(1, cc//8)]
            if not separation and not missing:
                break
            working.update(missing)

        if best is None:
            return row, [0]*n, [], 0
        _, row, pi, triples, cut = best
        return row, pi, triples, cut

    def quote(self, q, h, paths=(), seconds=2.0):
        """Return one checked support row and new feasible, depot-free original routes."""
        q, h = index(q), index(h)
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("contact pricing duration must be finite and nonnegative")
        if not (0 <= q <= self.S and 0 <= h <= self.H):
            raise ValueError("contact point is outside the original resource box")
        self.add_paths(paths)
        if not q or not h or not seconds or not self.k:
            return None, []
        self.calls += 1
        deadline = monotonic()+seconds
        d = gcd(q, h)
        tn, td = q//d, h//d
        # Common divisors are exact. Extra scaling improves rounded station
        # prices on small graphs without forcing fixed-width proof coefficients.
        cc = min(32, max(1, 2**33 // max(1, tn*self.H, td*self.S)))
        default = tn, td, 0, 0, cc
        proposal = default
        rents, triples = [0]*self.n, []
        columns = {}
        best = None
        step = 0

        while monotonic() < deadline or step == 0:
            if self._native_ok(proposal, rents, triples):
                cores, _ = self._native(proposal, rents, triples, variant=step+self.calls, keep=380)
                self._take(cores, columns)
            left = deadline-monotonic()
            if left > .018 and self.bank:
                proposal, rents, triples, cut = self._suggest(
                    q, h, default, monotonic()+min(left*.41, max(.035, seconds*.20)),
                )
            else:
                cut = 0

            if self._native_ok(proposal, rents, triples) and deadline-monotonic() > .01:
                left = deadline-monotonic()
                span = min(left*.92, max(.045, seconds*(.28 if step < 2 else .38)))
                cores, status = self._native(proposal, rents, triples, seconds=span,
                                            cut=cut, keep=64)
                self._take(cores, columns)
                nodes, _, B, complete = status
                kind = "time-dp"
            else:
                B = _ceiling(self.s, self.h, proposal, rents)
                nodes, complete, kind = 0, True, "station-sum"

            total = sum(rents) + sum(f for _, _, _, f in triples) + self.k*max(0, B)
            predicted = total-proposal[2]*q-proposal[3]*h
            oracle = dict(kind=_SCHEMA, bound_kind=kind, directions=list(_DIRECTIONS),
                          complete=bool(complete), search_nodes=nodes)
            quote = dict(row=list(proposal), pi=rents, B=B, total=total, triples=triples, oracle=oracle)
            if best is None or predicted < best[0]:
                best = predicted, quote
            step += 1
            if kind == "station-sum":
                break
            if monotonic() >= deadline-.018:
                break
        return best[1], [list(path) for path in columns]
