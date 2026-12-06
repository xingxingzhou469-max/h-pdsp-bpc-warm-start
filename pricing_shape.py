"""Exact truncated-flow pricing and original-arc shape-box proof."""

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from math import gcd
from operator import index
import os
from pathlib import Path
import subprocess
import tempfile
import time
from warnings import catch_warnings, filterwarnings

from pricing import _Problem, _SOURCE as _ELEMENTARY_SOURCE

_SOURCE = Path(__file__).with_name("pricing_shape_native.cpp")
_BINARY = _SOURCE.with_name("pricing_shape_bin")
_DIRECTIONS = (0, 1, 2, 3, 4)


def build_shape_native():
    changed = max(p.stat().st_mtime_ns for p in (_SOURCE, _ELEMENTARY_SOURCE))
    if _BINARY.exists() and _BINARY.stat().st_mtime_ns >= changed:
        return _BINARY
    with tempfile.NamedTemporaryFile(prefix="pricing_shape_build-", dir=_SOURCE.parent,
                                     delete=False) as tmp:
        native = Path(tmp.name)
    try:
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-DNDEBUG",
                        str(_SOURCE), "-o", str(native)], check=True, capture_output=True, text=True)
        native.replace(_BINARY)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr) from error
    finally:
        native.unlink(missing_ok=True)
    return _BINARY


def _invoke(payload):
    binary = build_shape_native().resolve()
    return json.loads(subprocess.run([str(binary)], input=payload, text=True,
                                     capture_output=True, check=True).stdout)


def _lines(rows):
    return "\n".join(" ".join(map(str, row)) for row in rows) + "\n"


def ordered_delivery(g, core, num, den):
    """Return den*D_infty(num/den) in exact input units."""
    stock = delivered = 0
    supply, people = g["supply"], g["population"]
    for v in core:
        stock += den * supply[v]
        amount = min(stock, num * people[v])
        stock -= amount
        delivered += amount
    return delivered


class FlowOracle:
    def __init__(self, graph):
        self.g = graph
        self.n = len(graph["supply"])
        self.original = _Problem(graph, 1, 1, [0] * self.n, "linear", None)
        self.cost_text = _lines(self.original.cost)

    def call(self, mode, num, den, a, b, w, pi, threshold, seconds, node_limit,
             max_routes, directions=_DIRECTIONS):
        num, den, a, b, w, threshold = map(index, (num, den, a, b, w, threshold))
        pi = [index(x) for x in pi]
        directions = tuple(sorted({index(d) for d in directions}))
        if min(num, den, w) <= 0 or not directions or min(directions) < 0 or max(directions) > 4:
            raise ValueError("invalid flow row or direction quarter")
        if len(pi) != self.n or pi[0] or min(pi) < 0:
            raise ValueError("invalid nonnegative depot-inclusive station rents")
        if not 0 <= seconds <= 86400 or not 0 <= node_limit < 2**62 or not -1 <= max_routes < 2**30:
            raise ValueError("invalid oracle budget")
        s, h = self.g["supply"], self.g["population"]
        scale = 4 * ((abs(a) + w*den)*sum(s) + (abs(b) + w*num)*sum(h) + sum(pi))
        if scale * (self.original.limit + self.n + 1) >= 2**60 or abs(threshold) >= 2**60:
            raise ValueError("flow row exceeds exact native arithmetic")
        start, back = self.original.start_time, self.original.return_time
        header = (mode, int(seconds*1000), node_limit, max_routes, threshold, num, den, w,
                  len(directions), *directions)
        node_rows = [(start[i], back[i], s[i], h[i], a*s[i]+b*h[i]-pi[i]) for i in range(self.n)]
        native = _invoke(_lines([header, (self.n, self.original.limit), *node_rows]) + self.cost_text)
        routes = []
        for core in native.pop("cores"):
            route = self.original.materialize(core)
            delivered = ordered_delivery(self.g, core, num, den)
            wage = a*route["s"] + b*route["h"] + w*delivered
            route.update(delivery=delivered, wage=wage, net=wage - sum(pi[i] for i in core))
            routes.append(route)
        native["routes"] = routes
        native["route"] = routes[0] if routes and mode == "P" else None
        native["cert"] = dict(kind="original-arc-flow-v1", row=[num, den, a, b, w],
                              pi=pi, directions=list(directions), search_nodes=native["nodes"],
                              neighborhoods=native.pop("neighborhoods"),
                              multipliers=native.pop("multipliers"),
                              clock_cuts=native.pop("clock_cuts"),
                              complete=native["complete"])
        if mode == "C":
            native["threshold"] = threshold
            native.pop("bound")
            native.pop("lower")
        return native


def shape_price(g, num, den, a, b, w, pi, *, seconds=2.0, node_limit=200_000,
                max_routes=30, directions=_DIRECTIONS):
    return FlowOracle(g).call("P", num, den, a, b, w, pi, 0, seconds, node_limit,
                              max_routes, directions)


def shape_catalog(g, num, den, a, b, w, pi, threshold, *, seconds=2.0, node_limit=2**61,
                  max_routes=None, directions=_DIRECTIONS):
    return FlowOracle(g).call("C", num, den, a, b, w, pi, threshold, seconds, node_limit,
                              -1 if max_routes is None else max_routes, directions)


def resource_bound(q_hi, h_hi, rows, *, q_lo=0, h_lo=0, target=0):
    """Apply certified flow rows jointly to all integer fleet stock-population pairs."""
    q_lo, q_hi, h_lo, h_hi, target = map(index, (q_lo, q_hi, h_lo, h_hi, target))
    rows = [tuple(map(index, row)) for row in rows]
    if not (0 <= q_lo <= q_hi < 2**31 and 0 <= h_lo <= h_hi < 2**31 and 0 <= target < 2**62):
        raise ValueError("invalid resource box")
    for num, den, a, b, w, upper in rows:
        if min(num, den) <= 0 or w < 0 or max(num, den, w, abs(a), abs(b), abs(upper)) >= 2**40:
            raise ValueError("invalid flow constraint")
        max_slack = abs(upper) + abs(a)*q_hi + abs(b)*h_hi
        if max(max_slack*max(num*h_hi, den*q_hi), w*num*den*q_hi*h_hi) >= 2**126:
            raise ValueError("resource bound exceeds exact native arithmetic")
    return _invoke("R\n" + _lines([(q_lo, q_hi, h_lo, h_hi, target, len(rows)), *rows]))


class BoxMaster:
    """Suggest station rents and signed resource prices for one rectangle."""

    def __init__(self, g, box, num, den, w):
        self.g, self.box, self.num, self.den, self.w = g, tuple(box), num, den, w
        self.paths = {}

    def add(self, path):
        path = tuple(path)
        if path not in self.paths and path and len(path) == len(set(path)):
            self.paths[path] = (sum(self.g["supply"][i] for i in path),
                                sum(self.g["population"][i] for i in path),
                                ordered_delivery(self.g, path, self.num, self.den))

    def suggest(self):
        from scipy.optimize import OptimizeWarning, linprog
        from scipy.sparse import coo_matrix

        n = len(self.g["supply"])
        q_lo, q_hi, h_lo, h_hi = self.box
        flow_scale = max(1, self.den*q_hi, self.num*h_hi)
        if not self.paths:
            return 0, 0, [0]*n
        rows, columns, coefficients, rhs = [], [], [], []
        for r, (path, (s, h, flow)) in enumerate(self.paths.items()):
            for i, c in zip((0, *path, n, n+1, n+2, n+3),
                            (*([-1.0]*(1+len(path))), s/q_hi, -s/q_hi, h/h_hi, -h/h_hi)):
                rows.append(r)
                columns.append(i)
                coefficients.append(c)
            rhs.append(-flow/flow_scale)
        matrix = coo_matrix((coefficients, (rows, columns)), shape=(len(rhs), n+4)).tocsr()
        objective = [self.g["vehicles"], *([1.0]*(n-1)), -q_lo/q_hi, 1.0, -h_lo/h_hi, 1.0]
        with catch_warnings():
            filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
            proposal = linprog(objective, A_ub=matrix, b_ub=rhs,
                               bounds=[(0, None)]*n + [(0, 4)]*4, method="highs-ds",
                               options={"threads": 1, "parallel": False})
        if not proposal.success:
            raise RuntimeError(proposal.message)
        u, v, x, y = proposal.x[n:]
        unit = self.w * flow_scale
        return round(unit*(u-v)/q_hi), round(unit*(x-y)/h_hi), [
            0, *[max(0, round(unit*p)) for p in proposal.x[1:n]]]


def _atoms(g, core):
    pending = 0
    atoms = []
    for v in core:
        pending += g["supply"][v]
        h = g["population"][v]
        if not h:
            continue
        q, pending = pending, 0
        while atoms and atoms[-1][0]*h >= q*atoms[-1][1]:
            left_q, left_h = atoms.pop()
            q, h = q+left_q, h+left_h
        atoms.append((q, h))
    return atoms


def _cross(left, right):
    return sum(min(q*H, Q*h) for q, h in left for Q, H in right)


def box_rent_ceiling(g, pi, q_hi, h_hi):
    """Upper bound the integer station rent of a disjoint fleet in the given box."""
    supply, people = [], []
    zero_rent = 0
    for v, (q, h, rent) in enumerate(zip(g["supply"], g["population"], pi)):
        if not v or not rent:
            continue
        if q:
            supply.append((q, rent))
        elif h:
            people.append((h, rent))
        else:
            zero_rent += rent

    def fractional(items, capacity):
        ordered = sorted(items, key=lambda row: Fraction(row[1], row[0]), reverse=True)
        pay = 0
        for amount, rent in ordered:
            if capacity < amount:
                return Fraction(pay*amount+rent*capacity, amount)
            pay += rent
            capacity -= amount
        return pay

    return int(zero_rent+fractional(supply, q_hi)+fractional(people, h_hi))


def pack_box(g, routes, box, gross_floor, target, *, seconds, node_limit=1_000_000):
    """Search a complete catalogue using box resources and exact unlimited-carry energy."""
    q_lo, q_hi, h_lo, h_hi = box
    items = []
    for route in routes:
        if route["s"] <= q_hi and route["h"] <= h_hi:
            core = tuple(route["core"])
            mask = sum(1 << v for v in core)
            profile = _atoms(g, core)
            items.append((route["wage"], route["s"], route["h"], mask, profile,
                          _cross(profile, profile), core))
    items.sort(key=lambda row: (row[0], row[5]), reverse=True)
    local_best, nodes, tested, stopped, candidate = 0, 0, 0, False, None
    deadline = time.monotonic() + seconds
    chosen = []
    max_q = max((row[1] for row in items), default=0)
    max_h = max((row[2] for row in items), default=0)

    def visit(start, used, q, h, wage, energy, atoms):
        nonlocal local_best, nodes, tested, stopped, candidate
        if q_lo <= q <= q_hi and h_lo <= h <= h_hi and wage >= gross_floor:
            local_best = max(local_best, energy)
            if energy > target:
                candidate = tuple(chosen)
                return
        slots = g["vehicles"] - len(chosen)
        if not slots or start == len(items):
            return
        max_stock, max_people = q+slots*max_q, h+slots*max_h
        if max_stock < q_lo or max_people < h_lo or min(q_hi, max_stock)*min(h_hi, max_people) <= target:
            return
        for j in range(start, len(items)):
            tested += 1
            if ((tested & 255) == 0 and time.monotonic() >= deadline) or nodes >= node_limit:
                stopped = True
                return
            pay, dq, dh, mask, profile, e, path = items[j]
            if wage + max(pay, slots*pay) < gross_floor:
                break
            if mask & used or q+dq > q_hi or h+dh > h_hi:
                continue
            nodes += 1
            chosen.append(path)
            visit(j+1, used | mask, q+dq, h+dh, wage+pay, energy+e+2*_cross(atoms, profile), atoms+profile)
            chosen.pop()
            if candidate is not None or stopped:
                return

    visit(0, 0, 0, 0, 0, 0, [])
    return dict(status="candidate" if candidate is not None else "incomplete" if stopped else "proved",
                cores=candidate, nodes=nodes, best_checked=local_best)


def certify_box(g, box, target, *, seconds, seed_paths=(), rounds=8, max_routes=15_000,
                node_limit=200_000):
    """Optimize a truncated-flow row and test whether a closed resource box can beat target."""
    q_lo, q_hi, h_lo, h_hi = tuple(map(index, box))
    if not 0 <= q_lo <= q_hi or not 0 <= h_lo <= h_hi or target < 0:
        raise ValueError("invalid box or target")
    if q_hi*h_hi <= target:
        return dict(status="proved", box=list(box), target=target, energy_bound=q_hi*h_hi)
    divisor = gcd(q_hi, h_hi)
    num, den = q_hi//divisor, h_hi//divisor
    master = BoxMaster(g, box, num, den, 16*divisor)
    for path in seed_paths:
        master.add(path)
    oracle = FlowOracle(g)
    k = g["vehicles"]
    deadline = time.monotonic() + seconds
    best = None
    prior = set()
    for _ in range(rounds):
        if deadline <= time.monotonic():
            break
        a, b, rents = master.suggest()
        signature = (a, b, *rents)
        if signature in prior:
            break
        prior.add(signature)
        price = oracle.call("P", num, den, a, b, master.w, rents, 0,
                            min(.45, max(0, (deadline-time.monotonic())/3)), node_limit, 48)
        for route in price["routes"]:
            master.add(route["core"])
        total = k*price["bound"] + sum(rents)
        box_rent = box_rent_ceiling(g, rents, q_hi, h_hi)
        minimum = min(a*q_lo, a*q_hi) + min(b*h_lo, b*h_hi)
        upper = min(q_hi*h_hi, max(0, (k*price["bound"]+box_rent-minimum)//16))
        gross_floor = 16*(target+1)+minimum
        entry = dict(kind="profile-resource-box-v1", box=list(box), target=target,
                     row=[num, den, a, b, master.w], pi=rents, B=price["bound"],
                     total=total, box_rent=box_rent, energy_bound=upper, gross_floor=gross_floor,
                     threshold=gross_floor-box_rent-(k-1)*price["bound"],
                     oracle=price["cert"], columns=len(master.paths), status="incomplete")
        if best is None or (upper, -entry["threshold"]) < (best["energy_bound"], -best["threshold"]):
            best = entry
        if upper <= target:
            entry["status"] = "proved"
            return entry
    if best is None:
        return dict(status="incomplete", box=list(box), target=target, energy_bound=q_hi*h_hi)
    time_left = deadline-time.monotonic()
    if time_left <= 0:
        return best
    return compete_box(g, best, target, seconds=time_left, max_routes=max_routes, oracle=oracle)


def compete_box(g, quote, target, *, seconds, max_routes=15_000, oracle=None):
    """Test a stricter target using a previously certified original-arc route cap."""
    q_lo, q_hi, h_lo, h_hi = quote["box"]
    num, den, a, b, w = quote["row"]
    if min(q_hi, h_hi) <= 0:
        raise ValueError("a nontrivial quote needs positive box totals")
    scale_num, remainder = divmod(w*num, q_hi)
    if remainder or scale_num < 1 or w*den != scale_num*h_hi:
        raise ValueError("quote ratio and scale do not match its resource box")
    if target < 0:
        raise ValueError("target must be nonnegative")
    deadline = time.monotonic()+seconds
    oracle = oracle or FlowOracle(g)
    minimum = min(a*q_lo, a*q_hi)+min(b*h_lo, b*h_hi)
    gross = scale_num*(target+1)+minimum
    box_rent = box_rent_ceiling(g, quote["pi"], q_hi, h_hi)
    total = g["vehicles"]*quote["B"]+box_rent
    floor = gross-box_rent-(g["vehicles"]-1)*quote["B"]
    best = {key: quote[key] for key in ("kind", "box", "row", "pi", "B", "total", "oracle", "columns")}
    best.update(target=target, gross_floor=gross, threshold=floor, status="incomplete",
                box_rent=box_rent, energy_bound=min(q_hi*h_hi, max(0, (total-minimum)//scale_num)))
    remaining = max(0, deadline-time.monotonic())
    catalogue = oracle.call("C", num, den, a, b, w, quote["pi"], floor, .65*remaining, 2**61,
                            max_routes)
    keys = sorted(tuple(route["core"]) for route in catalogue["routes"])
    best.update(catalogue_count=len(keys), catalogue_complete=catalogue["complete"])
    if not catalogue["complete"]:
        return best
    digest = sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    packing = pack_box(g, catalogue["routes"], best["box"], gross, target,
                       seconds=max(0, deadline-time.monotonic()))
    best.update(status=packing["status"], catalogue_sha256=digest,
                catalogue=catalogue["cert"], packing=packing)
    if packing["status"] == "proved":
        best["energy_bound"] = target
    return best


class ShapeSearch:
    """Prioritize the tightest available ordered-flow row at the grid's worst resource pair."""

    def __init__(self, g, *, target=0, seed_paths=(), linear_rows=()):
        self.g = g
        self.target = index(target)
        if self.target < 0:
            raise ValueError("energy target must be nonnegative")
        q, h = sum(g["supply"]), sum(g["population"])
        self.root = {"box": [0, q, 0, h], "upper": q*h}
        self.oracle = FlowOracle(g)
        self.bank = dict.fromkeys(tuple(path) for path in seed_paths)
        self.rows = []
        self.linear_rows = []
        self.grid_rows = []
        self.point_tries = {}
        self.visits = 0
        self.last = (q, h)
        for row in linear_rows:
            if isinstance(row, dict):
                self.add_linear_bound(row["a"], row["b"], row["total"], row.get("proof"))
            else:
                self.add_linear_bound(*row)

    def add_paths(self, paths):
        for path in paths:
            self.bank.setdefault(tuple(path), None)

    def add_linear_bound(self, a, b, total, proof=None):
        a, b, total = map(index, (a, b, total))
        if any((r["a"], r["b"], r["total"]) == (a, b, total) for r in self.linear_rows):
            return
        self.linear_rows.append(dict(a=a, b=b, total=total, proof=proof))
        self.grid_rows.append((1, 1, a, b, 0, total))

    def add_quote(self, quote):
        if "row" not in quote:
            return
        entry = {key: quote[key] for key in ("row", "pi", "B", "total", "oracle")}
        if quote.get("triples"):
            entry["triples"] = quote["triples"]
        line = (*entry["row"], entry["total"])
        if line not in self.grid_rows:
            self.rows.append(entry)
            self.grid_rows.append(line)

    @staticmethod
    def _leaves(tree):
        if "children" not in tree:
            yield tree
        else:
            for child in tree["children"]:
                yield from ShapeSearch._leaves(child)

    def _joint(self):
        best, point, winner = self.target, (0, 0), None
        for leaf in self._leaves(self.root):
            if leaf["upper"] <= best:
                continue
            q_lo, q_hi, h_lo, h_hi = leaf["box"]
            row = resource_bound(q_hi, h_hi, self.grid_rows, q_lo=q_lo, h_lo=h_lo, target=best)
            if row["bound"] < leaf["upper"]:
                leaf["upper"] = row["bound"]
            if leaf["upper"] > best:
                best = leaf["upper"]
                point, winner = (row["q"], row["h"]), leaf
        if winner is None:
            best = max(leaf["upper"] for leaf in self._leaves(self.root))
        self.last = point
        return best, point, winner

    def _price_point(self, q, h, attempt, seconds):
        divisor = gcd(q, h)
        num, den = q//divisor, h//divisor
        master = BoxMaster(self.g, (q, q, h, h), num, den, 16*divisor)
        for path in self.bank:
            master.add(path)
        a, b, rents = master.suggest()
        result = self.oracle.call("P", num, den, a, b, master.w, rents, 0, seconds,
                                  min(4_000_000, 120_000*(attempt+1)), 96)
        self.add_paths(route["core"] for route in result["routes"])
        total = self.g["vehicles"]*result["bound"]+sum(rents)
        quote = dict(row=[num, den, a, b, master.w], pi=rents, B=result["bound"],
                     total=total, oracle=result["cert"])
        self.add_quote(quote)

    def _split(self, leaf, coordinate, middle):
        axis = 2*coordinate
        left = list(leaf["box"])
        right = left.copy()
        left[axis+1] = middle
        right[axis] = middle+1
        leaf.update(split=[coordinate, middle],
                    children=[dict(box=cell, upper=min(leaf["upper"], cell[1]*cell[3]))
                              for cell in (left, right)])

    def _local(self, leaf, q, h, seconds):
        bounds = leaf["box"]
        for coordinate, point, radius in ((0, q, max(4, q//35)), (1, h, max(20, h//55))):
            j = 2*coordinate
            if point-radius > bounds[j]:
                self._split(leaf, coordinate, point-radius-1)
                return
            if point+radius < bounds[j+1]:
                self._split(leaf, coordinate, point+radius)
                return
        proof = certify_box(self.g, bounds, self.target, seed_paths=self.bank,
                            seconds=seconds, rounds=4, max_routes=9000)
        self.add_quote(proof)
        if proof["energy_bound"] <= leaf["upper"]:
            leaf.update(upper=proof["energy_bound"], local=proof)
        if leaf["upper"] > self.target:
            q0, q1, h0, h1 = bounds
            if q0 < q1 and (h0 == h1 or (q1-q0)*h1 >= (h1-h0)*q1):
                self._split(leaf, 0, (q0+q1)//2)
            elif h0 < h1:
                self._split(leaf, 1, (h0+h1)//2)

    def advance(self, seconds, *, target=None, max_steps=None):
        if target is not None:
            target = index(target)
            if target < self.target:
                raise ValueError("shape search target can only increase")
            self.target = target
        deadline = time.monotonic()+seconds
        steps = 0
        while time.monotonic() < deadline and (max_steps is None or steps < max_steps):
            upper, (q, h), leaf = self._joint()
            if leaf is None:
                break
            attempt = self.point_tries.get((q, h), 0)
            self.point_tries[q, h] = attempt+1
            self.visits += 1
            steps += 1
            remaining = max(0, deadline-time.monotonic())
            if attempt % 3 == 2:
                self._local(leaf, q, h, min(3.0, remaining))
            else:
                self._price_point(q, h, attempt, min(.5+attempt*.15, 2.5, remaining))
        upper, point, _ = self._joint()
        proof = deepcopy(dict(kind="shape", upper=upper, target=self.target, rows=self.rows,
                              linear_rows=self.linear_rows, tree=self.root))
        return dict(bound=upper, argmax=list(point), status="proved" if upper <= self.target else "incomplete",
                    tested_points=self.visits, columns=len(self.bank), proof=proof)
