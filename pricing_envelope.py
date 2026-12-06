"""Certified pointwise fleet envelopes priced on complete original-route blocks."""

from hashlib import sha256
import json
from operator import index
import os
from pathlib import Path
import subprocess
import tempfile
import time

from pricing_shape import BoxMaster, FlowOracle, _atoms, _lines, box_rent_ceiling, pack_box

_SOURCE = Path(__file__).with_name("pricing_envelope_native.cpp")
_BINARY = _SOURCE.with_name("pricing_envelope_bin")
_DEPS = [_SOURCE, _SOURCE.with_name("pricing_shape_native.cpp"), _SOURCE.parent/"pricing_src/core.cpp"]


def build_envelope_native():
    change = max(p.stat().st_mtime_ns for p in _DEPS)
    if _BINARY.exists() and _BINARY.stat().st_mtime_ns >= change:
        return _BINARY
    with tempfile.NamedTemporaryFile(prefix="pricing_envelope_build-", dir=_SOURCE.parent,
                                     delete=False) as tmp:
        candidate = Path(tmp.name)
    try:
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-DNDEBUG",
                        str(_SOURCE), "-o", str(candidate)], capture_output=True, text=True, check=True)
        candidate.replace(_BINARY)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr) from error
    finally:
        candidate.unlink(missing_ok=True)
    return _BINARY


def _ceil(n, d):
    return -(-n//d)


def _box(box):
    q0, q1, h0, h1 = map(index, box)
    if not 0 <= q0 <= q1 or not 0 <= h0 <= h1:
        raise ValueError("invalid closed stock/population box")
    return q0, q1, h0, h1


def _minimum(box, a, b):
    q0, q1, h0, h1 = box
    return min(a*q0, a*q1) + min(b*h0, b*h1)


def _shared_row(row):
    if isinstance(row, dict):
        if "row" in row:
            return tuple(map(index, (*row["row"], row["total"])))
        return (1, 1, index(row["a"]), index(row["b"]), 0, index(row["total"]))
    return tuple(map(index, row))


def derive_envelope(box, shared_rows, scale=16):
    """Derive nondominated upward-rounded rays from proven global resource rows."""
    box = _box(box)
    scale = index(scale)
    if scale <= 0:
        raise ValueError("envelope scale must be positive")
    _, q_hi, _, h_hi = box
    alternatives = {}
    for row in shared_rows:
        n, d, a, b, w, total = _shared_row(row)
        if min(n, d) <= 0 or w < 0:
            raise ValueError("invalid envelope support row")
        slack = total-_minimum(box, a, b)
        if slack < 0:
            return dict(rays=[], supports=[row], infeasible=True)
        if w:
            const = _ceil(scale*slack, w*d)
            slope = _ceil(scale*slack, w*n)
            if const < scale*q_hi and slope < scale*h_hi:
                alternatives.setdefault((const, slope), row)
    active = []
    best_slope = scale*h_hi
    for const, slope in sorted(alternatives):
        if slope < best_slope:
            active.append((const, slope))
            best_slope = slope
    return dict(rays=active, supports=[alternatives[ray] for ray in active], infeasible=False)


def envelope_wage(g, core, box, rays, scale=16):
    """Evaluate an entire canonical ordered route's integer envelope wage."""
    q_hi, h_hi = box[1], box[3]
    result = 0
    for q, h in _atoms(g, core):
        bound = min(scale*h_hi*q, scale*q_hi*h)
        for const, slope in rays:
            bound = min(bound, max(const*h, slope*q))
        result += bound
    return result


def _affine_tails(box, rays, scale):
    q, h = scale*box[1], scale*box[3]
    proposals = []
    for const, slope in rays:
        if not (0 <= const < q and 0 <= slope < h):
            continue
        divisor = q*h-const*slope
        h_coefficient = _ceil(const*q*(h-slope), divisor)
        q_coefficient = _ceil(slope*h*(q-const), divisor)
        proposals.append((h_coefficient, q_coefficient))
    return sorted(set(proposals), key=lambda v: (v[0]*box[3]+v[1]*box[1], v))[:2]


class EnvelopeOracle(FlowOracle):
    def envelope(self, mode, box, rays, a, b, pi, *, scale=16, threshold=0,
                 seconds=2, node_limit=200_000, max_routes=48):
        box = _box(box)
        _, q_hi, _, h_hi = box
        scale, a, b, threshold = map(index, (scale, a, b, threshold))
        node_limit, max_routes = map(index, (node_limit, max_routes))
        pi = list(map(index, pi))
        rays = [tuple(map(index, ray)) for ray in rays]
        if min(q_hi, h_hi, scale) <= 0 or len(pi) != self.n or pi[0] or min(pi) < 0:
            raise ValueError("invalid envelope price inputs")
        if not 0 <= seconds <= 86400 or not 0 <= node_limit < 2**62 or not -1 <= max_routes < 2**30:
            raise ValueError("invalid envelope budget")
        S, H = self.g["supply"], self.g["population"]
        supply_coef = max([scale*h_hi, *[r[1] for r in rays]])
        people_coef = max([scale*q_hi, *[r[0] for r in rays]])
        size = 4*((abs(a)+supply_coef)*sum(S)+(abs(b)+people_coef)*sum(H)+sum(pi))
        if (size*(self.original.limit+self.n+1) >= 2**60 or abs(threshold) >= 2**60
                or any(min(ray) < 0 for ray in rays)):
            raise ValueError("envelope scores outside exact native range")
        start, back = self.original.start_time, self.original.return_time
        affine = _affine_tails(box, rays, scale)
        header = (mode, int(seconds*1000), node_limit, max_routes, threshold, q_hi, h_hi,
                  scale, len(rays), len(affine))
        nodes = [(start[i], back[i], S[i], H[i], a*S[i]+b*H[i]-pi[i]) for i in range(self.n)]
        payload = _lines([header, *rays, *affine, (self.n, self.original.limit), *nodes])+self.cost_text
        binary = build_envelope_native().resolve()
        data = json.loads(subprocess.run([str(binary)], input=payload, check=True, text=True,
                                         capture_output=True).stdout)
        routes = []
        for core in data.pop("cores"):
            route = self.original.materialize(core)
            env = envelope_wage(self.g, core, box, rays, scale)
            wage = a*route["s"]+b*route["h"]+env
            route.update(envelope=env, wage=wage, net=wage-sum(pi[v] for v in core))
            routes.append(route)
        data.update(routes=routes, route=routes[0] if routes and mode == "P" else None,
                    cert=dict(kind="original-arc-envelope-v1", box=list(box), scale=scale,
                              rays=rays, a=a, b=b, pi=pi, search_nodes=data["nodes"],
                              complete=data["complete"]))
        if mode == "C":
            data["threshold"] = threshold
            data.pop("bound")
            data.pop("lower")
        return data


def envelope_price(g, box, rays, a, b, pi, *, scale=16, seconds=2, node_limit=200_000,
                   max_routes=48):
    return EnvelopeOracle(g).envelope("P", box, rays, a, b, pi, scale=scale, seconds=seconds,
                                      node_limit=node_limit, max_routes=max_routes)


def envelope_catalog(g, box, rays, a, b, pi, threshold, *, scale=16, seconds=2,
                     max_routes=None, node_limit=2**61):
    return EnvelopeOracle(g).envelope("C", box, rays, a, b, pi, scale=scale, threshold=threshold,
                                      seconds=seconds, node_limit=node_limit,
                                      max_routes=-1 if max_routes is None else max_routes)


class EnvelopeMaster(BoxMaster):
    def __init__(self, g, box, rays, scale):
        super().__init__(g, box, scale*box[1], scale*box[3], 1)
        self.rays = rays
        self.scale = scale

    def add(self, path):
        path = tuple(path)
        if path not in self.paths and path and len(set(path)) == len(path):
            self.paths[path] = (sum(self.g["supply"][v] for v in path),
                                sum(self.g["population"][v] for v in path),
                                envelope_wage(self.g, path, self.box, self.rays, self.scale))


def certify_envelope_box(g, box, target, shared_rows, *, seconds, seed_paths=(), scale=16,
                         rounds=6, max_routes=15_000, node_limit=250_000,
                         initial_quotes=()):
    """Price a pointwise envelope then exclude the full box or retain a safe upper."""
    box = _box(box)
    q0, q_hi, h0, h_hi = box
    target, scale = map(index, (target, scale))
    if target < 0 or scale <= 0:
        raise ValueError("invalid target or envelope scale")
    domain = derive_envelope(box, shared_rows, scale)
    base = dict(kind="profile-envelope-box-v1", box=list(box), target=target, scale=scale,
                supports=domain["supports"], rays=domain["rays"])
    stock_cap = q_hi*h_hi
    if domain["infeasible"] or stock_cap <= target:
        return dict(base, status="proved", energy_bound=0 if domain["infeasible"] else stock_cap,
                    infeasible=domain["infeasible"])
    if not domain["rays"]:
        return dict(base, status="incomplete", energy_bound=stock_cap)
    rays = domain["rays"]
    master = EnvelopeMaster(g, box, rays, scale)
    for seed in seed_paths:
        master.add(seed)
    oracle = EnvelopeOracle(g)
    k = g["vehicles"]
    deadlines = time.monotonic()+seconds
    best = None
    seen = set()
    proposals = iter(initial_quotes)
    for _ in range(rounds):
        time_left = deadlines-time.monotonic()
        if time_left <= 0:
            break
        start = next(proposals, None)
        if start is None:
            a,b,pi = master.suggest()
        else:
            a,b,pi = start
        signature = (a,b,*pi)
        if signature in seen:
            break
        seen.add(signature)
        price = oracle.envelope("P", box, rays, a, b, pi, scale=scale,
                                seconds=min(.7, time_left/3), max_routes=80, node_limit=node_limit)
        for route in price["routes"]:
            master.add(route["core"])
        B = price["bound"]
        rent = box_rent_ceiling(g, pi, q_hi, h_hi)
        minimum = _minimum(box, a, b)
        upper = min(stock_cap, max(0, (k*B+rent-minimum)//scale))
        floor = scale*(target+1)+minimum
        threshold = floor-rent-(k-1)*B
        quote = dict(base, status="incomplete", a=a, b=b, pi=pi, B=B, box_rent=rent,
                     oracle=price["cert"], energy_bound=upper, gross_floor=floor,
                     threshold=threshold, columns=len(master.paths))
        if best is None or (upper, -threshold) < (best["energy_bound"], -best["threshold"]):
            best = quote
        if upper <= target:
            return dict(quote, status="proved")
    left = deadlines-time.monotonic()
    if best is None:
        return dict(base, status="incomplete", energy_bound=stock_cap)
    if left <= 0:
        return best
    return compete_envelope_box(g, best, target, seconds=left, max_routes=max_routes, oracle=oracle)


def compete_envelope_box(g, quote, target, *, seconds, max_routes=15_000, oracle=None):
    """Test a target using a supplied original-arc envelope bound and its evidence."""
    box, rays, scale = _box(quote["box"]), quote["rays"], quote["scale"]
    a, b, pi, B = (quote[key] for key in ("a", "b", "pi", "B"))
    if (target < 0 or B < 0 or scale <= 0 or len(pi) != len(g["supply"])
            or pi[0] or min(pi) < 0):
        raise ValueError("invalid competition quote or target")
    deadline = time.monotonic()+seconds
    k = g["vehicles"]
    rent = box_rent_ceiling(g, pi, box[1], box[3])
    minimum = _minimum(box, a, b)
    floor = scale*(target+1)+minimum
    threshold = floor-rent-(k-1)*B
    upper = min(box[1]*box[3], max(0, (k*B+rent-minimum)//scale))
    best = {key: quote[key] for key in ("kind", "box", "scale", "supports", "rays",
                                        "a", "b", "pi", "B", "oracle", "columns") if key in quote}
    best.update(box_rent=rent, status="incomplete", target=target, gross_floor=floor,
                threshold=threshold, energy_bound=upper)
    if upper <= target:
        return dict(best, status="proved")
    oracle = oracle or EnvelopeOracle(g)
    left = max(0, deadline-time.monotonic())
    cat = oracle.envelope("C", box, rays, a, b, pi, scale=scale, threshold=threshold,
                          seconds=.7*left, max_routes=max_routes, node_limit=2**61)
    keys = sorted(tuple(item["core"]) for item in cat["routes"])
    best.update(catalogue_count=len(keys), catalogue_complete=cat["complete"])
    if not cat["complete"]:
        return best
    digest = sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    packed = pack_box(g, cat["routes"], box, floor, target,
                      seconds=max(0, deadline-time.monotonic()))
    best.update(status=packed["status"], catalogue=cat["cert"],
                catalogue_sha256=digest, packing=packed)
    if packed["status"] == "proved":
        best["energy_bound"] = target
    return best
