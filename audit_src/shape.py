"""Independent original-arc verification of clipped-flow resource-box rows."""

from hashlib import sha256
from heapq import nlargest
import json
from fractions import Fraction
from math import gcd

from . import native as native_core
from .original import integer, require, station
from .pricing import Relaxation
from .profiles import inner_product, unlimited_profile


def resource_box(graph, raw):
    require(isinstance(raw, (list, tuple)) and len(raw) == 4, "invalid shape resource box")
    qlo, qhi, hlo, hhi = (integer(x, "shape resource box endpoint") for x in raw)
    require(qlo <= qhi <= graph.stock and hlo <= hhi <= graph.people, "shape resource box outside original totals")
    return qlo, qhi, hlo, hhi


def _box_rent(graph, rents, maximum_stock, maximum_people):
    """Independent two-resource relaxation of the rents a box can occupy."""
    supplier, agency = [], []
    value = Fraction(0)
    for stock, people, rent in zip(graph.supply[1:], graph.population[1:], rents[1:]):
        if stock:
            supplier.append((Fraction(rent, stock), stock))
        elif people:
            agency.append((Fraction(rent, people), people))
        else:
            value += rent
    for ordered, free in ((supplier, maximum_stock), (agency, maximum_people)):
        for revenue, units in sorted(ordered, reverse=True):
            used = min(free, units)
            value += revenue * used
            free -= used
            if not free:
                break
    return value.numerator // value.denominator


def triple_charges(graph, entries):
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
        kind = oracle["kind"]
        require(kind in ("original-arc-flow-v1", "original-arc-contact-v1"), "unsupported clipped-flow oracle")
        require(tuple(oracle.get("row", row)) == row and tuple(oracle.get("pi", rent)) == rent,
                "clipped-flow oracle row or rents do not match proof")
        require(kind == "original-arc-contact-v1" or not triples, "plain clipped-flow oracle cannot charge triples")
        self.network = network
        self.row = row
        self.rent = rent
        self.native = native
        self.num, self.den, self.a, self.b, self.w = row
        graph = network.graph
        self.triples = triples
        self.total_fee = sum(fee for _, _, _, fee in triples)
        self.charge_masks = charge_masks(graph, triples)
        self.station_sum = kind == "original-arc-contact-v1" and oracle["bound_kind"] == "station-sum"
        if kind == "original-arc-contact-v1":
            require(oracle["bound_kind"] in ("time-dp", "station-sum"), "unsupported contact clock bound")
        self.base = tuple(self.a * s + self.b * h - p
                          for s, h, p in zip(graph.supply, graph.population, rent))
        scale = 256 if kind == "original-arc-contact-v1" else 4
        directions = [_direction(x, scale) for x in oracle["directions"]]
        require(directions and len(set(directions)) == len(directions), "invalid clipped-flow directions")
        divisor = gcd(scale, *directions)
        self.scale = scale // divisor
        directions = [j // divisor for j in directions]
        neighborhoods = oracle.get("neighborhoods", [None] * len(directions))
        require(len(neighborhoods) == len(directions), "clipped-flow directions and neighborhoods differ")
        self.directions = []
        self.bounds = None
        for j, declared in zip(directions, neighborhoods):
            score = tuple(self.scale * base + self.w * (j * self.den * s + (self.scale - j) * self.num * h)
                          for base, s, h in zip(self.base, graph.supply, graph.population))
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

        def visit(v, previous, remaining, used, base, stock, served, available):
            self.states += 1
            net = base + self.w * served
            prefix = self.scale * net
            for (load_price, _, relax, _), tail in zip(bounds, available):
                if relax is not None:
                    value = relax.suffix(remaining, v, used & relax.masks[v], previous)
                    if value is None:
                        return
                    tail = min(tail, value)
                if prefix + load_price * stock + tail < self.scale * threshold:
                    return
            path.append(v)
            if net >= threshold and network.can_end(v, remaining):
                yield tuple(path)
            for need, duration, dest, bit in network.edges[v]:
                if need > remaining:
                    break
                if not (used & bit):
                    new_stock, quantity = self.advance(dest, stock)
                    yield from visit(dest, v, remaining - duration, used | bit,
                                     base + self.base[dest] - self.extra_fee(dest, used), new_stock, served + quantity,
                                     tuple(room - bound[1][dest] for room, bound in zip(available, bounds)))
            path.pop()

        for start in network.roots:
            stock, served = self.advance(start, 0)
            yield from visit(start, 0, graph.limit - network.depart[start], 1 << start,
                             self.base[start], stock, served,
                             tuple(bound[3] - bound[1][start] for bound in bounds))


def _direction(value, scale):
    value = integer(value, "clipped-flow direction")
    require(value <= scale, "clipped-flow direction outside its interpolation interval")
    return value


def _competing_box(graph, paths, box, wage, gross_needed, target):
    qlo, qhi, hlo, hhi = box
    options = []
    for path in paths:
        roles = tuple((graph.supply[v], graph.population[v]) for v in path)
        q, h = sum(x for x, _ in roles), sum(y for _, y in roles)
        if q > qhi or h > hhi:
            continue
        profile = unlimited_profile(roles)
        gross = wage(q, h, profile)
        options.append((gross, q, h, inner_product(profile, profile), profile, path))
    options.sort(reverse=True)
    incidence = [0] * graph.n
    for i, record in enumerate(options):
        for v in record[-1]:
            incidence[v] |= 1 << i
    conflicts = []
    for record in options:
        mask = 0
        for v in record[-1]:
            mask |= incidence[v]
        conflicts.append(mask)
    chosen = []
    nodes = 0

    def remaining_indices(mask):
        while mask:
            bit = mask & -mask
            yield bit.bit_length() - 1
            mask ^= bit

    def search(live, slots, q, h, gross, value, profile):
        nonlocal nodes
        nodes += 1
        if qlo <= q <= qhi and hlo <= h <= hhi and gross >= gross_needed and value > target:
            return {"cores": [options[i][-1] for i in chosen], "energy": value, "stock": q, "people": h}
        if not slots or not live:
            return None
        choices = list(remaining_indices(live))
        if (gross + sum(max(0, options[i][0]) for i in choices[:slots]) < gross_needed
                or q + sum(nlargest(slots, (options[i][1] for i in choices))) < qlo
                or h + sum(nlargest(slots, (options[i][2] for i in choices))) < hlo):
            return None
        for i in choices:
            live ^= 1 << i
            pay, qr, hr, own, route_profile, _ = options[i]
            if q + qr > qhi or h + hr > hhi:
                continue
            chosen.append(i)
            violation = search(live & ~conflicts[i], slots - 1, q + qr, h + hr, gross + pay,
                               value + own + 2 * inner_product(profile, route_profile),
                               profile + route_profile)
            if violation:
                return violation
            chosen.pop()
        return None

    return search((1 << len(options)) - 1, graph.vehicles, 0, 0, 0, 0, ()), nodes


def _check_catalogue(proof, paths):
    if "catalogue_count" in proof:
        require(proof["catalogue_count"] == len(paths), "shape catalogue count differs from original arcs")
    if "catalogue_sha256" in proof:
        digest = sha256(json.dumps(paths, separators=(",", ":")).encode()).hexdigest()
        require(proof["catalogue_sha256"] == digest, "shape catalogue digest differs from original arcs")


def reprice_flow(network, proof, cache=None, *, need_replay=False):
    graph = network.graph
    raw = tuple(proof["row"])
    require(len(raw) == 5 and all(type(x) is int for x in raw), "invalid clipped-flow row")
    num, den, _, _, w = raw
    require(num > 0 and den > 0 and w > 0, "invalid clipped-flow threshold or coefficient")
    rent = tuple(integer(x, "shape station rent") for x in proof["pi"])
    require(len(rent) == graph.n and rent[0] == 0, "invalid shape rents or depot rent")
    bound = proof["B"]
    require(type(bound) is int, "invalid shape price maximum")
    oracle = proof["oracle"]
    triple = triple_charges(graph, proof.get("triples", ()))
    require(oracle["kind"] in ("original-arc-flow-v1", "original-arc-contact-v1")
            and tuple(oracle.get("row", raw)) == raw and tuple(oracle.get("pi", rent)) == rent,
            "clipped-flow oracle row or rents do not match proof")
    require(oracle["kind"] == "original-arc-contact-v1" or not triple, "plain clipped-flow oracle cannot charge triples")
    key = ("shape-price", network, raw, rent, triple, bound)
    checked = cache is not None and key in cache
    native = cache.get("native_flow") if cache is not None else None
    replay = FlowReplay(network, raw, rent, oracle, native, triple) if need_replay or not checked else None
    if not checked:
        if not replay.station_sum or replay.static_bound() > bound:
            violation = next(replay.cover(bound + 1), None)
            require(violation is None, f"shape route-price violation at {violation}")
        if cache is not None:
            cache[key] = True
    total = sum(rent) + sum(fee for _, _, _, fee in triple) + graph.vehicles * max(0, bound)
    if "total" in proof:
        require(proof["total"] == total, "shape total differs from original units")
    return raw, rent, bound, total, replay


def replay_box(network, proof, cache=None):
    """Check one resource box. The caller verifies coverage of the global grid."""
    graph = network.graph
    qlo, qhi, hlo, hhi = box = resource_box(graph, proof["box"])
    target = integer(proof["target"], "shape energy target")
    trivial = qhi * hhi if graph.vehicles else 0
    if trivial <= target:
        return trivial, {"box": box, "kind": "stock-population product"}
    raw, rent, bound, total, replay = reprice_flow(network, proof, cache, need_replay=True)
    num, den, a, b, w = raw
    require(num * hhi == den * qhi, "clipped-flow row ratio differs from box resources")
    scale, remainder = divmod(w * num, qhi)
    require(scale > 0 and not remainder, "invalid integer scale on clipped-flow row")
    minimum = min(a * qlo, a * qhi) + min(b * hlo, b * hhi)
    box_rent = sum(rent)
    if "box_rent" in proof:
        box_rent = _box_rent(graph, rent, qhi, hhi)
        require(integer(proof["box_rent"], "shape box rent") == box_rent,
                "shape box rent differs from original resource credits")
    fixed = box_rent + replay.total_fee
    local_payment = graph.vehicles * max(0, bound) + fixed
    soft = min(trivial, max(0, (local_payment - minimum) // scale))
    gross = scale * (target + 1) + minimum
    threshold = gross - fixed - (graph.vehicles - 1) * max(0, bound)
    for name, expected in (("total", total), ("gross_floor", gross), ("threshold", threshold)):
        if name in proof:
            require(proof[name] == expected, f"shape {name} differs from original units")
    stats = {"box": box, "kind": "clipped-flow", "price_search_nodes": replay.states, "box_rent": box_rent}
    if soft <= target:
        return soft, stats
    if "energy_bound" in proof and integer(proof["energy_bound"], "shape published local cap") >= soft:
        return soft, stats

    replay.states = 0
    paths = sorted(replay.cover(threshold))
    _check_catalogue(proof, paths)

    def wage(q, h, profile):
        clip = sum(min(den * amount, num * people) for amount, people in profile)
        return a * q + b * h + w * clip

    violation, nodes = _competing_box(graph, paths, box, wage, gross, target)
    require(violation is None, f"shape resource box admits energy above {target}: {violation}")
    return target, {**stats, "threshold": threshold, "catalogue_search_nodes": replay.states,
                    "native_flow_calls": replay.native_calls,
                    "catalogue_paths": len(paths), "pack_nodes": nodes}


def _support_row(support):
    if isinstance(support, dict):
        if "row" in support:
            support = (*support["row"], support["total"])
        else:
            support = (1, 1, support["a"], support["b"], 0, support["total"])
    require(len(support) == 6 and all(type(x) is int for x in support), "invalid envelope support row")
    return tuple(support)


def _envelope_rays(box, scale, proof, shared):
    qlo, qhi, hlo, hhi = box
    declared = proof["rays"]
    rays = []
    for ray in declared:
        require(len(ray) == 2, "invalid envelope ray")
        rays.append(tuple(integer(value, "envelope ray coefficient") for value in ray))
    available = set(shared)
    potential = []
    infeasible = False
    for support in proof["supports"]:
        row = _support_row(support)
        require(row in available, "envelope support has no verified global price")
        n, d, a, b, w, total = row
        slack = total - min(a * qlo, a * qhi) - min(b * hlo, b * hhi)
        if slack < 0:
            infeasible = True
            continue
        if w:
            c = -(-(scale * slack) // (w * d))
            s = -(-(scale * slack) // (w * n))
            if c < scale * qhi and s < scale * hhi:
                potential.append((c, s))
    expected = []
    best_slope = scale * hhi
    for c, s in sorted(potential):
        if s < best_slope:
            expected.append((c, s))
            best_slope = s
    require(rays == ([] if infeasible else expected), "envelope rays differ from their verified support prices")
    require(not proof.get("infeasible") or infeasible, "envelope emptiness lacks a negative support slack")
    return tuple(rays), infeasible


def _envelope_certificate(oracle, box, scale, rays, a, b, rent):
    require(oracle["kind"] == "original-arc-envelope-v1", "invalid envelope route-price evidence")
    require((tuple(oracle["box"]), oracle["scale"], tuple(map(tuple, oracle["rays"])),
             oracle["a"], oracle["b"], tuple(oracle["pi"])) == (box, scale, rays, a, b, rent),
            "envelope oracle differs from its certified box or wage")


def replay_envelope_box(network, proof, shared, cache=None):
    graph = network.graph
    qlo, qhi, hlo, hhi = box = resource_box(graph, proof["box"])
    target = integer(proof["target"], "envelope energy target")
    scale = integer(proof["scale"], "envelope integer scale", 1)
    rays, infeasible = _envelope_rays(box, scale, proof, shared)
    trivial = qhi * hhi
    stats = {"box": box, "kind": "ordered-envelope", "rays": len(rays)}
    if infeasible:
        return 0, {**stats, "empty_box": True}
    if trivial <= target or "oracle" not in proof:
        return trivial, stats

    a, b = proof["a"], proof["b"]
    require(type(a) is int and type(b) is int, "invalid envelope resource coefficients")
    rent = tuple(integer(v, "envelope station rent") for v in proof["pi"])
    require(len(rent) == graph.n and rent[0] == 0, "invalid envelope rent array or depot rent")
    bound = integer(proof["B"], "envelope net-price upper bound")
    _envelope_certificate(proof["oracle"], box, scale, rays, a, b, rent)
    if "catalogue" in proof:
        _envelope_certificate(proof["catalogue"], box, scale, rays, a, b, rent)
    box_rent = _box_rent(graph, rent, qhi, hhi)
    require(proof["box_rent"] == box_rent, "envelope box rent differs from original resource credits")

    # The aggregate envelope is capped by the box's rectangular clip. The
    # clipped-flow search obtains a superset, then exact profile wages filter it.
    divisor = gcd(qhi, hhi)
    row = (qhi // divisor, hhi // divisor, a, b, scale * divisor)
    flow_oracle = {"kind": "original-arc-flow-v1", "row": row, "pi": rent, "directions": [0, 1, 2, 3, 4]}
    native = cache.get("native_flow") if cache is not None else None
    replay = FlowReplay(network, row, rent, flow_oracle, native)

    def wage(q, h, profile):
        value = 0
        for amount, people in profile:
            cap = min(scale * hhi * amount, scale * qhi * people)
            for c, s in rays:
                cap = min(cap, max(c * people, s * amount))
            value += cap
        return a * q + b * h + value

    def cover(threshold):
        for path in replay.cover(threshold):
            roles = tuple((graph.supply[v], graph.population[v]) for v in path)
            q, h = sum(item[0] for item in roles), sum(item[1] for item in roles)
            if wage(q, h, unlimited_profile(roles)) - sum(rent[v] for v in path) >= threshold:
                yield path

    key = ("envelope-price", network, box, scale, rays, a, b, rent, bound)
    if cache is None or key not in cache:
        violation = next(cover(bound + 1), None)
        require(violation is None, f"original-arc envelope route-price violation at {violation}")
        if cache is not None:
            cache[key] = True
    minimum = min(a * qlo, a * qhi) + min(b * hlo, b * hhi)
    soft = min(trivial, max(0, (graph.vehicles * bound + box_rent - minimum) // scale))
    gross = scale * (target + 1) + minimum
    threshold = gross - box_rent - (graph.vehicles - 1) * bound
    require(proof["gross_floor"] == gross and proof["threshold"] == threshold,
            "envelope gross or competition threshold differs from original credits")
    stats.update(price_search_nodes=replay.states, box_rent=box_rent)
    if soft <= target:
        return soft, stats
    if "energy_bound" in proof and integer(proof["energy_bound"], "envelope local cap") >= soft:
        return soft, stats
    replay.states = 0
    paths = sorted(cover(threshold))
    _check_catalogue(proof, paths)
    violation, nodes = _competing_box(graph, paths, box, wage, gross, target)
    require(violation is None, f"envelope box admits energy above {target}: {violation}")
    return target, {**stats, "threshold": threshold, "catalogue_search_nodes": replay.states,
                    "catalogue_paths": len(paths), "pack_nodes": nodes, "native_flow_calls": replay.native_calls}


def _uncovered(first, last, intervals):
    """Subtract the union of closed integer intervals from another interval."""
    cursor = first
    for lo, hi in sorted(intervals):
        if hi < cursor:
            continue
        if lo > last:
            break
        if cursor < lo:
            yield cursor, lo - 1
        cursor = max(cursor, hi + 1)
        if cursor > last:
            return
    if cursor <= last:
        yield cursor, last


def _grid_counterexample(box, target, linear, clipped, patches=()):
    """Find an original integer resource pair left above the claimed upper bound."""
    qlo, qhi, hlo, hhi = box
    count = 0
    first_q = max(1, qlo, target // hhi + 1) if hhi else qhi + 1
    covers = [(q0, q1, h0, h1) for (q0, q1, h0, h1), energy in patches if energy <= target]
    for stock in range(first_q, qhi + 1):
        first_h = max(hlo, target // stock + 1)
        intervals = [(h0, h1) for q0, q1, h0, h1 in covers if q0 <= stock <= q1]
        for lo, hi in _uncovered(first_h, hhi, intervals):
            for people in range(lo, hi + 1):
                count += 1
                if any(a * stock + b * people > total for a, b, total in linear):
                    continue
                for num, den, a, b, w, total in clipped:
                    slack = total - a * stock - b * people
                    if slack < 0 or max(num * people, den * stock) * (slack // w) < (target + 1) * num * den:
                        break
                else:
                    return (stock, people), count
    return None, count


def _replay_local(network, local, shared, cache):
    kind = local.get("kind")
    if kind == "profile-envelope-box-v1":
        return replay_envelope_box(network, local, shared, cache)
    if kind == "balance":
        from verify_balance import replay_balance

        cap = integer(local["energy_bound"], "balance patch energy cap")
        potential = local.get("clock_potential")
        if potential is not None:
            potential = tuple(integer(value, "clock potential") for value in potential)
        key = ("balance", network, tuple(local["box"]), cap, potential)
        if cache is not None and key in cache:
            return cache[key]
        stats = replay_balance(network.graph, local["box"], cap, clock_potential=potential)
        result = stats["energy_bound"], {**stats, "kind": "balance"}
        if cache is not None:
            cache[key] = result
        return result
    if kind == "contact-pivot-box-v1":
        from .contact_pivot import replay_contact_pivot

        return replay_contact_pivot(network, local, cache)
    require(kind in (None, "profile-resource-box-v1"), f"unsupported local shape proof {kind!r}")
    return replay_box(network, local, cache)


def replay_tree(network, proof, linear, clipped, cache=None):
    """Check the shape partition and all grid points not covered by a local proof."""
    graph = network.graph
    root_box = (0, graph.stock, 0, graph.people)
    target = integer(proof["upper"], "global shape energy cap")
    tree = proof["tree"]
    leaf_stats = []
    shared = tuple(clipped) + tuple((1, 1, a, b, 0, C) for a, b, C in linear)
    patches = []
    patch_stats = []
    for patch in proof.get("patches", ()):
        box = resource_box(graph, patch["box"])
        stated = integer(patch["energy_bound"], "shape patch energy cap")
        actual, stats = _replay_local(network, patch, shared, cache)
        require(actual <= stated, f"shape patch at {box} claims {stated}, replay proves {actual}")
        patches.append((box, actual))
        patch_stats.append({**stats, "box": box, "normalized_energy_bound": actual})

    def visit(node, box, parent_cap, inherited=None):
        require(resource_box(graph, node["box"]) == box, "shape child leaves a resource gap or overlap")
        cap = min(parent_cap, integer(node["upper"], "shape node energy cap"))
        if "local" in node and node["local"] is not None and graph.vehicles:
            local = node["local"]
            qlo, qhi, hlo, hhi = resource_box(graph, local["box"])
            require(qlo <= box[0] <= box[1] <= qhi and hlo <= box[2] <= box[3] <= hhi,
                    "shape local proof does not cover its leaf")
            reproduced, local_stats = _replay_local(network, local, shared, cache)
            if inherited is None or reproduced < inherited[0]:
                inherited = reproduced, local_stats
        if "split" in node:
            axis, midpoint = node["split"]
            midpoint = integer(midpoint, "shape split midpoint")
            require(type(axis) is int and axis in (0, 1), "invalid shape split axis")
            left, right = list(box), list(box)
            low, high = 2 * axis, 2 * axis + 1
            require(box[low] <= midpoint < box[high], "shape split outside its parent box")
            left[high], right[low] = midpoint, midpoint + 1
            children = node["children"]
            require(len(children) == 2, "shape split requires two resource boxes")
            visit(children[0], tuple(left), cap, inherited)
            visit(children[1], tuple(right), cap, inherited)
            return
        require(not node.get("children"), "shape split is missing")
        if graph.vehicles == 0:
            leaf_stats.append({"box": box, "kind": "no vehicles", "normalized_energy_bound": 0})
            return
        if inherited is not None and inherited[0] <= cap:
            leaf_stats.append({**inherited[1], "box": box, "normalized_energy_bound": inherited[0]})
            return
        violation, checked = _grid_counterexample(box, cap, linear, clipped, patches)
        require(violation is None, f"shape resource grid admits energy above {cap} at {violation}")
        leaf_stats.append({"box": box, "kind": "resource-grid", "normalized_energy_bound": cap,
                           "lattice_points_checked": checked})

    visit(tree, root_box, target)
    result = {"proof": "shape", "linear_rows": len(linear), "clipped_rows": len(clipped),
              "leaves": leaf_stats}
    if "patches" in proof:
        result["patches"] = patch_stats
    return target, result
