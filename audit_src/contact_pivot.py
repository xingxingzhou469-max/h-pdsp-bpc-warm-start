"""Independent verification of conditioned clipped-flow route disjunctions."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from heapq import nlargest

from .original import integer, require
from .profiles import inner_product, unlimited_profile
from .shape import reprice_flow, resource_box, triple_charges


def _members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class Price:
    def __init__(self, graph, row, rent, bound, triples):
        self.row, self.rent, self.bound = row, rent, bound
        ordered = [[], []]
        self.free_transit = []
        for v, (supply, people, charge) in enumerate(zip(graph.supply, graph.population, rent)):
            if not charge:
                continue
            if supply:
                ordered[0].append((Fraction(charge, supply), 1 << v, supply, charge))
            elif people:
                ordered[1].append((Fraction(charge, people), 1 << v, people, charge))
            else:
                self.free_transit.append((1 << v, charge))
        self.orders = [tuple((v, q, r) for _, v, q, r in sorted(items, reverse=True)) for items in ordered]
        self.fees = tuple(((1 << i) | (1 << j) | (1 << k), charge) for i, j, k, charge in triples)

    def gross(self, stock, people, profile):
        num, den, a, b, weight = self.row
        delivered = sum(min(num * h, den * q) for q, h in profile)
        return a * stock + b * people + weight * delivered

    def minimum_gross(self, box, target):
        q0, q1, h0, h1 = box
        num, den, a, b, weight = self.row
        scale = max(num * h1, den * q1)
        required = -(-(target + 1) * num * den // scale)
        return min(a * q0, a * q1) + min(b * h0, b * h1) + weight * required

    def taxes(self, stations):
        return sum(charge for triple, charge in self.fees if (triple & stations).bit_count() >= 2)

    def available_rent(self, free, stock, people):
        total = sum(rent for bit, rent in self.free_transit if free & bit)
        fractional = []
        for ordered, room in zip(self.orders, (stock, people)):
            for bit, amount, cost in ordered:
                if not room:
                    break
                if not free & bit:
                    continue
                if amount <= room:
                    total += cost
                    room -= amount
                else:
                    fractional.append((cost * room, amount))
                    break
        if len(fractional) == 1:
            total += fractional[0][0] // fractional[0][1]
        elif len(fractional) == 2:
            (n, d), (m, e) = fractional
            total += (n * e + m * d) // (d * e)
        return total


@dataclass(frozen=True)
class Core:
    path: tuple
    occupied: int
    stock: int
    people: int
    profile: tuple
    energy: int
    gross: tuple
    net: int


def _first_good(low, high, possible):
    while low < high:
        m = (low + high) // 2
        if possible(m):
            high = m
        else:
            low = m + 1
    return low


def _projection_box(box, fixed_stock, fixed_people, profile, energy, target):
    qlo, qhi, hlo, hhi = box
    qlo, hlo = max(qlo, fixed_stock), max(hlo, fixed_people)
    if qlo > qhi or hlo > hhi:
        return None

    def possible(q, h):
        q -= fixed_stock
        h -= fixed_people
        return energy + q * h + 2 * sum(min(x * h, y * q) for x, y in profile) > target

    if not possible(qhi, hhi):
        return None
    qlo = _first_good(qlo, qhi, lambda q: possible(q, hhi))
    hlo = _first_good(hlo, hhi, lambda h: possible(qhi, h))
    return qlo, qhi, hlo, hhi


def _tiles(box, pieces):
    def cuts(lo, hi):
        marks = sorted({lo + (hi - lo + 1) * k // pieces for k in range(pieces + 1)})
        return [(left, right - 1) for left, right in zip(marks, marks[1:])]

    return [(qlo, qhi, hlo, hhi) for qlo, qhi in cuts(*box[:2]) for hlo, hhi in cuts(*box[2:])]


def _cutoff(need, slots):
    return -(-need // slots) if need > 0 else need


def replay_contact_pivot(network, proof, cache=None):
    graph = network.graph
    box = resource_box(graph, proof["box"])
    qlo, qhi, hlo, hhi = box
    target = integer(proof["target"], "contact pivot energy target")
    pieces = integer(proof["pieces"], "contact pivot resource subdivisions", 1)
    require(pieces <= 8, "too many contact pivot subdivisions")
    anchor, threshold = proof["anchor"], proof["threshold"]
    require((anchor is None and threshold is None) or (type(anchor) is int and type(threshold) is int
            and 0 <= anchor < len(proof["rows"])), "invalid contact pivot anchor or threshold")
    sharing = {} if cache is None else cache
    native = sharing.get("native_flow")
    prices, rows = [], []
    anchor_replay = None
    for idx, row_proof in enumerate(proof["rows"]):
        row, rent, bound, _, replay = reprice_flow(network, row_proof, sharing, need_replay=idx == anchor)
        taxes = triple_charges(graph, row_proof.get("triples", ()))
        rows.append((row, rent, bound, taxes))
        prices.append(Price(graph, row, rent, bound, taxes))
        if idx == anchor:
            anchor_replay = replay
    require(prices or qhi * hhi <= target, "contact pivot needs independently verified price rows")
    key = ("contact-pivot", network, box, target, tuple(rows), anchor, threshold, pieces)
    if key in sharing:
        return sharing[key]
    initial = (1 << graph.n) - 2
    supplier = sum(1 << v for v in range(graph.n) if graph.supply[v])
    agency = sum(1 << v for v in range(graph.n) if graph.population[v])

    @lru_cache(maxsize=8192)
    def subset_resources(free):
        result = []
        for values, mask, total in ((graph.supply, supplier, graph.stock), (graph.population, agency, graph.people)):
            bits = None
            if total <= 30000:
                bits = 1
                for v in _members(free & mask):
                    bits |= bits << values[v]
            result.append(bits)
        return tuple(result)

    def narrow(stock, people, profile, energy, free):
        rect = _projection_box(box, stock, people, profile, energy, target)
        if rect is None:
            return None
        revised = []
        for lower, upper, used, possible in zip(rect[::2], rect[1::2], (stock, people), subset_resources(free)):
            if possible is None:
                revised.extend((lower, upper))
                continue
            within = (possible >> (lower - used)) & ((1 << (upper - lower + 1)) - 1)
            if not within:
                return None
            revised.extend((lower + (within & -within).bit_length() - 1, lower + within.bit_length() - 1))
        return tuple(revised)

    @lru_cache(maxsize=8192)
    def wage_thresholds(rect):
        return [(tile, tuple(price.minimum_gross(tile, target) for price in prices))
                for tile in _tiles(rect, pieces) if tile[1] * tile[3] > target]

    row_order = list(range(len(prices)))

    def deficits(rect, stock, people, gross, free, slots, cap=None, report_all=False):
        minimum = None
        for tile, required in wage_thresholds(rect):
            _, high_stock, _, high_people = tile
            requirements = [0] * len(prices) if report_all else None
            need_anchor = None
            for j in row_order:
                price = prices[j]
                upper = slots * max(0, price.bound)
                if j == anchor and cap is not None:
                    upper = min(upper, cap)
                need = required[j] - gross[j] - price.taxes(free)
                need -= price.available_rent(free, high_stock - stock, high_people - people)
                if need > upper:
                    break
                if report_all:
                    requirements[j] = need
                elif j == anchor:
                    need_anchor = need
            else:
                if report_all:
                    minimum = requirements if minimum is None else [min(x, y) for x, y in zip(minimum, requirements)]
                else:
                    minimum = need_anchor if minimum is None else min(need_anchor, minimum)
        return minimum

    def checked(**extra):
        result = (target, {"kind": "contact-pivot", "price_rows": len(prices), **extra})
        sharing[key] = result
        return result

    k = graph.vehicles
    active = narrow(0, 0, (), 0, initial)
    if not k or active is None:
        return checked(pack_nodes=0, catalogue_paths=0)
    empty_wages = (0,) * len(prices)
    root_needs = deficits(active, 0, 0, empty_wages, initial, k, report_all=True)
    if root_needs is None:
        return checked(pack_nodes=0, catalogue_paths=0)
    require(anchor is not None, "contact pivot has an unresolved root without a catalogue")
    require(anchor_replay is not None, "contact pivot anchor lacks original-arc coverage")
    base_floor = root_needs[anchor] - (k - 1) * max(0, prices[anchor].bound)
    row_order.sort(key=lambda j: (j != anchor, -Fraction(root_needs[j], max(1, prices[j].bound))))

    # Quotient identical masks and ordered profiles. Every rule gives these
    # representatives identical gross and net wages.
    unique = {}
    anchor_replay.states = 0
    orders = 0
    for path in anchor_replay.cover(threshold):
        orders += 1
        occupied = sum(1 << v for v in path)
        stock = sum(graph.supply[v] for v in path)
        people = sum(graph.population[v] for v in path)
        if stock > qhi or people > hhi:
            continue
        profile = unlimited_profile(tuple((graph.supply[v], graph.population[v]) for v in path))
        if (occupied, profile) in unique:
            continue
        gross = tuple(line.gross(stock, people, profile) for line in prices)
        line = prices[anchor]
        net = gross[anchor] - sum(line.rent[v] for v in path) - line.taxes(occupied)
        require(net >= threshold and net <= line.bound, "contact pivot price differs on a reproduced core")
        unique[(occupied, profile)] = Core(path, occupied, stock, people, profile,
                                           inner_product(profile, profile), gross, net)
    cores = sorted(unique.values(), key=lambda core: (-core.net, core.occupied, core.profile))
    station = [0] * graph.n
    for i, core in enumerate(cores):
        for v in core.path:
            station[v] |= 1 << i
    conflicts = []
    for core in cores:
        blocked = 0
        for v in core.path:
            blocked |= station[v]
        conflicts.append(blocked)
    tail = max(0, min(prices[anchor].bound, threshold - 1))
    selected = []
    visited = 0

    def limits(free, live, kind, slots):
        def cap(v):
            mask = station[v] & live
            if not mask:
                return tail
            return max(tail, cores[(mask & -mask).bit_length() - 1].net)

        return sum(nlargest(slots, (cap(v) for v in _members(free & kind))))

    def search(live, occupied, stock, people, profile, energy, gross, slots):
        nonlocal visited
        visited += 1
        if qlo <= stock <= qhi and hlo <= people <= hhi and energy > target:
            return {"paths": [cores[i].path for i in selected], "energy": energy}
        free = initial ^ occupied
        slots = min(slots, (free & supplier).bit_count(), (free & agency).bit_count())
        if not slots:
            return None
        rect = narrow(stock, people, profile, energy, free)
        if rect is None:
            return None
        cap = min(limits(free, live, supplier, slots), limits(free, live, agency, slots))
        need = deficits(rect, stock, people, gross, free, slots, cap)
        if need is None:
            return None
        cutoff = max(base_floor, _cutoff(need, slots))
        if cutoff < threshold:
            return {"paths": [cores[i].path for i in selected], "uncovered_net_price": cutoff}
        while live:
            first = live & -live
            live ^= first
            idx = first.bit_length() - 1
            core = cores[idx]
            if core.net < cutoff:
                break
            new_stock, new_people = stock + core.stock, people + core.people
            if new_stock > qhi or new_people > hhi:
                continue
            selected.append(idx)
            hit = search(live & ~conflicts[idx], occupied | core.occupied, new_stock, new_people,
                         profile + core.profile, energy + core.energy + 2 * inner_product(profile, core.profile),
                         tuple(a + b for a, b in zip(gross, core.gross)), slots - 1)
            if hit:
                return hit
            selected.pop()
        return None

    violation = search((1 << len(cores)) - 1, 0, 0, 0, (), 0, empty_wages, k)
    require(violation is None, f"contact pivot does not cover energy above {target}: {violation}")
    return checked(pack_nodes=visited, catalogue_paths=len(cores), qualifying_orders=orders,
                   catalogue_search_nodes=anchor_replay.states, native_flow=bool(native))
