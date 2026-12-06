"""Replay adaptive packing decisions from complete original-arc linear catalogues."""

from heapq import nlargest

from .packing import _catalogue
from .profiles import inner_product


def _minimum_wage(profile, stock, people, anchor, rows, residual):
    """Minimize the required anchor wage over the integer residual resource box."""
    if stock > people:
        stock, people = people, stock
        anchor = anchor[::-1]
        profile = tuple((h, q) for q, h in profile)
        rows = tuple((b, a, budget) for a, b, budget in rows)
    a, b = anchor
    stock = min(stock, *(budget // first for first, _, budget in rows))
    basis = None
    for x in range(1, stock + 1):
        if basis is not None and a * x + b >= basis:
            break
        top = min(people, *((budget - first * x) // second for first, second, budget in rows))
        if top < 1:
            continue

        def energy_bound(y):
            return x * y + 2 * sum(min(q * y, h * x) for q, h in profile)

        if energy_bound(top) <= residual:
            continue
        bottom = 1
        while bottom < top:
            mid = (bottom + top) // 2
            if energy_bound(mid) > residual:
                top = mid
            else:
                bottom = mid + 1
        value = a * x + b * bottom
        basis = value if basis is None else min(basis, value)
    return basis


def counter_pivot(graph, paths, rows, threshold, target):
    """Reconstruct one highest-net route per competitive extension, or exclude it."""
    a, b, rent, bound = rows[0]
    cores, orders = _catalogue(graph, paths, a, b, partition_roles=True)
    cores.sort(key=lambda core: (sum(rent[v] for v in core.path) - core.wage, core.path))
    spent = [tuple(sum(r[v] for v in core.path) for _, _, r, _ in rows) for core in cores]
    net = [core.wage - rents[0] for core, rents in zip(cores, spent)]
    resource = [(sum(graph.supply[v] for v in core.path), sum(graph.population[v] for v in core.path))
                for core in cores]
    first, last, incidence = [{}, {}, [0] * graph.n]
    for index, core in enumerate(cores):
        bit = 1 << index
        first[core.path[0]] = first.get(core.path[0], 0) | bit
        last[core.path[-1]] = last.get(core.path[-1], 0) | bit
        for v in core.path:
            incidence[v] |= bit
    conflicts = []
    for core in cores:
        bits = 0
        for v in core.path:
            bits |= incidence[v]
        conflicts.append(bits)
    stations = [[v for v in range(1, graph.n) if roles[v]] for roles in (graph.supply, graph.population)]
    tail = min(bound, threshold - 1)
    chosen = []
    nodes = tested = 0

    def endpoint_budget(live, used, slots, groups, possible):
        caps = []
        for v in possible:
            if used & (1 << v):
                continue
            choices = live & groups.get(v, 0)
            highest = (choices & -choices).bit_length() - 1
            caps.append(max(tail, net[highest]) if choices else tail)
        if not caps:
            return None
        positives = [price for price in caps if price > 0]
        return sum(nlargest(slots, positives)) if positives else max(caps)

    def search(live, used, profile, score, stock, people, rents):
        nonlocal nodes, tested
        nodes += 1
        if score > target:
            return {"core_pack": [cores[i].path for i in chosen], "energy": score}
        slots = graph.vehicles - len(chosen)
        if not slots or not stock or not people:
            return None

        by_first = endpoint_budget(live, used, slots, first, stations[0])
        by_last = endpoint_budget(live, used, slots, last, stations[1])
        if by_first is None or by_last is None:
            return None
        anchor_budget = rents[0] + min(slots * bound, by_first, by_last)
        others = tuple((aa, bb, rr + slots * B) for (aa, bb, _, B), rr in zip(rows[1:], rents[1:]))
        tested += 1
        needed = _minimum_wage(profile, stock, people, (a, b), ((a, b, anchor_budget), *others),
                              target - score)
        if needed is None:
            return None

        gap = needed - rents[0]
        least_pivot = -(-gap // slots) if gap > 0 else gap
        if least_pivot < threshold:
            # Test directly whether a continuation using only omitted paths
            # remains plausible before requiring another known high-price route.
            low_budget = rents[0] + (slots * tail if tail > 0 else tail)
            tested += 1
            if _minimum_wage(profile, stock, people, (a, b), ((a, b, low_budget), *others),
                             target - score) is not None:
                return {"core_pack": [cores[i].path for i in chosen], "uncovered_pivot_at": least_pivot}
            least_pivot = threshold
        while live:
            bit = live & -live
            live ^= bit
            idx = bit.bit_length() - 1
            if net[idx] < least_pivot:
                break
            core = cores[idx]
            addition = core.score + 2 * inner_product(profile, core.profile)
            q, h = resource[idx]
            chosen.append(idx)
            hit = search(live & ~conflicts[idx], used | core.mask, profile + core.profile,
                         score + addition, stock - q, people - h,
                         tuple(left - fee for left, fee in zip(rents, spent[idx])))
            if hit:
                return hit
            chosen.pop()
        return None

    hit = search((1 << len(cores)) - 1, 0, (), 0, graph.stock, graph.people,
                 tuple(sum(r) for _, _, r, _ in rows))
    return hit, {"qualifying_orders": orders, "distinct_usable_profiles": len(cores),
                 "pivot_pack_nodes": nodes, "pivot_box_checks": tested}
