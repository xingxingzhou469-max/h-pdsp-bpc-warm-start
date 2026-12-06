"""Exact existential countersearch over the replayed, mutually disjoint core domain."""

from dataclasses import dataclass
from functools import lru_cache
from heapq import nlargest
from math import isqrt

from .profiles import energy, inner_product, route_profile


def ceil_sqrt(square):
    base = isqrt(square)
    return base + (base * base != square)


@dataclass(frozen=True)
class Core:
    path: tuple
    mask: int
    profile: tuple
    score: int
    stock: int
    people: int
    wage: int
    norm_cap: int


def _catalogue(graph, paths, a, b, wage_of=None, partition_roles=False):
    norm_scale = 1024
    profile_cache = {}
    signatures = {}
    orders = 0
    for path in paths:
        orders += 1
        mask = sum(1 << v for v in path)
        roles = tuple((graph.supply[v], graph.population[v]) for v in path
                      if graph.supply[v] or graph.population[v])
        if roles not in profile_cache:
            profile_cache[roles] = route_profile(graph, path)
        profile = profile_cache[roles]
        # A zero profile cannot help beat a nonnegative score. Removing that
        # vehicle also frees stations and the model permits fewer vehicles.
        signature = (mask, profile, roles) if partition_roles else (mask, profile)
        if not profile or signature in signatures:
            continue
        score = energy([profile])
        signatures[signature] = Core(
            path, mask, profile, score, sum(q for q, _ in profile), sum(h for _, h in profile),
            (sum(a * graph.supply[v] + b * graph.population[v] for v in path)
             if wage_of is None else wage_of(path)),
            ceil_sqrt(norm_scale * norm_scale * score),
        )
    cores = sorted(signatures.values(), key=lambda candidate: (candidate.score, candidate.wage), reverse=True)
    return cores, orders


def counter_pack(graph, paths, a, b, target, *, wage_of=None, in_sector=None):
    """Return any disjoint core pack above target, or an exhaustive negative result."""
    norm_scale = 1024
    required_wage = ceil_sqrt(4 * a * b * (target + 1))
    cores, orders = _catalogue(graph, paths, a, b, wage_of,
                               partition_roles=in_sector is not None or wage_of is not None)
    nodes = 0
    selected = []

    @lru_cache(maxsize=65536)
    def overlap(first, second):
        return 2 * inner_product(cores[first].profile, cores[second].profile)

    def top(candidates, count, field):
        return sum(nlargest(count, (getattr(cores[i], field) for i in candidates)))

    def search(candidates, slots, score, stock, people, wage):
        nonlocal nodes
        nodes += 1
        if score > target and wage >= required_wage:
            paths = [cores[i].path for i in selected]
            if in_sector is None or in_sector(paths):
                assert energy([cores[i].profile for i in selected]) == score
                return paths, score
        if not slots or not candidates:
            return None
        if wage + top(candidates, slots, "wage") < required_wage:
            return None
        stock_cap = min(graph.stock, stock + top(candidates, slots, "stock"))
        people_cap = min(graph.people, people + top(candidates, slots, "people"))
        if stock_cap * people_cap <= target:
            return None
        norm_cap = ceil_sqrt(norm_scale * norm_scale * score) + top(candidates, slots, "norm_cap")
        if norm_cap * norm_cap <= norm_scale * norm_scale * target:
            return None
        for offset, idx in enumerate(candidates):
            core = cores[idx]
            new_score = score + core.score + sum(overlap(i, idx) for i in selected)
            following = [i for i in candidates[offset + 1:] if not (core.mask & cores[i].mask)]
            selected.append(idx)
            found = search(following, slots - 1, new_score, stock + core.stock,
                           people + core.people, wage + core.wage)
            if found:
                return found
            selected.pop()
        return None

    hit = search(list(range(len(cores))), graph.vehicles, 0, 0, 0, 0)
    return hit, {"qualifying_orders": orders, "distinct_usable_profiles": len(cores), "pack_nodes": nodes}


def _tail_counterexample(occupied, free_stock, free_people, budget, a, b, residual):
    """Check the weighted integer stock/population box, with exact profile cross terms."""
    max_stock, max_people = min(free_stock, budget // a), min(free_people, budget // b)
    if min(max_stock, max_people) == 0:
        return None, 0
    cross_cap = 2 * sum(min(q * max_people, h * max_stock) for q, h in occupied)
    if max_stock * max_people + cross_cap <= residual:
        return None, 0
    if max_stock <= max_people:
        for stock in range(1, max_stock + 1):
            people = min(max_people, (budget - a * stock) // b)
            value = stock * people + 2 * sum(min(q * people, h * stock) for q, h in occupied)
            if value > residual:
                return (stock, people, value), stock
        return None, max_stock
    for people in range(1, max_people + 1):
        stock = min(max_stock, (budget - b * people) // a)
        value = stock * people + 2 * sum(min(q * people, h * stock) for q, h in occupied)
        if value > residual:
            return (stock, people, value), people
    return None, max_people


def _norm_tail_excluded(a, b, profile, score, stock, people, budget, target):
    if not stock or not people:
        return True
    unit = 4 * a * b
    tail_energy = min(stock * people, budget * budget // unit)
    cross_cap = min(isqrt(score * tail_energy), sum(min(q * people, h * stock) for q, h in profile))
    if score + tail_energy + 2 * cross_cap <= target:
        return True
    # sqrt(4ab * (target+1)) > sqrt(4ab * score) + budget, checked without roots.
    difference = unit * (target + 1 - score) - budget * budget
    return difference > 0 and difference * difference > 4 * budget * budget * unit * score


def counter_band(graph, paths, a, b, rent, tail_net, target, *, metric="linear",
                 wage_of=None, in_sector=None):
    """Check every disjoint selection of high-price cores against its low-price tail box."""
    cores, orders = _catalogue(graph, paths, a, b, wage_of,
                               partition_roles=in_sector is not None or wage_of is not None)
    cores.sort(key=lambda core: (core.wage - sum(rent[v] for v in core.path), core.score),
               reverse=True)
    removed = [(sum(graph.supply[v] for v in core.path), sum(graph.population[v] for v in core.path),
                sum(rent[v] for v in core.path)) for core in cores]
    # Station incidence lets each child intersect the remaining route list in
    # one integer operation. Sorting by net wage also orders the high-route bonuses.
    uses_station = [0] * graph.n
    for index, core in enumerate(cores):
        for station in core.path:
            uses_station[station] |= 1 << index
    clashes = []
    for core in cores:
        conflicts = 0
        for station in core.path:
            conflicts |= uses_station[station]
        clashes.append(conflicts)
    selected = []
    nodes = lattice_points = price_pruned = 0
    safe_tail_net = max(0, tail_net)
    required_wage = ceil_sqrt(4 * a * b * (target + 1))
    bonuses = [max(0, core.wage - resources[2] - safe_tail_net)
               for core, resources in zip(cores, removed)]

    @lru_cache(maxsize=65536)
    def overlap(first, second):
        return 2 * inner_product(cores[first].profile, cores[second].profile)

    def can_pay(candidates, slots, budget):
        # Every future route pays from the same free rents. Each high route
        # can add its excess over the common low-route price at most once.
        for _ in range(slots):
            if budget >= required_wage or not candidates:
                break
            first = candidates & -candidates
            bonus = bonuses[first.bit_length() - 1]
            if not bonus:
                break
            budget += bonus
            candidates ^= first
        return budget >= required_wage

    def search(candidates, slots, profile, score, stock, people, remaining_rent, wage):
        nonlocal nodes, lattice_points, price_pruned
        nodes += 1
        if score > target and wage >= required_wage:
            active_paths = [cores[i].path for i in selected]
            if in_sector is None or in_sector(active_paths):
                return {"paths": active_paths, "energy": score}
        if not slots:
            return None
        budget = remaining_rent + slots * safe_tail_net
        if not can_pay(candidates, slots, wage + budget):
            price_pruned += 1
            return None
        if metric == "norm":
            budget = min(budget, a * stock + b * people)
            if not _norm_tail_excluded(a, b, profile, score, stock, people, budget, target):
                return {"paths": [cores[i].path for i in selected], "head_energy": score,
                        "norm_tail_budget": budget}
        elif metric == "sector":
            if stock and people and wage + budget >= required_wage:
                tail_energy = stock * people
                cross_cap = min(isqrt(score * tail_energy),
                                sum(min(q * people, h * stock) for q, h in profile))
                if score + tail_energy + 2 * cross_cap > target:
                    return {"paths": [cores[i].path for i in selected], "head_energy": score,
                            "sector_tail_budget": budget, "available_tail_energy": tail_energy}
        else:
            tail, points = _tail_counterexample(profile, stock, people, budget, a, b, target - score)
            lattice_points += points
            if tail:
                used_stock, used_people, extras = tail
                return {"paths": [cores[i].path for i in selected], "energy_cap": score + extras,
                        "tail_stock": used_stock, "tail_people": used_people}
        while candidates:
            first = candidates & -candidates
            idx = first.bit_length() - 1
            candidates ^= first
            if not can_pay(candidates | first, slots, wage + budget):
                price_pruned += 1
                break
            core = cores[idx]
            new_score = score + core.score + sum(overlap(i, idx) for i in selected)
            used_stock, used_people, used_rent = removed[idx]
            following = candidates & ~clashes[idx]
            selected.append(idx)
            found = search(following, slots - 1, profile + core.profile, new_score,
                           stock - used_stock, people - used_people, remaining_rent - used_rent,
                           wage + core.wage)
            if found:
                return found
            selected.pop()
        return None

    hit = search((1 << len(cores)) - 1, graph.vehicles, (), 0, graph.stock, graph.people, sum(rent), 0)
    return hit, {"qualifying_orders": orders, "distinct_usable_profiles": len(cores), "pack_nodes": nodes,
                 "tail_lattice_points": lattice_points, "pack_price_pruned": price_pruned}
