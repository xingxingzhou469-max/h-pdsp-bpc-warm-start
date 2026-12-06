"""Exact fixed-route upper profiles via lower convex hulls of inventory-chain cuts."""

from collections import defaultdict
from fractions import Fraction


def _envelope(lines):
    """Keep the affine functions attaining the minimum over a positive threshold interval."""
    least_cost = {}
    for cost, people in lines:
        if people not in least_cost or cost < least_cost[people]:
            least_cost[people] = cost
    hull = []
    for people in sorted(least_cost, reverse=True):
        cost = least_cost[people]
        while hull:
            old_cost, old_people, start_num, start_den = hull[-1]
            crossing_num, crossing_den = cost - old_cost, old_people - people
            if crossing_num * start_den > start_num * crossing_den:
                break
            hull.pop()
        hull.append((cost, people, crossing_num, crossing_den) if hull else (cost, people, 0, 1))
    return hull


def _blocks(hull):
    return tuple((right[0] - left[0], left[1] - right[1]) for left, right in zip(hull, hull[1:]))


def route_profile(graph, path):
    """Return integer (deliveries, population) blocks, sorted by increasing rate.

    A cut chooses a side independently at each stop. A cut arc from the source for
    an omitted supply costs its stock. A cut arc to the sink for included demand
    costs its population times the threshold. A switch from source side to sink
    side cuts the interstop carry arc and costs capacity. Keeping the lower hull
    after each step is exact because every continuation adds the same affine term
    to each line within its current cut side.
    """
    source_side = sink_side = [(0, 0, 0, 1)]
    for node in path:
        inventory, audience = graph.supply[node], graph.population[node]
        to_source = [(cost, people + audience)
                     for side in (source_side, sink_side) for cost, people, _, _ in side]
        to_sink = ([(cost + graph.capacity + inventory, people) for cost, people, _, _ in source_side]
                   + [(cost + inventory, people) for cost, people, _, _ in sink_side])
        source_side, sink_side = _envelope(to_source), _envelope(to_sink)
    return _blocks(_envelope((cost, people) for side in (source_side, sink_side)
                             for cost, people, _, _ in side))


def unlimited_profile(roles):
    """Without a carry limit, only cuts between two consecutive stops are needed."""
    people = sum(h for _, h in roles)
    stock = 0
    lines = [(stock, people)]
    for inventory, audience in roles:
        stock += inventory
        people -= audience
        lines.append((stock, people))
    return _blocks(_envelope(lines))


def energy(profiles):
    """Integrate the squared aggregate slope exactly on its constant pieces."""
    at_rate = defaultdict(int)
    for profile in profiles:
        for quantity, people in profile:
            at_rate[Fraction(quantity, people)] += people
    live = sum(at_rate.values())
    value = 0
    last = 0
    for rate in sorted(at_rate):
        value += (rate - last) * live * live
        live -= at_rate[rate]
        last = rate
    # Expanding the square gives one term min(q_i * h_j, q_j * h_i)
    # for each ordered block pair. Every q_i and h_i is an integer.
    assert Fraction(value).denominator == 1
    return int(value)


def inner_product(first, second):
    return sum(min(q * h_other, q_other * h)
               for q, h in first for q_other, h_other in second)
