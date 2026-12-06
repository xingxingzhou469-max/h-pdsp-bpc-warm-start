"""Small physical truth by original-route enumeration and exact delivery vertices."""

from fractions import Fraction
from itertools import combinations

from .original import objective_numerator


def physical_paths(graph):
    """Physical paths use original depot arcs and keep every zero-action stop."""
    if not graph.vehicles:
        return
    outgoing = [[(j, duration) for j, duration in enumerate(row)
                 if j and j != i and duration is not None and duration <= graph.limit]
                for i, row in enumerate(graph.step)]
    path = []
    used = set()
    stack = [(iter(outgoing[0]), 0, False, False)]
    while stack:
        neighbors, elapsed, stock_seen, useful = stack[-1]
        edge = next(neighbors, None)
        if edge is None:
            stack.pop()
            if path:
                used.remove(path.pop())
            continue
        node, duration = edge
        arrival = elapsed + duration
        if node in used or arrival > graph.limit:
            continue
        useful = useful or (stock_seen and bool(graph.population[node]))
        path.append(node)
        used.add(node)
        stack.append((iter(outgoing[node]), arrival, stock_seen or bool(graph.supply[node]), useful))
        home = graph.step[node][0]
        if useful and home is not None and arrival + home <= graph.limit:
            yield tuple(path)


def _rank(graph, path, receivers):
    """Maximum actual delivery when only these institutions accept goods."""
    load, served = Fraction(0), Fraction(0)
    for node in path:
        load = min(graph.original_capacity, load + graph.original_supply[node])
        if node in receivers:
            served += load
            load = 0
    return served


def _route_constraints(graph, path):
    receivers = sorted(node for node in path if graph.population[node] and _rank(graph, path, {node}))
    return tuple((group, _rank(graph, path, set(group)))
                 for k in range(1, len(receivers) + 1) for group in combinations(receivers, k))


def _intersection(rows):
    size = len(rows)
    values = [[Fraction(x) for x in (*row, right)] for row, right in rows]
    for column in range(size):
        pivot = next((row for row in range(column, size) if values[row][column]), None)
        if pivot is None:
            return None
        values[column], values[pivot] = values[pivot], values[column]
        divisor = values[column][column]
        values[column] = [entry / divisor for entry in values[column]]
        for row in range(size):
            if row == column:
                continue
            factor = values[row][column]
            if factor:
                values[row] = [entry - factor * leading
                               for entry, leading in zip(values[row], values[column])]
    return tuple(row[-1] for row in values)


def _rank_vertices(graph, families):
    """Enumerate projected load vertices after adding every rate-equality hyperplane."""
    receivers = sorted(group[0] for group, _ in families if len(group) == 1)
    size = len(receivers)
    inequalities = [(tuple(int(node in selected) for node in receivers), rank)
                    for selected, rank in families]
    inequalities.extend((tuple(-int(i == j) for i in range(size)), 0) for j in range(size))
    equalities = []
    for i, j in combinations(range(size), 2):
        row = [0] * size
        row[i], row[j] = graph.original_population[receivers[j]], -graph.original_population[receivers[i]]
        equalities.append((tuple(row), 0))
    distinct = set()
    for active in combinations([*inequalities, *equalities], size):
        point = _intersection(active)
        if point is None or point in distinct:
            continue
        if all(sum(c * value for c, value in zip(row, point) if c) <= right
               for row, right in inequalities):
            distinct.add(point)
            yield dict(zip(receivers, point))


def fleet_truth(graph, *, observe=None):
    """Find true F. The load projection consists of all subset rank inequalities.

    For a fixed path the projected inequalities follow by max-flow/min-cut on the
    carry chain with capacities from the original actions. Each subset rank is
    computed directly by filling the vehicle and fully unloading at its selected
    stops. Absolute-difference signs are fixed inside each pairwise rate-order
    cell, so it suffices to check every vertex of those cells.
    """
    rows = [(path, sum(1 << node for node in path), _route_constraints(graph, path))
            for path in physical_paths(graph)]
    devices = []
    seen = {}
    follows = 0
    vertices = 0
    best = Fraction(0)
    best_paths = []
    best_delivery = {}
    population = sum(graph.original_population)

    def evaluate(constraints):
        nonlocal follows, vertices, best, best_paths, best_delivery
        follows += 1
        if constraints not in seen:
            local = Fraction(0)
            local_delivery = {}
            for delivery in _rank_vertices(graph, constraints):
                value = objective_numerator(graph, delivery) / population if population else Fraction(0)
                vertices += 1
                if value > local:
                    local, local_delivery = value, delivery
            seen[constraints] = local, local_delivery
        value, delivery = seen[constraints]
        if observe is not None:
            observe(tuple(devices), value)
        if value > best:
            best, best_paths, best_delivery = value, devices[:], delivery

    def extensions(start, visited, constraints):
        for idx in range(start, len(rows)):
            path, used, families = rows[idx]
            if not (used & visited):
                yield path, idx + 1, visited | used, tuple(sorted((*constraints, *families)))

    evaluate(())
    stack = [extensions(0, 0, ())] if graph.vehicles else []
    while stack:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
            if devices:
                devices.pop()
            continue
        path, index, occupied, constraints = child
        devices.append(path)
        evaluate(constraints)
        if len(devices) < graph.vehicles:
            stack.append(extensions(index, occupied, constraints))
        else:
            devices.pop()
    return best, {"physical_orders": len(rows), "physical_fleets": follows,
                  "rank_systems": len(seen), "exact_vertices": vertices, "winner_paths": best_paths,
                  "winner_delivery": {str(node): str(value) for node, value in best_delivery.items()}}
