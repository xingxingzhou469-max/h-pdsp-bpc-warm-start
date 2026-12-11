"""Exact replay of physical routes and the original absolute-difference objective."""

import json
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import gcd, lcm


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"invalid {name}: {value!r}")
    return value


def rational(value, name):
    try:
        if type(value) in (int, Fraction, str):
            return Fraction(value)
        if isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value):
            return Fraction(*value)
        if isinstance(value, dict) and value.keys() == {"num", "den"}:
            return Fraction(integer(value["num"], name), integer(value["den"], name, 1))
    except (ValueError, ZeroDivisionError):
        pass
    raise ValueError(f"invalid {name}: {value!r}")


def _unique_keys(pairs):
    data = {}
    for name, value in pairs:
        require(name not in data, f"duplicate JSON field {name!r}")
        data[name] = value
    return data


def _invalid_constant(value):
    raise ValueError(f"invalid JSON numeric constant {value!r}")


def decode_json(raw):
    return json.loads(raw, parse_float=Fraction, parse_constant=_invalid_constant,
                      object_pairs_hook=_unique_keys)


@dataclass(frozen=True)
class Graph:
    original_supply: tuple
    original_population: tuple
    original_capacity: Fraction
    raw_vehicles: int
    supply: tuple
    population: tuple
    step: tuple
    limit: int
    time_unit: Fraction
    stock_unit: Fraction
    population_unit: Fraction
    capacity: int
    vehicles: int
    people: int
    stock: int

    @property
    def n(self):
        return len(self.supply)


def _raw_time(value, label):
    require(type(value) in (int, Fraction, str), f"invalid {label}: {value!r}")
    time = rational(value, label)
    require(time >= 0, f"negative {label}")
    return time


def _unit(values):
    denominator = lcm(*(x.denominator for x in values))
    divisor = gcd(*(x.numerator * (denominator // x.denominator) for x in values))
    return Fraction(divisor, denominator) if divisor else Fraction(1)


def graph_from_data(data, vehicles=None):
    for key in ("start", "end"):
        require(integer(data.get(key, 0), key) == 0, "original depot must be node 0 at both ends")
    require(all(isinstance(data[k], list) for k in ("supply", "population", "service", "travel"))
            and all(isinstance(row, list) for row in data["travel"]),
            "graph arrays and travel rows must be lists")
    supply = tuple(_raw_time(x, "supply") for x in data["supply"])
    population = tuple(_raw_time(x, "population") for x in data["population"])
    capacity = _raw_time(data["capacity"], "vehicle capacity")
    n = len(supply)
    services = tuple(_raw_time(x, "service duration") for x in data["service"])
    travel = data["travel"]
    require(len(population) == len(services) == len(travel) == n >= 1
            and all(len(row) == n for row in travel), "inconsistent original graph dimensions")
    require(not (supply[0] or population[0] or services[0]), "the depot has no action or service")
    require(all(not (s and h) for s, h in zip(supply, population)),
            "each nondepot station has at most one action type")
    if vehicles is not None:
        integer(vehicles, "requested vehicle count")
    registered = integer(data.get("vehicles", 1 if vehicles is None else vehicles), "original vehicle count")
    require(vehicles is None or vehicles == registered, "vehicle count differs from original input")

    limit = _raw_time(data["limit"], "time limit")
    arcs = tuple(tuple(None if x is None else _raw_time(x, "travel duration") for x in row)
                 for row in travel)
    time_unit = _unit([limit, *services, *(x for row in arcs for x in row if x is not None and x <= limit)])
    step = tuple(tuple(None if x is None or x > limit else int((x + services[j]) / time_unit)
                       for j, x in enumerate(row)) for row in arcs)

    capped = [min(x, capacity) for x in supply]
    effective_capacity = min(capacity, sum(capped))
    stock_unit = _unit([effective_capacity, *capped])
    population_unit = _unit(population)
    supply_grid = tuple(int(x / stock_unit) for x in capped)
    population_grid = tuple(int(x / population_unit) for x in population)
    active = min(registered, sum(s > 0 for s in supply_grid), sum(h > 0 for h in population_grid))
    return Graph(supply, population, capacity, registered, supply_grid, population_grid, step,
                 int(limit / time_unit), time_unit, stock_unit, population_unit,
                 int(effective_capacity / stock_unit), active,
                 sum(population_grid), sum(supply_grid))


def station(graph, node):
    node = integer(node, "nondepot station ID", 1)
    require(node < graph.n, f"station {node} is outside the original graph")
    return node


def depot_path_time(graph, path):
    elapsed = 0
    for source, destination in zip((0, *path), (*path, 0)):
        duration = graph.step[source][destination]
        require(duration is not None, f"missing original directed arc {source} -> {destination}")
        elapsed += duration
    return elapsed * graph.time_unit


def objective_numerator(graph, delivery):
    institutions = [(node, people) for node, people in enumerate(graph.original_population) if people]
    served = sum(delivery.get(node, 0) for node, _ in institutions)
    difference = sum(abs(people_j * delivery.get(i, 0) - people_i * delivery.get(j, 0))
                     for (i, people_i), (j, people_j) in combinations(institutions, 2))
    return sum(graph.original_population) * served - difference


def replay_physical(graph, plans):
    """Replay (nondepot path, amounts aligned to path, claimed time or None) records."""
    require(len(plans) <= graph.raw_vehicles, "too many physical vehicles")
    used = set()
    delivery = {}
    route_times = []
    for path, amounts, claimed_time in plans:
        require(len(path) == len(amounts) and path, "route stations and actions must be aligned")
        path = tuple(station(graph, node) for node in path)
        elapsed = depot_path_time(graph, path)
        require(elapsed <= graph.limit * graph.time_unit, f"vehicle exceeds original time limit: {elapsed}")
        if claimed_time is not None:
            require(elapsed == rational(claimed_time, "reported route time"), "reported route time differs")
        route_times.append(str(elapsed))
        load = Fraction(0)
        for node, value in zip(path, amounts):
            require(node not in used, f"station {node} is visited more than once across the fleet")
            used.add(node)
            amount = rational(value, f"amount at station {node}")
            require(amount >= 0, f"negative action at station {node}")
            if graph.original_supply[node]:
                require(amount <= graph.original_supply[node], f"pickup exceeds inventory at station {node}")
                load += amount
            elif graph.original_population[node]:
                delivery[node] = amount
                load -= amount
            else:
                require(amount == 0, f"goods change at a transit-only station {node}")
            require(0 <= load <= graph.original_capacity, f"capacity or load order violated at station {node}")
        require(load == 0, "a vehicle does not return empty")
    population = sum(graph.original_population)
    score = objective_numerator(graph, delivery) / population if population else Fraction(0)
    return score, route_times
