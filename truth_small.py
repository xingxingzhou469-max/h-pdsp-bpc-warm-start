"""Original-action truth fixtures and certificate tamper tests."""

import json
import os
import random
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_src.original import graph_from_data, objective_numerator, read_json
from audit_src.packing import ceil_sqrt
from audit_src.pricing import Network, PriceReplay
from audit_src.profiles import energy, route_profile
from audit_src.shape import FlowReplay
from audit_src.truth import _rank_vertices, _route_constraints, fleet_truth, physical_paths
from verify import check


def instance(supply, population, arcs, *, capacity, limit, vehicles, service=None):
    n = len(supply)
    travel = [[0 if i == j else None for j in range(n)] for i in range(n)]
    for start, end, duration in arcs:
        travel[start][end] = duration
    return {"supply": supply, "population": population, "travel": travel,
            "capacity": capacity, "limit": limit, "vehicles": vehicles,
            "service": service if service is not None else [0] * n}


def fixtures():
    yield "fractional-transit", instance(
        [0, 0, "0.5", 0, 0], [0, 0, 0, 2, 3],
        [(0, 1, "0.5"), (1, 2, "0.5"), (2, 3, "0.5"), (3, 0, "0.500000000000001"),
         (2, 4, "0.5"), (4, 0, "0.500000000000002")],
        capacity="0.75", limit="2.000000000000002", vehicles=1,
        service=[0, 0, 0, "0.000000000000001", "0.000000000000001"],
    ), Fraction(1, 5)
    yield "capacity-binding", instance(
        [0, 5, 5, 0, 5, 0], [0, 0, 0, 4, 0, 1],
        [(i, (i + 1) % 6, 1) for i in range(6)], capacity=3, limit=6, vehicles=1,
    ), Fraction(21, 5)
    yield "split-imbalance", instance(
        [0, 4, 0, 1, 0], [0, 0, 3, 0, 2],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1), (3, 4, 1), (4, 0, 1)],
        capacity=5, limit=3, vehicles=2,
    ), Fraction(4)
    yield "fractional-load", instance(
        [0, 1, 0, 0], [0, 0, 2, 3],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)], capacity=1, limit=4, vehicles=1,
    ), Fraction(1)
    yield "shared-transit-conflict", instance(
        [0, 0, 2, 0, 2, 0], [0, 0, 0, 1, 0, 1],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1),
         (1, 4, 1), (4, 5, 1), (5, 0, 1)],
        capacity=2, limit=4, vehicles=2,
    ), Fraction(1)
    yield "internal-conflict", instance(
        [0, 2, 2, 0, 0, 0], [0, 0, 0, 0, 1, 1],
        [(0, 1, 1), (1, 3, 1), (3, 4, 1), (4, 0, 1),
         (0, 2, 1), (2, 3, 1), (3, 5, 1), (5, 0, 1)],
        capacity=2, limit=4, vehicles=2,
    ), Fraction(1)
    yield "ordered-imbalance", instance(
        [0, 1, 0, 3, 0, 8, 0], [0, 0, 1, 0, 1, 0, 1],
        [(i, (i + 1) % 7, 1) for i in range(7)], capacity=12, limit=7, vehicles=1,
    ), Fraction(22, 3)
    yield "zero-clock", instance(
        [0, 4, 0, 0], [0, 0, 2, 0],
        [(0, 1, 0), (1, 3, 0), (3, 2, 0), (2, 0, 0), (2, 3, 0)],
        capacity=3, limit=0, vehicles=1,
    ), Fraction(3)
    yield "zero-capacity", instance(
        [0, 4, 0], [0, 0, 1], [(0, 1, 0), (1, 2, 0), (2, 0, 0)],
        capacity=0, limit=0, vehicles=2,
    ), Fraction(0)
    yield "zero-population", instance(
        [0, 4, 0], [0, 0, 0], [(0, 1, 0), (1, 2, 0), (2, 0, 0)],
        capacity=5, limit=0, vehicles=2,
    ), Fraction(0)
    yield "zero-vehicles", instance(
        [0, 4, 0], [0, 0, 1], [(0, 1, 1), (1, 2, 1), (2, 0, 1)],
        capacity=5, limit=3, vehicles=0,
    ), Fraction(0)
    yield "depot-only", instance(
        [0], [0], [], capacity=0, limit=0, vehicles=0,
    ), Fraction(0)
    yield "large-exact-data", instance(
        [0, "9007199254740993/10", 0, 0], [0, 0, 9007199254740993, 0],
        [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)],
        capacity="9007199254740993/10", limit=4, vehicles=1,
    ), Fraction(9007199254740993, 10)
    yield "fine-clock-cycle", instance(
        [0, 2, 0, 0, 0], [0, 0, 1, 0, 0],
        [(0, 1, 1), (1, 2, 1), (2, 0, 1),
         (1, 3, "0.000000000000001"), (3, 4, "0.000000000000001"), (4, 1, "0.000000000000001")],
        capacity=2, limit=4, vehicles=1,
    ), Fraction(2)


def random_fixtures():
    rng = random.Random(20261202)
    for index in range(20):
        n = rng.choice([5, 6, 7])
        supply = [0, rng.randrange(1, 6), 0]
        population = [0, 0, rng.randrange(1, 5)]
        for _ in range(3, n):
            s = rng.randrange(0, 4)
            supply.append(s)
            population.append(0 if s else rng.randrange(0, 5))
        arcs = {(0, 1): 1, (1, 2): 1, (2, 0): 1}
        for i in range(n):
            for j in range(n):
                if i != j and (i, j) not in arcs and rng.random() <= 0.35:
                    arcs[i, j] = rng.randrange(1, 5)
        yield f"random-{index:02d}", instance(
            supply, population, [(*edge, length) for edge, length in arcs.items()],
            capacity=rng.randrange(1, 6), limit=rng.randrange(3, 9), vehicles=rng.randrange(1, 3),
        ), None


def _timely(step, sequence, limit):
    arcs = [step[i][j] for i, j in zip(sequence, sequence[1:])]
    return None not in arcs and sum(arcs) <= limit


def brute_paths(graph):
    """Tiny oracle exhausts station permutations, with independent Floyd relaxed ends."""
    distance = [list(row) for row in graph.step]
    for k in range(graph.n):
        distance[k][k] = 0
    for k in range(graph.n):
        for i in range(graph.n):
            for j in range(graph.n):
                if distance[i][k] is not None and distance[k][j] is not None:
                    candidate = distance[i][k] + distance[k][j]
                    if distance[i][j] is None or candidate < distance[i][j]:
                        distance[i][j] = candidate
    physical, cores = [], []
    for k in range(2, graph.n):
        for path in permutations(range(1, graph.n), k):
            if graph.vehicles and _timely(graph.step, (0, *path, 0), graph.limit) and any(
                graph.supply[v] and any(graph.population[j] for j in path[i + 1:])
                for i, v in enumerate(path)
            ):
                physical.append(path)
            if not graph.supply[path[0]] or not graph.population[path[-1]]:
                continue
            if not _timely(graph.step, path, graph.limit):
                continue
            start, end = distance[0][path[0]], distance[path[-1]][0]
            if start is not None and end is not None and start + end + sum(
                graph.step[i][j] for i, j in zip(path, path[1:])
            ) <= graph.limit:
                cores.append(path)
    return set(physical), cores


def oracle(graph, a, b, rent, metric, *, with_round=False, sector=None):
    rounds = []
    if with_round:
        rounds.append({
            "lambda": [0, *(i % 3 for i in range(1, graph.n))],
            "neighborhoods": [[], *[[i % (graph.n - 1) + 1] for i in range(1, graph.n)]],
            "bound": 0,
        })
    data = {"kind": "original-arc-ng-v1", "metric": metric, "active_round": 0 if rounds else None,
            "rounds": rounds, "positive_bound": sum(max(0, a * s + b * h - p)
                                                    for s, h, p in zip(graph.supply, graph.population, rent))}
    if sector is not None:
        data["sector"] = sector
    return data


def brute_sector_wage(energy_, p, intervals):
    """Find the first integer ceiling through an exact inequality at every m."""
    lo, hi = intervals
    c = (1 - lo * lo) / (1 + lo * lo)
    s = 2 * hi / (1 + hi * hi)
    fallback = ceil_sqrt(energy_)
    for m in range(fallback):
        left = m - c * p
        if left >= 0 and left * left >= s * s * (energy_ - p * p):
            return m
    return fallback


def _infinite_truncation(graph, path, threshold):
    load = served = 0
    for node in path:
        load += graph.supply[node]
        delivery = min(load, threshold * graph.population[node])
        load -= delivery
        served += delivery
    return served


def check_prices(graph, paths, native=None):
    network = Network(graph)
    rent = tuple([0, *(i % 4 for i in range(1, graph.n))])
    a, b = 2, 3
    unlimited = replace(graph, capacity=graph.stock, original_capacity=graph.stock * graph.stock_unit,
                        original_supply=tuple(graph.stock_unit * s for s in graph.supply))
    expected_linear = {}
    expected_norm = {}
    sectors = [
        ([0, 1, 1, 1], (Fraction(0), Fraction(1))),
        ([0, 1, 0, 1], (Fraction(0), Fraction(0))),
        ([1, 3, 3, 4], (Fraction(1, 3), Fraction(3, 4))),
        ([65535, 65536, 1, 1], (Fraction(65535, 65536), Fraction(1))),
    ]
    expected_sector = [dict() for _ in sectors]
    pop_unit = sum(graph.original_population) / graph.people if graph.people else 1
    for path in paths:
        paid = sum(rent[v] for v in path)
        expected_linear[path] = sum(a * graph.supply[v] + b * graph.population[v] for v in path) - paid
        ranks = _route_constraints(unlimited, path)
        numerator = max(objective_numerator(unlimited, d) for d in _rank_vertices(unlimited, ranks))
        norm_energy = numerator / pop_unit / graph.stock_unit
        assert norm_energy.denominator == 1
        expected_norm[path] = ceil_sqrt(4 * a * b * int(norm_energy)) - paid
        p = 2 * a * _infinite_truncation(graph, path, Fraction(b, a))
        for (_, interval), expected in zip(sectors, expected_sector):
            expected[path] = brute_sector_wage(4 * a * b * int(norm_energy), p, interval) - paid
    comparisons = 0
    native_calls = 0
    tests = [("linear", expected_linear, None, None), ("norm", expected_norm, None, None)]
    tests.extend(("sector", e, raw, interval) for (raw, interval), e in zip(sectors, expected_sector))
    for metric, expected, raw_sector, interval in tests:
        for memory in (False, True):
            row = oracle(graph, a, b, rent, metric, with_round=True, sector=raw_sector)
            if not memory:
                row["rounds"][0]["neighborhoods"] = [[] for _ in graph.supply]
            replay = PriceReplay(network, a, b, rent, row, metric=metric, covered_sector=interval,
                                 native=native)
            replay.prepare(0, for_catalog=True)
            if network.positive_steps:
                assert replay.relaxation.global_bound() >= max((0, *expected.values()))
            for threshold in set((0, 1, *expected.values(), *(v + 1 for v in expected.values()))):
                got = set(replay.cover(threshold))
                want = {path for path, price in expected.items() if price >= threshold}
                assert got == want, (metric, threshold, want - got, got - want)
                comparisons += 1
            native_calls += replay.native_calls
    return comparisons, native_calls


def put_graph(path, data):
    payload = json.dumps(data)
    if data["limit"] == "2.000000000000002":
        # Store actual JSON numeric tokens, with more resolution than a binary
        # float can safely preserve when service and travel are added.
        for value in ("0.5", "0.75", "2.000000000000002", "0.500000000000001",
                      "0.500000000000002", "0.000000000000001"):
            payload = payload.replace(json.dumps(value), value)
    path.write_text(payload)
    parsed, digest = read_json(path)
    return graph_from_data(parsed), digest


def check_flow_catalogues(graph, paths, native):
    """Compare both clipped-flow replays with a direct route-cut enumeration."""
    comparisons = native_calls = 0
    network = Network(graph)
    rent = tuple([0, *(i % 3 for i in range(1, graph.n))])
    for num, den, a, b, w in ((2, 3, -2, 1, 4), (3, 2, 3, -1, 5)):
        row = (num, den, a, b, w)
        full = [[], *[[v % (graph.n - 1) + 1] for v in range(1, graph.n)]]
        proof = {"kind": "original-arc-flow-v1", "row": row, "pi": rent,
                 "directions": [0, 2, 4], "neighborhoods": [full, [], [[] for _ in rent]]}
        expected = {}
        for path in paths:
            cut = min(den * sum(graph.supply[v] for v in path[:k])
                      + num * sum(graph.population[v] for v in path[k:])
                      for k in range(len(path) + 1))
            expected[path] = w * cut + sum(a * graph.supply[v] + b * graph.population[v] - rent[v] for v in path)
        replay = FlowReplay(network, row, rent, proof, native)
        for threshold in set((0, 1, *expected.values(), *(v + 1 for v in expected.values()))):
            actual = set(replay.cover(threshold))
            want = {path for path, net in expected.items() if net >= threshold}
            assert actual == want, (row, threshold, want - actual, actual - want)
            comparisons += 1
        native_calls += replay.native_calls
    return comparisons, native_calls


def witness(nodes, amounts):
    return {"nodes": nodes, "amounts": [str(x) for x in amounts]}


def certificate(digest, graph, lower, upper, routes, proof):
    return {"graph_sha256": digest, "vehicles": graph.raw_vehicles, "L": str(lower), "U": str(upper),
            "witness": routes, "proof": proof}


def tamper_tests(base, graphs):
    accepted = {}
    rejected = {}

    def accept(name, graph_name, doc):
        result = check(base / (graph_name + ".json"), doc)
        accepted[name] = result
        return doc

    def reject(name, graph_name, doc, expected_message):
        try:
            check(base / (graph_name + ".json"), doc)
        except ValueError as exc:
            assert expected_message in str(exc), (name, str(exc))
            rejected[name] = str(exc)
            return
        raise AssertionError(f"tamper accepted: {name}")

    def modified(doc, **changes):
        return {**deepcopy(doc), **changes}

    conflict = "internal-conflict"
    graph, digest = graphs[conflict]
    rent = [0] * graph.n
    price = {"kind": "price", "a": 1, "b": 1, "rent": rent, "B": 2,
             "oracle": oracle(graph, 1, 1, rent, "linear")}
    delivery = [witness([1, 3, 4], [1, 0, 1])]
    price_doc = accept("global-price", conflict, certificate(digest, graph, 1, 4, delivery, price))
    catalog = {**price, "kind": "catalog", "target": 1}
    catalog_doc = accept("competition-catalogue", conflict,
                         certificate(digest, graph, 1, 1, delivery, catalog))
    band = {**catalog, "kind": "band", "tail_net": 1}
    band_doc = accept("linear-tail-band", conflict, certificate(digest, graph, 1, 1, delivery, band))
    norm_band = {**band, "metric": "norm", "oracle": oracle(graph, 1, 1, rent, "norm")}
    accept("norm-tail-band", conflict, certificate(digest, graph, 1, 1, delivery, norm_band))
    pivot = {**price, "kind": "pivot", "threshold": 2, "target": 1, "extra_prices": [price]}
    pivot_doc = accept("adaptive-pivot", conflict, certificate(digest, graph, 1, 1, delivery, pivot))
    reject("pivot-omits-essential-route", conflict, modified(pivot_doc, proof={**pivot, "threshold": 3}),
           "pivot catalogue cannot exclude")
    near = [0, 1, 1, 2]
    far = [1, 2, 1, 1]
    sector_first = {**catalog, "metric": "sector", "sector": near,
                    "oracle": oracle(graph, 1, 1, rent, "sector", sector=near)}
    sector_second = {**sector_first, "sector": far, "target": 0,
                     "oracle": oracle(graph, 1, 1, rent, "sector", sector=[0, 1, 1, 1])}
    sector_proof = {"kind": "sectors", "a": 1, "b": 1, "leaves": [sector_first, sector_second]}
    sector_doc = accept("closed-half-angle-sector-partition", conflict,
                        certificate(digest, graph, 1, 1, delivery, sector_proof))
    reject("wrong-graph-digest", conflict, modified(price_doc, graph_sha256="0" * 64), "hash differs")
    reject("lower-score-inflated", conflict, modified(price_doc, L="3/2"), "physical score")
    reject("vehicle-count-swapped", conflict, modified(price_doc, vehicles=1), "vehicle count differs")
    reject("no-return-load", conflict, modified(price_doc, witness=[witness([1, 3, 4], [1, 0, 0])]),
           "does not return empty")
    reject("negative-rent", conflict, modified(price_doc, proof={**price, "rent": [0, -1, 0, 0, 0, 0]}),
           "invalid station rent")
    reject("price-cut-too-low", conflict, modified(price_doc, proof={**price, "B": 1}), "violates the route price")
    reject("omitted-competing-core", conflict,
           modified(catalog_doc, L="0", U="0", witness=[], proof={**catalog, "target": 0}),
           "does not rule out energy")
    reject("tail-box-understated", conflict, modified(band_doc, proof={**band, "tail_net": 2}),
           "does not rule out energy")
    reject("published-upper-too-low", conflict, modified(catalog_doc, L="0", U="1/2", witness=[]),
           "replay proves")
    reject("half-angle-gap", conflict, modified(sector_doc, proof={
        **sector_proof, "leaves": [sector_first, {**sector_second, "sector": [3, 5, 1, 1]}]}),
        "sectors do not join")
    reject("sector-oracle-too-narrow", conflict, modified(sector_doc, proof={
        **sector_proof, "leaves": [sector_first, {**sector_second, "oracle": oracle(
            graph, 1, 1, rent, "sector", sector=[3, 4, 1, 1])}]}), "does not cover the certified leaf")
    reject("sector-coefficients-changed", conflict, modified(sector_doc, proof={
        **sector_proof, "leaves": [sector_first, {**sector_second, "b": 2}]}), "coefficients changed")

    transit = "shared-transit-conflict"
    graph, digest = graphs[transit]
    physical_doc = accept("physical-access-conflict", transit, certificate(
        digest, graph, 1, 1, [witness([1, 2, 3], [0, 1, 1])], {"kind": "physical", "target": 1}))
    reject("zero-action-site-shared", transit,
           modified(physical_doc, witness=[witness([1, 2, 3], [0, 1, 1]),
                                            witness([1, 4, 5], [0, 1, 1])]), "visited more than once")
    reject("physical-target-too-low", transit,
           modified(physical_doc, L="0", U="0", witness=[], proof={"kind": "physical", "target": 0}),
           "original physical fleet scores")

    fractional = "fractional-transit"
    graph, digest = graphs[fractional]
    precision = accept("exact-fractional-original-clock", fractional, certificate(
        digest, graph, "1/5", "1/5", [witness([1, 2, 3], [0, 2, 2])], {"kind": "physical", "target": 4}))
    shape_box = [0, 2, 0, 5]
    flow = [2, 5, 0, 0, 16]
    flow_rents = [0] * graph.n
    flow_oracle = {"kind": "original-arc-flow-v1", "row": flow, "pi": flow_rents, "directions": [0, 2, 4]}
    shape = {"kind": "shape", "upper": 4,
             "rows": [{"row": flow, "pi": flow_rents, "B": 64, "total": 64, "oracle": flow_oracle}],
             "tree": {"box": shape_box, "upper": 4, "split": [0, 1],
                      "children": [{"box": [0, 1, 0, 5], "upper": 4},
                                   {"box": [2, 2, 0, 5], "upper": 4}]}}
    shape_doc = accept("shared-shape-resource-rows", fractional,
                       modified(precision, proof=shape))
    gap = deepcopy(shape)
    gap["tree"]["children"][1]["box"][0] = 1
    reject("shape-grid-overlap", fractional, modified(shape_doc, proof=gap), "shape child leaves")
    low = deepcopy(shape)
    low["rows"][0]["B"] = 63
    reject("shape-route-cap-too-low", fractional, modified(shape_doc, proof=low), "shape route-price violation")
    low = deepcopy(shape)
    low["tree"]["children"][1]["upper"] = 3
    reject("shape-grid-cap-too-low", fractional, modified(shape_doc, proof=low), "shape resource grid admits")
    with_rent = deepcopy(shape)
    rent_limited = [0, 0, 10, 4, 6]
    local_row = [1, 5, 0, 0, 16]
    child = with_rent["tree"]["children"][0]
    child.update(upper=2, local={
        "box": child["box"], "target": 2, "row": local_row, "pi": rent_limited,
        "B": 18, "total": 38, "box_rent": 15, "gross_floor": 48, "threshold": 33,
        "oracle": {**flow_oracle, "row": local_row, "pi": rent_limited},
    })
    rent_doc = accept("shape-box-rent-relaxation", fractional, modified(shape_doc, proof=with_rent))
    bad_rent = deepcopy(with_rent)
    bad_rent["tree"]["children"][0]["local"]["box_rent"] -= 1
    reject("shape-box-rent-understated", fractional, modified(rent_doc, proof=bad_rent),
           "shape box rent differs")
    reject("one-femtosecond-over-clock", fractional,
           modified(precision, witness=[witness([1, 2, 4], [0, 2, 2])]), "exceeds original time limit")
    reject("nonexistent-original-arc", fractional,
           modified(precision, witness=[witness([2, 3], [2, 2])]), "missing original directed arc")

    fractional = "fractional-load"
    graph, digest = graphs[fractional]
    accept("fractional-optimal-load", fractional, certificate(
        digest, graph, 1, 1, [witness([1, 2, 3], [1, "2/5", "3/5"])], {"kind": "stock"}))

    cap = "capacity-binding"
    graph, digest = graphs[cap]
    cap_doc = certificate(digest, graph, Fraction(21, 5), Fraction(21, 5),
                          [witness([1, 2, 3, 4, 5], [1, 0, 1, 1, 1])],
                          {"kind": "physical", "target": 7})
    accept("capacity-original-witness", cap, cap_doc)
    reject("capacity-hidden-by-other-stop", cap,
           modified(cap_doc, witness=[witness([1, 2, 3, 4, 5], [1, 1, 1, 0, 1])]),
           "capacity or load order violated")
    for name in ("zero-population", "zero-vehicles", "depot-only"):
        graph, digest = graphs[name]
        accept(name, name, certificate(digest, graph, 0, 0, [], {"kind": "stock"}))
    name = "large-exact-data"
    graph, digest = graphs[name]
    value = Fraction(9007199254740993, 10)
    large_doc = accept("large-exact-stock-and-return-transit", name, certificate(
        digest, graph, value, value, [witness([1, 2, 3], [1, 1, 0])], {"kind": "stock"}))
    reject("omitted-return-transit", name,
           modified(large_doc, witness=[witness([1, 2], [1, 1])]), "missing original directed arc")

    # This local row alone only bounds the box by 4. Reconstructing all
    # competing cores closes it at 1 because each uses the same transit station.
    graph, digest = graphs[conflict]
    box = [0, 2, 0, 2]
    row = [1, 1, 0, 0, 32]
    rents = [0] * graph.n
    local_oracle = {"kind": "original-arc-flow-v1", "row": row, "pi": rents, "directions": [0, 4]}
    local = {"box": box, "target": 1, "row": row, "pi": rents, "B": 32, "oracle": local_oracle,
             "total": 64, "gross_floor": 32, "threshold": 0, "catalogue_count": 4}
    local_tree = {"kind": "shape", "upper": 1,
                  "tree": {"box": box, "upper": 4, "local": local, "split": [0, 1],
                           "children": [{"box": [0, 1, 0, 2], "upper": 1},
                                        {"box": [2, 2, 0, 2], "upper": 1}]}}
    local_doc = accept("shape-local-competitive-catalogue", conflict,
                       certificate(digest, graph, 1, 1, delivery, local_tree))
    wrong_count = deepcopy(local_tree)
    wrong_count["tree"]["local"]["catalogue_count"] = 3
    reject("shape-catalogue-deleted-order", conflict, modified(local_doc, proof=wrong_count),
           "shape catalogue count differs")
    wrong_scope = deepcopy(local_tree)
    wrong_scope["tree"]["local"]["box"] = [0, 1, 0, 2]
    reject("shape-ancestor-proof-too-narrow", conflict, modified(local_doc, proof=wrong_scope),
           "shape local proof does not cover")
    return accepted, rejected


def main():
    rows = {}
    checks = 0
    native_calls = 0
    flow_checks = flow_native_calls = 0
    requested = os.environ.get("HPDSP_AUDIT_NATIVE")
    native = str(Path(requested).resolve()) if requested else None
    requested_flow = os.environ.get("HPDSP_AUDIT_NATIVE_FLOW")
    native_flow = str(Path(requested_flow).resolve()) if requested_flow else None
    with TemporaryDirectory(prefix="truth_io_", dir=Path(__file__).parent) as temporary:
        base = Path(temporary)
        graphs = {}
        for name, raw, expected in [*fixtures(), *random_fixtures()]:
            graph, digest = put_graph(base / (name + ".json"), raw)
            graphs[name] = graph, digest
            physical, cores = brute_paths(graph)
            assert set(physical_paths(graph)) == physical, name

            def compare_profile(paths, truth):
                profile = [route_profile(graph, path) for path in paths]
                upper = graph.stock_unit * energy(profile) / graph.people if graph.people else 0
                assert upper == truth, (name, paths, upper, truth)

            best, stats = fleet_truth(graph, observe=compare_profile)
            assert expected is None or best == expected, (name, best, expected)
            comparisons, native_comparisons = check_prices(graph, cores, native)
            flow_comparisons, flow_native = check_flow_catalogues(graph, cores, native_flow)
            rows[name] = {"true_F": str(best), "relaxed_orders": len(cores),
                          "threshold_set_comparisons": comparisons, **stats}
            checks += comparisons
            native_calls += native_comparisons
            flow_checks += flow_comparisons
            flow_native_calls += flow_native
        accepted, rejected = tamper_tests(base, graphs)
    print(json.dumps({"ok": True, "graphs": len(rows), "threshold_set_comparisons": checks,
                      "native_threshold_set_replays": native_calls,
                      "clipped_flow_threshold_set_comparisons": flow_checks,
                      "native_clipped_flow_threshold_replays": flow_native_calls,
                      "exact_vertices": sum(row["exact_vertices"] for row in rows.values()),
                      "physical_fleets": sum(row["physical_fleets"] for row in rows.values()),
                      "accepted": accepted, "tamper_rejected": rejected, "fixtures": rows}, indent=2))


if __name__ == "__main__":
    main()
