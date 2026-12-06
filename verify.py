"""Verify published intervals from raw graph files with Python's standard library."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

from audit_src.original import graph_from_data, integer, rational, read_json, replay_physical, require
from audit_src.packing import ceil_sqrt, counter_band, counter_pack
from audit_src.pivot import counter_pivot
from audit_src.pricing import Network, PriceReplay, parse_price, sector_interval
from audit_src.shape import reprice_flow, replay_tree
from audit_src.truth import fleet_truth


def _lower(graph, witness):
    plans = [
        (route["nodes"], [graph.stock_unit * rational(value, "normalized route action")
                          for value in route["amounts"]], route.get("time"))
        for route in witness
    ]
    return replay_physical(graph, plans)


def _replay_price(graph, graph_key, proof, cache, covered_sector=None):
    a, b, rent, bound = parse_price(graph, proof)
    metric = proof.get("metric", "linear")
    network = cache.get(("network", graph_key))
    if network is None:
        network = cache[("network", graph_key)] = Network(graph)
    replay = PriceReplay(network, a, b, rent, proof["oracle"], cache.setdefault("relaxation", []),
                         metric=metric, covered_sector=covered_sector, native=cache.get("native"))
    key = "price", graph_key, a, b, rent, bound, metric, replay.wage_sector
    price_method = cache.get(key)
    if price_method is None:
        price_method = replay.prepare(bound)
        if price_method is None:
            violation = next(replay.cover(bound + 1), None)
            require(violation is None, f"original-arc core violates the route price {bound}: {violation}")
            price_method = "elementary-coverage"
        cache[key] = price_method
    return replay, (a, b, rent, bound), price_method


def _upper_pivot(graph, graph_key, proof, cache, stock_cap):
    target = integer(proof["target"], "pivot energy target")
    threshold = proof["threshold"]
    require(type(threshold) is int, "pivot catalogue threshold must be an integer")
    rows, methods = [], []
    anchor = None
    cap = stock_cap
    for row in (proof, *proof.get("extra_prices", [])):
        require(row.get("metric", "linear") == "linear", "pivot prices must be linear")
        replay, coefficients, method = _replay_price(graph, graph_key, row, cache)
        if anchor is None:
            anchor = replay
        rows.append(coefficients)
        methods.append(method)
        a, b, rent, bound = coefficients
        payment = sum(rent) + graph.vehicles * bound
        cap = min(cap, payment * payment // (4 * a * b))
    stats = {"proof": "pivot", "global_prices": methods}
    if target >= cap:
        return cap, stats
    if anchor.relaxation is None:
        anchor.prepare(threshold, for_catalog=True)
    anchor.states = 0
    counterexample, measures = counter_pivot(graph, anchor.cover(threshold), rows, threshold, target)
    require(counterexample is None, f"pivot catalogue cannot exclude energy above {target}: {counterexample}")
    return target, {**stats, **measures, "threshold": threshold, "catalogue_search_nodes": anchor.states}


def _upper_shape(graph, graph_key, proof, cache):
    network = cache.get(("network", graph_key))
    if network is None:
        network = cache[("network", graph_key)] = Network(graph)
    linear = []
    for row in proof.get("linear_rows", []):
        bound = row["proof"]
        require(bound.get("metric", "linear") == "linear", "shape resource rows need linear wages")
        if "rent" not in bound:
            bound = {**bound, "rent": bound["pi"]}
        _, (a, b, rent, B), _ = _replay_price(graph, graph_key, bound, cache)
        total = sum(rent) + graph.vehicles * B
        require((row["a"], row["b"], row["total"]) == (a, b, total),
                "shape linear row differs from its checked route-price proof")
        linear.append((a, b, total))
    clipped = []
    for row in proof.get("rows", []):
        raw, _, _, total, _ = reprice_flow(network, row, cache)
        clipped.append((*raw, total))
    return replay_tree(network, proof, linear, clipped, cache)


def _upper(graph, graph_key, proof, cache, covered_sector=None):
    stock_cap = graph.stock * graph.people if graph.vehicles else 0
    kind = proof["kind"]
    if kind == "sectors":
        require(covered_sector is None, "sector partitions must be listed at the top level")
        root_a = integer(proof["a"], "sector supply coefficient", 1)
        root_b = integer(proof["b"], "sector population coefficient", 1)
        through = Fraction(0)
        ceilings, rows = [], []
        for leaf in proof["leaves"]:
            lo, hi = sector_interval(leaf["sector"])
            require(through == lo, f"half-angle sectors do not join at {through}")
            require(leaf["kind"] in ("price", "catalog", "band"), "unsupported sector leaf proof")
            require(leaf["a"] == root_a and leaf["b"] == root_b, "half-angle sector coefficients changed")
            ceiling, row = _upper(graph, graph_key, leaf, cache, covered_sector=(lo, hi))
            ceilings.append(ceiling)
            rows.append({"half_angle": [str(lo), str(hi)], "normalized_energy_bound": ceiling, **row})
            through = hi
        require(through == 1, "half-angle sectors do not cover [0,1]")
        return max(ceilings), {"proof": kind, "leaves": rows}
    if kind == "stock":
        return stock_cap, {"proof": "stock"}
    if kind == "shape":
        require(covered_sector is None, "shape proof requires the original full resource domain")
        return _upper_shape(graph, graph_key, proof, cache)
    if kind == "pivot":
        require(covered_sector is None, "pivot proof requires global linear pricing")
        return _upper_pivot(graph, graph_key, proof, cache, stock_cap)
    if kind == "physical":
        target = integer(proof["target"], "physical energy target")
        best, stats = fleet_truth(graph)
        exact = best * graph.people / graph.stock_unit
        require(exact <= target, f"original physical fleet scores {best}, above claimed target {target}")
        return min(target, stock_cap), {"proof": kind, "physical_optimum": str(best), **stats}
    require(kind in ("price", "catalog", "band"), f"unsupported upper proof {kind!r}")
    replay, (a, b, rent, bound), price_method = _replay_price(graph, graph_key, proof, cache, covered_sector)
    metric = replay.metric
    payment = sum(rent) + graph.vehicles * bound
    cap = min(stock_cap, payment * payment // (4 * a * b))
    stats = {"proof": kind, "metric": metric, "global_price": price_method, "price_search_nodes": replay.states}
    if kind == "price":
        return cap, stats

    target = integer(proof["target"], "catalogue energy target")
    if target >= cap:
        return cap, stats
    need = ceil_sqrt(4 * a * b * (target + 1))
    all_route_threshold = need - sum(rent) - (graph.vehicles - 1) * bound
    use_tail_box = False
    if kind == "band":
        tail_net = proof["tail_net"]
        require(type(tail_net) is int, "tail net-price cutoff must be an integer")
        use_tail_box = tail_net >= all_route_threshold
    threshold = tail_net + 1 if use_tail_box else all_route_threshold
    if replay.relaxation is None:
        replay.prepare(threshold, for_catalog=True)
    replay.states = 0
    wages = replay.wage if metric != "linear" else None
    in_sector = replay.fleet_in_sector if covered_sector is not None else None
    if use_tail_box:
        competing_pack, pack_stats = counter_band(graph, replay.cover(threshold), a, b, rent,
                                                  tail_net, target, metric=metric, wage_of=wages,
                                                  in_sector=in_sector)
    else:
        competing_pack, pack_stats = counter_pack(graph, replay.cover(threshold), a, b, target,
                                                  wage_of=wages, in_sector=in_sector)
    require(competing_pack is None,
            f"catalogue does not rule out energy above {target}: {competing_pack}")
    stats.update(pack_stats, threshold=threshold, catalogue_search_nodes=replay.states)
    if replay.native_calls:
        stats["native_core_calls"] = replay.native_calls
    return target, stats


def check(path, doc, *, cache=None, vehicles=None):
    """Check the raw file hash, original physical score and a sufficient global proof."""
    raw, digest = read_json(path)
    require(doc["graph_sha256"] == digest, "original graph hash differs from certificate")
    raw_vehicles = integer(doc["vehicles"], "certificate vehicle count")
    if vehicles is not None:
        require(raw_vehicles == integer(vehicles, "expected vehicle count"), "unexpected vehicle count")
    graph = graph_from_data(raw, raw_vehicles)
    lower = rational(doc["L"], "published lower endpoint")
    upper = rational(doc["U"], "published upper endpoint")
    actual_lower, times = _lower(graph, doc["witness"])
    require(actual_lower == lower, f"physical score is {actual_lower}, published L is {lower}")
    require(lower <= upper, "published interval is reversed")
    if cache is None:
        cache = {}
    index, stats = _upper(graph, (digest, raw_vehicles), doc["proof"], cache)
    proved_upper = index * graph.stock_unit / graph.people if graph.people else Fraction(0)
    require(upper >= proved_upper, f"published U is {upper}, replay proves {proved_upper}")
    return {"ok": True, "L": str(lower), "U": str(upper), "proved_U": str(proved_upper),
            "normalized_energy_bound": index, "graph_sha256": digest, "vehicles": raw_vehicles,
            "active_vehicles": graph.vehicles, "route_times": times, **stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("check")
    command.add_argument("graph")
    command.add_argument("certificate", nargs="+")
    command.add_argument("--vehicles", type=int)
    command.add_argument("--native", type=Path)
    command.add_argument("--native-flow", type=Path)
    args = parser.parse_args()
    cache = {"native": str(args.native.resolve())} if args.native is not None else {}
    if args.native_flow is not None:
        cache["native_flow"] = str(args.native_flow.resolve())
    output = []
    try:
        for certificate in args.certificate:
            doc, _ = read_json(certificate)
            output.append(check(args.graph, doc, cache=cache, vehicles=args.vehicles))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(output[0] if len(output) == 1 else output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
