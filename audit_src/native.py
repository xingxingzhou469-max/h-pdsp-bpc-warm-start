"""Optional independent native enumeration of the linear core superset."""

import subprocess


def supports(network, weight, penalty, masks, threshold):
    n, limit = network.graph.n, network.graph.limit
    if n > 256 or limit > 4096 or not network.positive_steps:
        return False
    if any(mask.bit_count() > 7 for mask in masks):
        return False
    cells = sum((limit - network.depart[v] + 1) << masks[v].bit_count() for v in network.nodes)
    # Account for every table transition, prefix, suffix compensation and
    # subtraction in signed 64-bit arithmetic. Large values stay in Python.
    margin = max(abs(threshold), sum(abs(x) for x in weight), sum(penalty),
                 (limit + 1) * max(abs(w - p) for w, p in zip(weight, penalty)))
    return cells <= 4_000_000 and margin < 2**59


def _input(network, weight, penalty, masks, threshold):
    limit = network.graph.limit
    nodes, roots = set(network.nodes), set(network.roots)
    yield f"{network.graph.n} {limit} {threshold}\n"
    for vertex in range(network.graph.n):
        depart = network.depart[vertex] if vertex in nodes else -1
        finish = network.finish[vertex] if vertex in nodes else -1
        stop = network.stop[vertex]
        terminal = stop if stop is not None and stop <= limit else -1
        local = [v for v in range(1, network.graph.n) if masks[vertex] & (1 << v)]
        edges = network.edges[vertex]
        fields = [weight[vertex], penalty[vertex], depart, finish, terminal, int(vertex in roots),
                  len(local), len(edges), *local]
        fields.extend(value for need, duration, dest, _ in edges for value in (dest, duration, need))
        yield " ".join(map(str, fields)) + "\n"


def _paths(binary, data, done):
    process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        process.stdin.writelines(data)
        process.stdin.close()
        count = None
        for line in process.stdout:
            kind, *fields = line.split()
            if kind == "P" and count is None:
                yield tuple(map(int, fields))
            elif kind == "DONE" and len(fields) == 1 and count is None:
                count = int(fields[0])
            else:
                raise ValueError("invalid independent native replay output")
        if process.wait() or count is None:
            error = process.stderr.read().strip()
            raise ValueError(f"incomplete independent native replay: {error}")
        done(count)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        process.stdout.close()
        process.stderr.close()


def core_paths(binary, network, weight, penalty, masks, threshold, done):
    return _paths(binary, _input(network, weight, penalty, masks, threshold), done)


def supports_flow(network, row, rent, directions, threshold, scale, triples):
    graph = network.graph
    num, den, a, b, w = row
    if not 1 <= scale <= 256 or len(directions) > 5:
        return False
    fees = sum(fee for _, _, _, fee in triples)
    margin = scale * (max(abs(threshold), abs(a) * graph.stock + abs(b) * graph.people + sum(rent) + fees)
                      + w * (den * graph.stock + num * graph.people))
    if margin >= 2**58 or max(num, den, abs(a), abs(b), w) >= 2**58:
        return False
    zeros = (0,) * graph.n
    cells = 0
    for _, weights, memory in directions:
        masks = memory if memory is not None else zeros
        if not supports(network, weights, zeros, masks, scale * threshold):
            return False
        cells += sum((graph.limit - network.depart[v] + 1) << masks[v].bit_count() for v in network.nodes)
    return cells <= 8_000_000


def _flow_input(network, row, rent, directions, threshold, scale, triples):
    graph = network.graph
    limit = graph.limit
    nodes, roots = set(network.nodes), set(network.roots)
    yield " ".join(map(str, (graph.n, limit, threshold, *row, len(directions), scale, len(triples)))) + "\n"
    for vertex in range(graph.n):
        depart = network.depart[vertex] if vertex in nodes else -1
        finish = network.finish[vertex] if vertex in nodes else -1
        stop = network.stop[vertex]
        terminal = stop if stop is not None and stop <= limit else -1
        edges = network.edges[vertex]
        fields = [graph.supply[vertex], graph.population[vertex], rent[vertex], depart, finish,
                  terminal, int(vertex in roots), len(edges)]
        fields.extend(v for need, duration, dest, _ in edges for v in (dest, duration, need))
        yield " ".join(map(str, fields)) + "\n"
    for direction, _, memory in directions:
        yield f"{direction}\n"
        for mask in (memory if memory is not None else (0,) * graph.n):
            stations = [v for v in range(1, graph.n) if mask & (1 << v)]
            yield " ".join(map(str, (len(stations), *stations))) + "\n"
    for tax in triples:
        yield " ".join(map(str, tax)) + "\n"


def flow_paths(binary, network, row, rent, directions, threshold, done, scale, triples):
    return _paths(binary, _flow_input(network, row, rent, directions, threshold, scale, triples), done)
