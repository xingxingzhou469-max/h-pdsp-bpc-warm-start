"""Normalize an original graph and independently replay signed pricing bounds."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


class Original:
    def __init__(self, blob, graph):
        self.digest = sha256(blob).hexdigest()
        self.K = graph.raw_vehicles
        self.cap, self.stock, self.stock_unit = graph.capacity, graph.supply, graph.stock_unit
        self.population, self.population_unit = graph.population, graph.population_unit
        self.time, self.time_unit, self.clock = graph.limit, graph.time_unit, graph.step
        self.n = graph.n


def replay_price(domain, proof, cap, *, roads, required, seconds=15, triples=()):
    n = domain.n
    cost, horizon = roads
    assert type(horizon) is int and 0 <= horizon < 2**31 - 1, "native audit horizon outside signed int range"
    assert all(type(t) is int and 0 <= t <= horizon+1 for row in cost for t in row)
    assert type(seconds) is int and 0 < seconds <= 2**31-1
    assert type(cap) is int and (cap >= 0 or required[1] >= 0)
    a, b, c, p, q = (proof['wage'][v] for v in ('a', 'b', 'c', 'numerator', 'denominator'))
    rent, width = proof['rents'], proof['width']
    assert all(type(x) is int for x in (a, b, c, p, q)) and q > 0 and c >= 0 and p >= 0
    assert all(type(r) is int and r >= 0 for r in rent) and rent[0] == 0
    assert type(width) is int and 0 <= width <= 8
    assert all(len(row) == 4 and all(type(x) is int for x in row) for row in triples)
    values = [q*(a*s+b*h)-d for s, h, d in zip(domain.stock, domain.population, rent, strict=True)]
    memory = [[], *[sorted((v for v in range(1, n) if v != u and (cost[u][v] <= horizon or cost[v][u] <= horizon)),
                           key=lambda v: (min(cost[u][v], cost[v][u]), cost[u][v] + cost[v][u], v))[:width]
                   for u in range(1, n)]]
    header = (n, horizon, c*q*domain.cap, *required, cap, seconds, len(triples))
    vertex = [(c*q*s, c*p*h, len(m), *m)
              for s, h, m in zip(domain.stock, domain.population, memory, strict=True)]
    roadrows = [tuple(z for j, t in enumerate(row) for z in (t, values[j])) for row in cost]
    # Isolate the native verifier from integers outside its signed search range.
    assert abs(cap) < 2**60
    magnitude = max(abs(c*q*domain.cap),
                    *(abs(z) for row in roadrows for z in row[1::2]),
                    *(abs(x) for row in vertex for x in row[:2]))
    assert (magnitude*(horizon+n+3)+sum(t[3] for t in triples))*10 < 2**60
    assert sum((horizon+1) << len(m) for m in memory[1:])*(2 if required[1]>=0 else 1) <= 24_000_000
    packet = '\n'.join(' '.join(map(str, row)) for row in (header, *triples, *vertex, *roadrows)) + '\n'
    run = subprocess.run([str(HERE/'audit_price')], input=packet, text=True, capture_output=True,
                         timeout=seconds+2, check=True)
    return json.loads(run.stdout)

