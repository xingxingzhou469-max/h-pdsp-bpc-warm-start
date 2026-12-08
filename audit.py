"""Normalize an original graph and independently replay signed pricing bounds."""

from fractions import Fraction as F
from hashlib import sha256
import json
from math import gcd, lcm
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def scale(values):
    den = lcm(*(q.denominator for q in values))
    integers = [int(q * den) for q in values]
    factor = gcd(*integers) or 1
    return [i // factor for i in integers], F(factor, den)


class Original:
    def __init__(self, blob, data, vehicles=None):
        self.digest = sha256(blob).hexdigest()
        self.K = data.get('vehicles', 1) if vehicles is None else vehicles
        assert type(self.K) is int and self.K >= 0 and data.get('vehicles', self.K) == self.K
        cap, t = F(data['capacity']), F(data['limit'])
        allocation, self.stock_unit = scale([cap, *[min(cap, F(x)) for x in data['supply']]])
        self.cap, *self.stock = allocation
        self.population, self.population_unit = scale(list(map(F, data['population'])))
        assert not any(s and h for s, h in zip(self.stock, self.population))
        n = len(self.stock)
        clock, self.time_unit = scale([t, *map(F, data['service']),
                                     *[t+1 if x is None else F(x) for row in data['travel'] for x in row]])
        self.time = clock[0]
        self.clock = [[clock[1+j] + clock[n+1+i*n+j] for j in range(n)] for i in range(n)]
        self.n = n


def replay_price(domain, proof, cap, *, roads, required, seconds=6, triples=()):
    n = domain.n
    cost, horizon = roads
    assert type(horizon) is int and 0 <= horizon < 2**31 - 1, "native audit horizon outside signed int range"
    assert all(0 <= t <= horizon+1 for row in cost for t in row)
    weights = proof['wage']
    a, b, c, p, q = (weights[v] for v in ('a', 'b', 'c', 'numerator', 'denominator'))
    values = [q*(a*s+b*h)-d for s, h, d in zip(domain.stock, domain.population, proof['rents'], strict=True)]
    assert proof['rents'][0] == 0 and (cap >= 0 or required[1] >= 0)
    width = proof['width']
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

