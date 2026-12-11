"""Integer wage and signed pricing on original arcs."""

from dataclasses import dataclass
from functools import cached_property
import heapq
from pathlib import Path
import json
import os
import select
import subprocess
import time

from graph_model import NATIVE_INT_MAX, NativeRangeError, STATION

PRICE_TABLE_LIMIT = 24_000_000
NO_ROUTE = -(1 << 61)


class PriceWorker:
    """A serial pipe. The native program builds a fresh search for each request."""

    def __init__(self):
        self.process = None

    def quote(self, packet, seconds):
        deadline = time.monotonic()+seconds
        if self.process is None:
            command = Path(__file__).with_name('price')
            self.process = subprocess.Popen([str(command),'--serve'],stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE,bufsize=0)
            os.set_blocking(self.process.stdin.fileno(),False)
        process = self.process
        pending = memoryview(packet.encode())
        while pending:
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not select.select([],[process.stdin],[],remaining)[1]:
                self.close(terminate=True)
                return None
            written = process.stdin.write(pending)
            if written:
                pending = pending[written:]
        chunks = []
        while True:
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not select.select([process.stdout],[],[],remaining)[0]:
                self.close(terminate=True)
                return None
            chunk = os.read(process.stdout.fileno(),65536)
            if not chunk:
                raise RuntimeError('persistent pricing worker ended without a reply')
            chunks.append(chunk)
            if chunk.endswith(b'\n'):
                return b''.join(chunks)

    def close(self, *, terminate=False):
        process, self.process = self.process, None
        if process is not None:
            if terminate:
                process.kill()
            process.stdin.close()
            process.stdout.close()
            process.wait(timeout=3)


@dataclass(frozen=True)
class Wage:
    a: int
    b: int
    c: int = 0
    numerator: int = 0
    denominator: int = 1

    def vertex(self, graph):
        return [self.denominator * (self.a * q + self.b * h)
                for q, h in zip(graph['supply'], graph['population'])]

    def order(self, graph, path, capacity=None):
        # The two-node cut recurrence uses scaled integer volumes.
        a = b = 0
        if capacity is None:
            capacity = graph['capacity']
        cap = capacity * self.denominator
        for i in path:
            a, b = (min(a, b) + self.numerator * graph['population'][i],
                    min(b, a + cap) + self.denominator * graph['supply'][i])
        return min(a, b)


def edges(path):
    return zip((0, *path), (*path, 0))


class OriginalArcs:
    def __init__(self, graph):
        self.graph = graph
        self.n = len(graph['supply'])
        self.required = None
        physical_limit = graph['limit']
        times = [[v + service for v, service in zip(row, graph['service'])] for row in graph['travel']]
        # With original zero-time arcs, give every transition a positive clock
        # by lexicographically appending the number of traversed arcs.
        zero_time = any(x == 0 for i, row in enumerate(times) for j, x in enumerate(row) if i != j)
        factor, offset = (self.n, 1) if zero_time else (1, 0)
        self.limit = factor * physical_limit + self.n * offset
        self.cost = [[x * factor + offset if x <= physical_limit and self.allows(i, j) else self.limit + 1
                      for j, x in enumerate(row)] for i, row in enumerate(times)]

    def allows(self, i, j):
        return i != j

    def feasible(self, path):
        if not path or len(set(path)) != len(path) or not all(0 < v < self.n for v in path):
            return False
        trip = tuple(edges(path))
        return self.requirement_met(path, trip) and sum(self.cost[i][j] for i, j in trip) <= self.limit

    def requirement_met(self, path, trip):
        if self.required is None:
            return True
        a, b = self.required
        return b in path if a == STATION else (a, b) in trip

    def compute_incident(self, deadline=None):
        cached = self.__dict__.get('_incident')
        if cached is not None:
            return cached
        c, t, n = self.cost, self.limit, self.n
        out_arcs = [[] for _ in range(n)]
        in_arcs = [[] for _ in range(n)]
        for u, row in enumerate(c):
            if deadline is not None and (u & 7) == 0 and time.monotonic() >= deadline:
                return None
            for v, cost in enumerate(row):
                if v != u and cost <= t:
                    out_arcs[u].append((v, cost))
                    in_arcs[v].append((u, cost))
        cached = out_arcs, in_arcs
        self.__dict__['_incident'] = cached
        return cached

    def compute_neighbors(self, deadline=None):
        cached = self.__dict__.get('neighbors')
        if cached is not None:
            return cached
        incident = self.compute_incident(deadline)
        if incident is None:
            return None
        c, n = self.cost, self.n
        out_arcs, in_arcs = incident
        result = [[]]
        for u in range(1, n):
            if deadline is not None and (u & 7) == 0 and time.monotonic() >= deadline:
                return None
            seen = {v for v, _ in out_arcs[u] if v}
            seen.update(v for v, _ in in_arcs[u] if v)
            result.append(sorted(seen, key=lambda v: (min(c[u][v], c[v][u]), c[u][v] + c[v][u], v)))
        self.__dict__['neighbors'] = result
        return result

    @cached_property
    def neighbors(self):
        # Round trips chosen on the restricted original graph. Memory is only
        # a bound parameter and cannot exclude a simple path.
        return self.compute_neighbors()

    def memory(self, width, deadline=None):
        if not width:
            return [[] for _ in range(self.n)]
        rows = self.compute_neighbors(deadline)
        return None if rows is None else [row[:width] for row in rows]

    def compute_return_times(self, deadline=None):
        cached = self.__dict__.get('return_times')
        if cached is not None:
            return cached
        incident = self.compute_incident(deadline)
        if incident is None:
            return None
        _, in_arcs = incident
        back = [self.limit + 1] * self.n
        back[0] = 0
        heap = [(0, 0)]
        steps = 0
        while heap:
            if deadline is not None and (steps & 63) == 0 and time.monotonic() >= deadline:
                return None
            steps += 1
            dist, u = heapq.heappop(heap)
            if dist != back[u]:
                continue
            for v, cost in in_arcs[u]:
                cand = dist + cost
                if cand < back[v]:
                    back[v] = cand
                    heapq.heappush(heap, (cand, v))
        self.__dict__['return_times'] = back
        return back

    @cached_property
    def return_times(self):
        return self.compute_return_times()


class TableWork:
    """Count the native table allocation and per-layer state and move visits."""
    def __init__(self, domain, deadline=None):
        self.layers = domain.limit+1
        self.phases = 1 if domain.required is None else 2
        self.domain = domain
        self.arcs = None
        incident = domain.compute_incident(deadline)
        if incident is not None:
            out_arcs, _ = incident
            arcs = []
            for u, row in enumerate(out_arcs):
                if deadline is not None and (u & 7) == 0 and time.monotonic() >= deadline:
                    return
                arcs.append({v for v, _ in row if v})
            self.arcs = arcs

    def layout(self, width, deadline=None):
        if self.arcs is None:
            return None
        back = self.domain.compute_return_times(deadline)
        if back is None:
            return None
        memories = self.domain.memory(width, deadline)
        if memories is None:
            return None
        states, visits = 0, []
        for u, memory in enumerate(memories[1:], 1):
            if deadline is not None and (u & 63) == 0 and time.monotonic() >= deadline:
                return None
            masks = 1 << len(memory)
            states += masks
            # A remembered neighbor is excluded by exactly half the masks.
            moves = masks*len(self.arcs[u]) - (masks//2)*len(self.arcs[u].intersection(memory))
            visits.append((back[u], self.phases*(masks+moves)))
        return self.layers*states*self.phases, visits

    def work(self, layout, layers=None):
        cells, visits = layout
        done = self.layers if layers is None else layers
        return cells + sum(max(0,done-home)*visits_per_layer for home,visits_per_layer in visits)


def score(graph, wage, rents, path, triples=()):
    value = sum(wage.denominator * (wage.a * graph['supply'][v] + wage.b * graph['population'][v]) - rents[v]
                for v in path)
    if wage.c:
        value += wage.c * wage.order(graph, path)
    visited = set(path)
    return value - sum(fee for a,b,c,fee in triples if sum(v in visited for v in (a,b,c)) >= 2)


def quote(domain, wage, rents, *, seconds, width, seed=(), triples=(), catalog=64,
          worker=None, cutoff=None):
    start = time.monotonic()
    deadline = start + seconds
    n = domain.n
    if type(width) is not int or not 0 <= width <= 8 or not 0 <= seconds <= 86400:
        raise ValueError('invalid child pricing search budget')
    memory = domain.memory(width)
    vertex = [v - r for v, r in zip(wage.vertex(domain.graph), rents)]
    supply = [wage.c * s * wage.denominator for s in domain.graph['supply']]
    demand = [wage.c * h * wage.numerator for h in domain.graph['population']]
    capacity = wage.c * wage.denominator * domain.graph['capacity']
    seed = tuple(seed)
    if seed and not domain.feasible(seed):
        raise ValueError('seed is outside the original-arc pricing domain')
    optional = domain.required is None
    seed_score = score(domain.graph, wage, rents, seed, triples) if seed else NO_ROUTE
    seed_best = max(0, seed_score) if optional else seed_score
    cap = max(map(abs, (*supply, *demand, *vertex, capacity)))
    if not 0 <= domain.limit < NATIVE_INT_MAX:
        raise NativeRangeError('child pricing horizon exceeds the native int range')
    if n > NATIVE_INT_MAX or (cap * (domain.limit + n + 3) + sum(t[3] for t in triples)) * 10 >= 2**60:
        raise NativeRangeError('child pricing score exceeds the native signed range')
    cells = sum((domain.limit+1) << len(m) for m in memory[1:]) * (1 if optional else 2)
    if cells > PRICE_TABLE_LIMIT:
        raise NativeRangeError('child pricing table exceeds its cell budget')
    required_from, required_to = domain.required or (-1, -1)
    cutoffs = [cutoff]*n if cutoff is None or isinstance(cutoff,int) else cutoff
    limits = [2**60 if k is None else max(-2**60,min(k,2**60)) for k in cutoffs]
    if len(limits)!=n:
        raise ValueError('one cutoff per depot departure is required')

    def incomplete():
        return dict(table_complete=False, built_layers=0, build_seconds=0., exhausted=False,
                    best=seed_best if seed_best != NO_ROUTE else None,
                    path=list(seed if seed_best == seed_score else ()), columns=[],
                    elapsed_seconds=time.monotonic()-start)

    vertices = [' '.join(map(str, [s, h, len(m), *m])) for s, h, m in zip(supply, demand, memory)]
    taxes = [' '.join(map(str, t)) for t in triples]
    lines = [' '.join(map(str,limits)), *taxes, *vertices]
    scores = list(map(str,vertex))
    for row in domain.cost:
        if time.monotonic() >= deadline:
            return incomplete()
        lines.append(' '.join(f'{t} {score}' for t, score in zip(row,scores,strict=True)))
    body = '\n'.join(lines)
    seconds = deadline - time.monotonic()
    # Leave time to deliver the native result before the pipe deadline.
    milliseconds = int((seconds-.005) * 1000)
    if milliseconds <= 0:
        return incomplete()
    header = (f'{n} {domain.limit} {capacity} {required_from} {required_to} {milliseconds} '
              f'{catalog} {seed_best} {len(triples)}')
    packet = f'{header}\n{body}\n'
    if worker is not None:
        raw = worker.quote(packet,seconds)
        if raw is None:
            return incomplete()
    else:
        command = Path(__file__).with_name('price')
        try:
            raw = subprocess.run([str(command)],check=True,capture_output=True,text=True,input=packet,
                                 timeout=seconds).stdout
        except subprocess.TimeoutExpired:
            return incomplete()
    answer = json.loads(raw)
    answer['elapsed_seconds'] = time.monotonic() - start
    if answer.get('cutoff_hit'):
        path = answer['path']
        if (not domain.feasible(path) or score(domain.graph,wage,rents,path,triples)!=answer['best']
                or answer['best'] < limits[path[0]]):
            raise ArithmeticError('invalid cutoff witness')
        return answer
    if answer['table_complete']:
        answer['path'] = answer['path'] or list(seed if seed and seed_best == seed_score else ())
        answer['empty'] = answer['exhausted'] and answer['best'] == NO_ROUTE
        # The upper bound of an empty required domain can be any integer.
        # Keep a finite value below every route score supported by the input.
        floor = -2 * (n + 1) * cap - sum(t[3] for t in triples) - 1
        if answer['best'] == NO_ROUTE:
            answer['best'] = None
        for key in ('bound', 'root_bound'):
            if answer[key] == NO_ROUTE:
                answer[key] = floor
        if answer['path'] and (not domain.feasible(answer['path']) or
                              score(domain.graph, wage, rents, answer['path'], triples) != answer['best']):
            raise ArithmeticError('native price and original-arc witness disagree')
    else:
        answer.update(exhausted=False, best=seed_best if seed_best != NO_ROUTE else None,
                      path=list(seed if seed_best == seed_score else ()), columns=[])
    return answer
