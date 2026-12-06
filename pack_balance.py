"""Original-arc integer ownership refinement for a resource-shape box."""

from fractions import Fraction
from functools import lru_cache
from time import monotonic


class WorkLimit(Exception):
    pass


def least_times(items, top, sentinel):
    """Exact resource subset lower bounds on additive original-arc clock charges."""
    table = [0] + [sentinel] * top
    reached = 0
    for weight, charge in items:
        if weight > top:
            continue
        for total in range(min(reached, top - weight), -1, -1):
            candidate = table[total] + charge
            if candidate < table[total + weight]:
                table[total + weight] = candidate
        reached = min(top, reached + weight)
    return table


def eligible_nodes(g):
    """A visited core node must have an original-arc access via both roles."""
    n = len(g['supply'])
    T = g['limit']
    def shortest(seed, reverse=False, neutral_depot=False):
        pending = list(range(int(neutral_depot), n))
        while pending:
            u = min(pending, key=seed.__getitem__)
            pending.remove(u)
            if seed[u] > T:
                break
            for v in pending:
                i, j = (v, u) if reverse else (u, v)
                cost = g['travel'][i][j] + g['service'][j]
                seed[v] = min(seed[v], seed[u] + cost)
        return seed

    start = shortest([0] + [T + 1] * (n - 1))
    back = shortest([0] + [T + 1] * (n - 1), reverse=True)
    from_stock = shortest([start[i] if q else T + 1 for i, q in enumerate(g['supply'])],
                          neutral_depot=True)
    to_people = shortest([back[i] if h else T + 1 for i, h in enumerate(g['population'])],
                         reverse=True, neutral_depot=True)
    return [i for i in range(1, n) if from_stock[i] + to_people[i] <= T]


def clock_rows(g):
    n = len(g['supply'])
    source_clock = [[x + g['service'][i] for x in row] for i, row in enumerate(g['travel'])]
    dest_clock = [[x + g['service'][j] for j, x in enumerate(row)] for row in g['travel']]
    if n < 3:
        return []
    outgoing = [min(source_clock[i][j] for j in range(n) if j != i) for i in range(n)]
    incoming = [min(dest_clock[j][i] for j in range(n) if j != i) for i in range(n)]
    distinct = []
    for i in range(n):
        a, b = sorted((dest_clock[j][i], j) for j in range(n) if j != i)[:2]
        x, y = sorted((source_clock[i][j], j) for j in range(n) if j != i)[:2]
        distinct.append(a[0] + x[0] if a[1] != x[1] else min(a[0] + y[0], b[0] + x[0]))
    return [(g['limit'], outgoing), (g['limit'], incoming), (2 * g['limit'], distinct)]


class Ownership:
    def __init__(self, items, tick):
        self.items = sorted(items, reverse=True)
        self.total = [0] * (len(items) + 1)
        self.subsets = [1] * (len(items) + 1)
        for i in range(len(items) - 1, -1, -1):
            q = self.items[i]
            tail = self.subsets[i + 1]
            self.subsets[i] = tail | (tail << q)
            self.total[i] = self.total[i + 1] + q
        self.tick = tick
        self.fit = lru_cache(maxsize=64000)(self._fit)

    def _fit(self, i, bins):
        self.tick()
        if not bins:
            return True
        needed = sum(bins)
        if needed > self.total[i] or any(not self.subsets[i] >> b & 1 for b in bins):
            return False
        if len(bins) == 1:
            return True
        value = self.items[i]
        for j, left in enumerate(bins):
            if left < value or (j and left == bins[j - 1]):
                continue
            next_bins = bins[:j] + bins[j + 1:] + ((left - value,) if left != value else ())
            if self.fit(i + 1, tuple(sorted(next_bins))):
                return True
        return needed <= self.total[i + 1] and self.fit(i + 1, bins)


class Balance:
    def __init__(self, graph, *, max_axis=24000, max_work=150000, max_setup=8_000_000, deadline=None):
        self.g = graph
        self.supply, self.population = graph['supply'], graph['population']
        self.stock, self.people = sum(self.supply), sum(self.population)
        self.deadline, self.max_work, self.work = deadline, max_work, 0
        self.eligible = []
        self.rows = []
        self.limited = (max(self.stock, self.people) > max_axis or
                        len(self.supply) * (self.stock + self.people) > max_setup or
                        (deadline is not None and monotonic() >= deadline))
        if self.limited or not self.stock or not self.people:
            return
        self.eligible = eligible_nodes(graph)
        self.stock_owner = Ownership([self.supply[i] for i in self.eligible if self.supply[i]], self.tick)
        self.pop_owner = Ownership([self.population[i] for i in self.eligible if self.population[i]], self.tick)
        for T, charges in clock_rows(graph):
            if deadline is not None and monotonic() >= deadline:
                self.limited = True
                return
            qs = [(self.supply[i], charges[i]) for i in self.eligible if self.supply[i]]
            hs = [(self.population[i], charges[i]) for i in self.eligible if self.population[i]]
            sentinel = T * graph['vehicles'] + sum(charges) + 1
            self.rows.append((T - charges[0], least_times(qs, self.stock, sentinel),
                              least_times(hs, self.people, sentinel)))

    def tick(self):
        self.work += 1
        if self.work > self.max_work or (self.deadline is not None and self.work % 64 == 0
                                        and monotonic() >= self.deadline):
            raise WorkLimit

    def partitions(self, stock, people, budget, *, limit=1, lo_stock=1, hi_stock=None, counts=None):
        """Produce resource types satisfying the original-arc necessary conditions."""
        K = self.g['vehicles']
        if not stock or not people or not K or budget < 0:
            return []
        if self.limited:
            raise WorkLimit
        if not self.stock_owner.subsets[0] >> stock & 1 or not self.pop_owner.subsets[0] >> people & 1:
            return []
        clocks = [m for m in (range(1, K + 1) if counts is None else counts)
                  if all(q[stock] + h[people] <= m * cap for cap, q, h in self.rows)]
        hi_stock = min(stock, stock if hi_stock is None else hi_stock)
        types = []
        for s in range(lo_stock, hi_stock + 1):
            self.tick()
            if not self.stock_owner.subsets[0] >> s & 1:
                continue
            lo_h = max(1, (people * s - budget + stock - 1) // stock)
            hi_h = min(people, (people * s + budget) // stock)
            for h in range(lo_h, hi_h + 1):
                self.tick()
                if self.pop_owner.subsets[0] >> h & 1 and all(q[s] + p[h] <= cap for cap, q, p in self.rows):
                    types.append((s, h))
        types.sort(key=lambda pair: (Fraction(*pair), pair))
        index = {p: j for j, p in enumerate(types)}
        prefixes, answers = [], []

        def visit(i, q, h, m, left, all_budget):
            self.tick()
            if m == 1:
                key = index.get((q, h), -1)
                if key < i:
                    return
                groups = tuple(prefixes) + ((q, h),)
                if not self.stock_owner.fit(0, tuple(sorted(s for s, _ in groups))):
                    return
                if not self.pop_owner.fit(0, tuple(sorted(p for _, p in groups))):
                    return
                answers.append((all_budget - left, groups))
                return
            if any(times[q] + pop[h] > m * cap for cap, times, pop in self.rows):
                return
            for j in range(i, len(types)):
                self.tick()
                s, p = types[j]
                extra = q * p - h * s
                if extra < 0:
                    break
                if extra > left or s >= q or p >= h:
                    continue
                prefixes.append((s, p))
                visit(j, q - s, h - p, m - 1, left - extra, all_budget)
                prefixes.pop()
                if len(answers) >= limit:
                    return

        for count in clocks:
            visit(0, stock, people, count, budget, budget)
            if len(answers) >= limit:
                break
        return answers


def check_box(g, box, target, *, max_cells=96, max_axis=24000, max_work=150000,
              deadline=None, model=None):
    """Refute an integer box or return an open cell and a relaxed ownership pattern."""
    q0, q1, h0, h1 = box
    if not (0 <= q0 <= q1 <= sum(g['supply']) and 0 <= h0 <= h1 <= sum(g['population']) and target >= 0):
        raise ValueError('invalid integer balance box or target')
    proof = dict(kind='balance', status='proved', box=list(box), energy_bound=target,
                 clock_potential=list(g['service']))
    if q1 * h1 <= target or not g['vehicles']:
        return dict(proof, checked=0)
    model = model or Balance(g, max_axis=max_axis, max_work=max_work, deadline=deadline)
    tested = 0
    try:
        if model.limited:
            raise WorkLimit
        for q in range(q1, max(q0 - 1, target // max(1, h1)), -1):
            model.tick()
            for h in range(h1, max(h0-1, target // q), -1):
                if tested == max_cells:
                    raise WorkLimit
                tested += 1
                hits = model.partitions(q, h, q*h-target-1)
                if hits:
                    loss, quotas = hits[0]
                    return dict(kind='balance', status='open', box=list(box), open_cell=[q,h],
                                loss=loss, quotas=quotas, checked=tested, work=model.work)
    except WorkLimit:
        return dict(kind='balance', status='incomplete', box=list(box), checked=tested, work=model.work)
    if deadline is not None and monotonic() >= deadline:
        return dict(kind='balance', status='incomplete', box=list(box), checked=tested, work=model.work)
    return dict(proof, checked=tested, work=model.work)


class QuotaRoutes:
    """Goal-directed physical proposals for exhaustive or restricted integer quotas."""

    def __init__(self, g, library=None):
        from ctypes import CDLL, POINTER, c_int, c_uint
        from pathlib import Path

        self.g = g
        self.n = len(g['supply'])
        self.limit = g['limit']
        self.cap = g['capacity']
        values = (self.n, self.limit, self.cap, *g['supply'], *g['population'], *g['service'])
        if max(values) >= 2**24 or self.n > 512:
            raise ValueError('quota constructor exceeds its physical integer data range')
        native = CDLL(str(library or Path(__file__).with_name('pack_balance_native.so')))
        pointer = POINTER(c_int)
        self.construct = native.construct
        self.construct.argtypes = [c_int] * 4 + [pointer] * 6 + [c_uint, c_int, pointer, pointer]
        self.construct.restype = c_int
        self.reorder = native.reorder_quota
        self.reorder.argtypes = [c_int] * 4 + [pointer] * 4 + [c_int] * 3 + [pointer]
        self.reorder.restype = c_int
        self.make = lambda xs: (c_int * len(xs))(*xs)
        # Any arc longer than the time limit remains forbidden in the witness domain.
        self.travel = self.make([min(x, self.limit + 1) for row in g['travel'] for x in row])
        self.data = [self.make(g[key]) for key in ('service', 'supply', 'population')]

    def time(self, path):
        g = self.g
        return sum(g['travel'][a][b] + g['service'][b] for a, b in zip([0] + path, path + [0]))

    def try_paths(self, quotas, seed, *, recent=None, beam=256):
        k = len(quotas)
        order, lengths = self.make([0]*self.n), self.make([0]*k)
        mode = int(seed % 4 == 0)
        if recent and seed % 3 == 0:
            pooled = [i for cities in recent for i in cities]
            order[:len(pooled)] = pooled
            lengths[:] = list(map(len, recent))
            mode = 2
        q, h = map(self.make, zip(*quotas))
        worst = self.construct(self.n, k, self.cap, self.limit, self.travel, *self.data, q, h,
                               seed, mode, order, lengths)
        if worst < 0:
            return None, []
        routes = []
        offset = 0
        for count in lengths:
            routes.append(list(order[offset:offset+count]))
            offset += count
        times = [self.time(p) for p in routes]
        if max(times) > self.limit and max(times) <= self.limit + 22 and beam:
            for j, (p, t) in enumerate(zip(routes, times)):
                if t <= self.limit:
                    continue
                nodes = self.make(p)
                repaired = self.reorder(self.n, len(p), self.cap, self.limit, self.travel, *self.data,
                                        q[j], h[j], beam, nodes)
                if repaired >= 0:
                    routes[j], times[j] = list(nodes), repaired
        return max(times), routes


def find_witness(g, deadline, *, seed=7, max_loss=96, beam=256, progress=None):
    """Propose a physical fleet by quota ownership. Failed attempts provide no upper bound."""
    from random import Random
    from model import witness

    result = dict(energy=0, routes=[], paths=[], attempts=0)
    model = Balance(g, max_work=1_500_000, deadline=deadline)
    S, H, K = model.stock, model.people, g['vehicles']
    if model.limited or not S or not H or not K or not g['capacity']:
        return result
    front = set()
    try:
        for budget in sorted({b for b in (0, 16, 32, 48, 64, max_loss) if b <= max_loss}):
            for k in range(K, 0, -1):
                front.update(model.partitions(S, H, budget, counts=[k], limit=36))
            if monotonic() >= deadline or len(front) >= 36:
                break
    except WorkLimit:
        pass
    if not front:
        return result
    proposals = sorted(front, key=lambda item: (item[0], -len(item[1]), max(q for q, _ in item[1]), item[1]))
    active = proposals[:32]
    quota_routes = QuotaRoutes(g)
    rng = Random(seed)
    near = {}
    while monotonic() < deadline and active:
        i = result['attempts']
        # Spend most attempts on the best dispersion, with regular quota diversification.
        loss, raw = active[(i // 3) % len(active) if i % 3 == 2 else i % min(len(active), 4)]
        quotas = tuple(sorted(raw))
        saved = near.get(quotas)
        clock, paths = quota_routes.try_paths(quotas, rng.getrandbits(32), recent=saved[1] if saved else None,
                                             beam=beam if i % 3 != 1 else 0)
        result['attempts'] += 1
        if clock is None:
            continue
        if clock > g['limit']:
            if saved is None or clock <= saved[0]:
                near[quotas] = clock, paths
            continue
        energy, routes = witness(g, paths)
        if energy > result['energy']:
            result.update(energy=energy, paths=paths, routes=routes, quotas=quotas, loss=S*H-energy)
            if progress:
                progress(result.copy())
            if energy == S*H - proposals[0][0]:
                break
            active = [item for item in active if S*H - item[0] > energy]
    return result
