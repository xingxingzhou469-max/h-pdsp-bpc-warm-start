"""Budgeted adapter from the shared BPC pool to the route and fleet search."""

from collections import deque
from fractions import Fraction
from operator import index
from time import monotonic

from graph_model import witness
from primal_native import Primal as NativePrimal
from strongroot.integer_master import IntegerColumns


def diverse_seeds(g, primal, limit=320):
    """Keep the incumbent's best columns and diversify the rest by first supplier."""
    limit = index(limit)
    if limit <= 0:
        return []
    candidates = primal.seeds(4200 + g["vehicles"])
    head = g["supply"]
    elite = min(limit, max(g["vehicles"], min(24, limit // 4)))
    chosen = [list(path) for path in candidates[:elite]]
    seen = {frozenset(path) for path in chosen}
    by_supplier = {}
    for path in candidates[elite:]:
        occupied = frozenset(path)
        if occupied in seen:
            continue
        seen.add(occupied)
        first = next((node for node in path if head[node]), 0)
        by_supplier.setdefault(first, []).append(path)
    groups = deque(iter(paths) for paths in by_supplier.values())
    while groups and len(chosen) < limit:
        group = groups.popleft()
        path = next(group, None)
        if path is not None:
            chosen.append(list(path))
            groups.append(group)
    return chosen


class Primal:
    SHARE = .28

    def __init__(self, graph, pool, end, observe=None):
        self.g, self.pool, self.end = graph, pool, end
        self.observe = observe
        self.start = monotonic()
        self.seconds = 0.
        self.repairs = self.mip_calls = 0
        self.improvements = []
        self.routes = ()
        self.value = 0
        self.native = None
        self.sent = 0
        self.integer = IntegerColumns(pool,observe)
        self.mip_cursor = 0
        s,h = sum(graph['supply']),sum(graph['population'])
        self.a = max(1,round(Fraction(2**24,max(1,s))))
        self.b = max(1,round(Fraction(2**24,max(1,h))))

    def offer_paths(self, paths, source="catalogue"):
        paths = [tuple(p) for p in paths if p]
        value,_ = witness(self.g,paths)
        if self.observe is not None:
            self.observe(paths)
        self.pool.add(paths)
        if value>self.value:
            self.routes = tuple(self.pool.ids[p] for p in paths)
            self.value = value
            self.improvements.append(dict(source=source,value=value,elapsed=monotonic()-self.start))
            if self.native is not None:
                self.native.offer_fleet(paths)
        return value

    def improve(self, max_end, bootstrap=False, point=(0,0), root_round=False):
        now = monotonic()
        total = self.SHARE*(self.end-self.start)-self.seconds
        accrued = self.SHARE*(now-self.start)+.86-self.seconds
        span = min(total,max_end-now,self.end-now)
        if not root_round:
            span = min(span,accrued,1.8)
        run_mip = not bootstrap and (self.repairs % 2 == 1)
        if span < (.76 if run_mip else .38):
            return False
        deadline = now+span
        if self.native is None:
            self.native = NativePrimal(self.g,self.observe)
            if self.routes:
                self.native.offer_fleet(self.pool.paths[i] for i in self.routes)
        count = len(self.pool.paths)
        stop = min(count,self.sent+300)
        pending = self.pool.paths[self.sent:stop]
        self.sent = stop
        previous = self.value
        self.repairs += 1
        ils_time = span-.055 if (bootstrap or not run_mip) else .45*span
        self.offer_paths(self.native.advance(max(.02,ils_time),pending),'ILS')
        self.pool.add(diverse_seeds(self.g,self.native,320 if bootstrap else 180))
        if run_mip:
            pool_end = len(self.pool.paths)
            for route_id in range(self.mip_cursor,pool_end):
                self.integer.add(route_id)
            self.mip_cursor = pool_end
            if (remaining := deadline-monotonic()) > .12:
                self.mip_calls += 1
                incumbent = [self.pool.paths[i] for i in self.routes]
                self.offer_paths(self.integer.search(incumbent,point,remaining-.02),'set packing')
        self.seconds += monotonic()-now
        return self.value>previous
