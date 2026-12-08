"""Root column generation and certified linear / ordered-flow supports."""
from time import monotonic

from graph_model import NativeRangeError

from .contact_src import Contact
from .dual import Rents, compact
from .pricing import price
from .resource_grid import ResourceMaster


class Root:
    def __init__(self, search):
        self.search = search
        self.g = search.g
        self.linear = Rents(self.g)
        self.field = ResourceMaster(self.g, search.best)
        self.contact = Contact(self.g)
        self.best_linear = None
        self.center = None
        self.cursor = self.contact_cursor = 0
        self.round = 0
        self.linear_seconds = 0.
        self.flow_seconds = 0.

    def support(self, seconds):
        start = monotonic()
        self.round += 1
        i = self.round
        g, pool = self.g, self.search.pool
        for path in pool.paths[self.cursor:]:
            if len(self.linear.rows) < 1800 or pool.ids[path] % 41 == 0:
                self.linear.add(path)
        self.cursor = len(pool.paths)
        prev = self.center
        center = [p/2**25 for p in prev] if prev is not None else None
        a, b, pi = self.linear.suggest(center=center, trust=.042 if i % 5 in (1, 2) else 1.)
        if prev is not None and i % 5 == 1:
            pi = [(2*x+y)//3 for x,y in zip(pi,prev,strict=True)]
        try:
            result = price(g, a, b, pi, seconds=seconds, neighborhoods=self.linear.width,
                           node_limit=3000+35*i, max_routes=28)
        except NativeRangeError as error:
            self.search.pricing_unavailable('root linear', error)
            self.linear_seconds += monotonic()-start
            return False
        pool.add(r['walk'][1:-1] for r in result['routes'])
        walks = [p for r in result['cert']['rounds'] for p in r['relaxed_walks']]
        for p in walks:
            self.linear.add(p, relaxed=True)
        if i % 4 == 0 and not result['complete']:
            self.linear.enrich(walks)
        total = sum(pi)+g['vehicles']*result['bound']
        score = total*total//(4*a*b)
        q,h = self.field.last
        if self.best_linear is None or score < self.best_linear or (a*q+b*h > total and i%5 == 0):
            proof = compact(dict(kind='price',a=a,b=b,rent=pi,B=result['bound'],metric='linear',oracle=result['cert']))
            try:
                self.field.add_linear(a,b,total,proof)
            except NativeRangeError as error:
                self.search.pricing_unavailable('root linear row', error)
        if self.best_linear is None or score < self.best_linear:
            self.best_linear, self.center = score, pi
        elif i % 15 == 0:
            self.center = pi
        self.linear_seconds += monotonic()-start
        return True

    def step(self, epoch, deadline):
        for _ in range(8 if epoch <= 8 else 3 if epoch%3 else 5):
            if (left := deadline-monotonic()) < .12:
                return
            if not self.support(min(.2+.002*self.round, left-.04)):
                break
        self.field.grid.floor(self.search.best)
        _,q,h,alive = self.field.grid.peak()
        self.field.last = q,h
        if not alive or (left := deadline-monotonic()) < .10:
            return
        start = monotonic()
        pool = self.search.pool.paths
        paths = pool[max(self.contact_cursor,len(pool)-250):]
        self.contact_cursor = len(pool)
        row, physical = self.contact.quote(q,h,paths=paths,seconds=min(.95+.065*epoch, left-.04))
        if row:
            if row['oracle']['bound_kind'] == 'station-sum':
                self.search.pricing_unavailable('root ordered flow', 'native clock, work, or score limit; using station sum')
            try:
                self.field.add(row)
            except NativeRangeError as error:
                self.search.pricing_unavailable('root ordered flow row', error)
        self.search.pool.add(physical)
        self.flow_seconds += monotonic()-start
