"""Station rents suggested by a restricted packing dual. Only original-arc pricing certifies them."""
from collections import Counter
from functools import lru_cache
from math import isqrt, sqrt

from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix
from warnings import filterwarnings

filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")


@lru_cache(maxsize=32768)
def _entries(path):
    return tuple(Counter(path).items())


def unlimited_energy(g, path):
    blocks = []
    pending = 0
    for i in path:
        pending += g["supply"][i]
        h = g["population"][i]
        if not h:
            continue
        q = pending
        pending = 0
        while blocks and blocks[-1][0] * h >= q * blocks[-1][1]:
            old_q, old_h = blocks.pop()
            q += old_q
            h += old_h
        blocks.append((q, h))
    above = total = 0
    for q, h in reversed(blocks):
        total += q * (2 * above + h)
        above += h
    return total


class Rents:
    """Optimize one route packing price with an elementary domain and its active relaxation."""
    def __init__(self, graph):
        self.g = graph
        self.k = graph["vehicles"]
        self.n = len(graph["supply"])
        self.s = max(1, sum(graph["supply"]))
        self.h = max(1, sum(graph["population"]))
        self.rows = {}
        self.relaxed = {}
        self.width = [[] for _ in range(self.n)]
        self.ratio = self.s / self.h

    def add(self, path, relaxed=False):
        path = tuple(path)
        dest = self.relaxed if relaxed else self.rows
        if not path or path in dest:
            return
        items = _entries(path)
        s = sum(self.g["supply"][i] * v for i, v in items)
        h = sum(self.g["population"][i] * v for i, v in items)
        if s and h:
            dest[path] = (items, s, h, 0 if relaxed else unlimited_energy(self.g, path))

    def enrich(self, walks):
        """Forbid a witnessed repeated station until the relaxation forgets it on that subwalk."""
        changed = False
        for walk in walks:
            seen = {}
            for j, i in enumerate(walk):
                if i in seen:
                    between = set(walk[seen[i]+1:j])
                    if between and all(len(self.width[v]) < 5 or i in self.width[v] for v in between):
                        for v in between:
                            if i not in self.width[v]:
                                self.width[v].append(i)
                                self.width[v].sort()
                                changed = True
                seen[i] = j
            if changed:
                break
        if changed:
            self.relaxed = {p: row for p, row in self.relaxed.items() if self.allowed(p)}
        return changed

    def allowed(self, walk):
        memory = set()
        for u, v in zip(walk, walk[1:]):
            if v in memory:
                return False
            memory = (memory | {u}).intersection(self.width[v])
        return True

    def suggest(self, metric="linear", center=None, trust=1.0):
        # The tangent inequalities outer-approximate A*B>=1. Returned prices are
        # converted to integers, then evaluated with their actual 4*a*b.
        vals = [(row, False) for row in self.rows.values()]
        vals += [(row, True) for row in self.relaxed.values()]
        n = self.n
        xs, ys, vs, rhs = [], [], [], []
        normalized_square = self.s * self.h
        for r, ((entries, s, h, e), relaxed) in enumerate(vals):
            for i, count in entries:
                xs.append(r); ys.append(i); vs.append(-count)
            xs.append(r); ys.append(0); vs.append(-1.0)
            if metric == "norm" and not relaxed:
                rhs.append(-2 * sqrt(e / normalized_square))
            else:
                xs.extend([r, r]); ys.extend([n, n+1])
                vs.extend([s/self.s, h/self.h]); rhs.append(0.0)
        for j in range(-35, 36):
            x = 1.10**j
            r = len(rhs)
            xs.extend([r, r]); ys.extend([n, n+1])
            vs.extend([-x,-1/x]); rhs.append(-2.0)
        bounds = [(0,None)]*n + [(0.025,40.0)]*2
        if center is not None:
            for i in range(1,n):
                bounds[i]=(max(0, center[i]-trust), center[i]+trust)
        matrix = coo_matrix((vs,(xs,ys)),shape=(len(rhs),n+2)).tocsr()
        obj=[self.k]+[1]*(n-1)+[1e-5,1e-5]
        res=linprog(obj,A_ub=matrix,b_ub=rhs,bounds=bounds,method="highs-ds",
                    options={"threads":1,"parallel":False})
        if not res.success:
            raise RuntimeError(f"restricted station price program failed: {res.message}")
        # Integer scaling chosen once for numerical accuracy. This influences candidates only.
        unit=2**25
        av,bv=res.x[n:]
        a=max(1,round(unit*av/self.s))
        b=max(1,round(unit*bv/self.h))
        pi=[0]+[max(0,round(v*unit)) for v in res.x[1:n]]
        return a,b,pi


def compact(proof):
    """Keep one original-graph certificate sufficient to replay the advertised route cap."""
    data=dict(proof)
    cert=dict(data["oracle"])
    idx=cert["active_round"]
    rows=[]
    if idx is not None:
        row=dict(cert["rounds"][idx])
        row.pop("relaxed_walks",None)
        rows=[row]
    cert.update(rounds=rows,active_round=0 if rows else None)
    data["oracle"]=cert
    return data


def cap_value(a,b,pi,B,k):
    return (sum(pi)+k*max(0,B))**2 // (4*a*b)
