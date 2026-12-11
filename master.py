"""Shared physical columns, persistent pricing masters and a restricted integer master."""

from collections import defaultdict
from dataclasses import dataclass
from time import monotonic

import highspy
import numpy as np

from pricing import edges


from graph_model import STATION
INF = highspy.kHighsInf


def stations(event):
    return {v for v in event if v > 0}


def solver():
    lp = highspy.Highs()
    lp.setOptionValue('output_flag', False)
    lp.setOptionValue('threads', 1)
    lp.setOptionValue('parallel', 'off')
    lp.setOptionValue('presolve', 'off')
    lp.setOptionValue('solver', 'simplex')
    return lp


def allowance(lp, seconds):
    # HiGHS counts time cumulatively on a persistent object.
    lp.setOptionValue('time_limit', lp.getRunTime()+max(.015,seconds))


class Pool:
    def __init__(self, domain):
        self.domain = domain
        self.paths = []
        self.ids = {}
        self.masks = []
        self.by_event = defaultdict(set)
        self.total = []
        self.values = {}
        self.cuts = defaultdict(list)

    def add(self, paths):
        g = self.domain.graph
        added = 0
        for route in paths:
            p = tuple(route)
            if p in self.ids or not self.domain.feasible(p):
                continue
            i = len(self.paths)
            self.ids[p] = i
            self.paths.append(p)
            self.masks.append(sum(1 << v for v in p))
            self.total.append((sum(g['supply'][v] for v in p), sum(g['population'][v] for v in p)))
            for event in (*edges(p), *((STATION, v) for v in p)):
                self.by_event[event].add(i)
            added += 1
        return added

    def wage(self, w):
        cache = self.values.setdefault(w, [])
        if w.c:
            clips = self.cuts[w.numerator, w.denominator]
            clips.extend(w.order(self.domain.graph, p) for p in self.paths[len(clips):])
        for i in range(len(cache), len(self.paths)):
            s, h = self.total[i]
            cache.append(w.denominator*(w.a*s+w.b*h) + (w.c*clips[i] if w.c else 0))
        return cache

    def blocked(self, no, yes, candidates=None):
        blocked = set()
        for e in no:
            routes = self.by_event[e]
            blocked.update(routes if candidates is None else candidates & routes)
        for e in yes:
            if e[0] != STATION:
                for v in stations(e):
                    routes = self.by_event[STATION, v]
                    if candidates is not None:
                        routes = candidates & routes
                    blocked.update(routes - self.by_event[e])
        return blocked

    def triplet_routes(self, triple, candidates=None):
        a,b,c = (self.by_event[STATION,v] for v in triple)
        if candidates is not None:
            a,b,c = a & candidates, b & candidates, c & candidates
        return (a&b)|(a&c)|(b&c)


def add_columns(lp, paths, costs, masks, cut_masks, offset):
    if not paths:
        return
    indices, starts = [], [0]
    for path,mask in zip(paths,masks,strict=True):
        indices.extend((0,*path))
        indices.extend(offset+j for j,cut in enumerate(cut_masks) if (mask & cut).bit_count() >= 2)
        starts.append(len(indices))
    n = len(paths)
    lp.addCols(n, costs, np.zeros(n), np.full(n, INF), len(indices), starts, indices, np.ones(len(indices)))


def add_packing_rows(lp, n, k):
    lp.addRows(n, np.zeros(n), [k, *([1.]*(n-1))], 0, np.zeros(n+1, dtype=np.int32), [], [])


@dataclass
class Fit:
    rents: list
    charges: list
    vehicle_dual: float
    station_duals: tuple
    cut_duals: tuple
    support: list
    basis: object
    seconds: float
    iterations: int
    artificial: float
    value: float


class RestrictedMaster:
    """Working-set route matrix and objective per pricing direction with column aging."""

    MAX_COLS = 6000
    KEEP_COLS = 3600

    def __init__(self, graph, wage, pool):
        self.g, self.wage, self.pool = graph, wage, pool
        self.n = len(graph['supply'])
        self.unit = max(1, sum(map(abs,wage.vertex(graph)))+wage.c*wage.denominator*sum(graph['supply']))
        self.offset = self.n-1
        self.cut_ids = {}
        self.cut_masks = []
        self.cut_triples = []
        self.active_cuts = set()
        self.lp_to_pool = []
        self.pool_to_lp = {}
        self.recent_active = set()
        self.pinned = set()
        self.seen_pool = 0
        self.generation = 0
        self.working_version = 0
        self.branch = (), ()
        self.disabled = set()
        self.required = set()
        self.status = ''
        self._init_lp()

    def _init_lp(self):
        self.lp = solver()
        add_packing_rows(self.lp, self.n, self.g['vehicles'])
        # Phase I keeps the RMP meaningful even before any column can satisfy
        # a newly required event. These columns have no role in a proof or fleet.
        self.lp.addCols(self.offset, np.full(self.offset, 2.), np.zeros(self.offset), np.zeros(self.offset),
                        self.offset, np.arange(self.n, dtype=np.int32), np.arange(1, self.n, dtype=np.int32),
                        np.ones(self.offset))
        self.cut_ids = {}
        self.cut_masks = []
        self.active_cuts = set()
        self.disabled = set()
        self.required = set()

    def _append_pool_ids(self, ids, values):
        if not ids:
            return
        paths = [self.pool.paths[i] for i in ids]
        masks = [self.pool.masks[i] for i in ids]
        costs = [-values[i]/self.unit for i in ids]
        base = len(self.lp_to_pool)
        for k, pid in enumerate(ids):
            self.pool_to_lp[pid] = base+k
        self.lp_to_pool.extend(ids)
        add_columns(self.lp, paths, costs, masks, self.cut_masks, self.n)

    def include(self, pool_ids, branch=None):
        """Add omitted routes up to the space left by the pinned working set."""
        room = self.MAX_COLS - len(self.pinned)
        if room < 0:
            raise ValueError('pinned routes exceed the working set limit')
        if branch is not None and branch != self.branch:
            self._set_branch(*branch)
        ids = sorted(set(pool_ids) - self.pool_to_lp.keys())[:room]
        self.pinned.update(ids)
        if not ids:
            return 0
        values = self.pool.wage(self.wage)
        if len(self.lp_to_pool) + len(ids) > self.MAX_COLS:
            self._compact(values)
        else:
            self._append_pool_ids(ids, values)
            self.working_version += 1
            disabled = sorted(self.pool_to_lp[i] for i in self.pool.blocked(*self.branch, set(ids)))
            if disabled:
                self.lp.changeColsBounds(len(disabled), [j+self.offset for j in disabled],
                                         np.zeros(len(disabled)), np.zeros(len(disabled)))
                self.disabled.update(disabled)
        return len(ids)

    def _compact(self, values):
        total = len(values)
        keep = set(self.pinned)
        if len(keep) > self.MAX_COLS:
            raise ValueError('pinned routes exceed the working set limit')
        target = min(self.KEEP_COLS,self.MAX_COLS)
        active = self.recent_active - keep
        active_limit = min(1600,max(0,target-len(keep)))
        if len(active) > active_limit:
            active = sorted(active, key=values.__getitem__, reverse=True)[:active_limit]
        keep.update(active)
        recent_limit = min(1000,max(0,target-len(keep)))
        keep.update(range(max(0,total-recent_limit),total))
        rem = max(0, target-len(keep))
        if rem and total:
            arr = np.asarray(values, dtype=np.float64)
            k = min(total, rem+len(keep))
            top = np.argpartition(-arr, k-1)[:k].tolist()
            for pid in top:
                if len(keep) >= target:
                    break
                keep.add(pid)
        selected = sorted(keep)
        old_triples = [t for t in self.cut_triples if self.cut_ids[t] in self.active_cuts]
        self.cut_triples = []
        self.lp_to_pool = []
        self.pool_to_lp = {}
        self.generation += 1
        self.working_version += 1
        self._init_lp()
        self._append_pool_ids(selected, values)
        self.activate(old_triples)
        self._set_branch(*self.branch)
        self.seen_pool = total
        self.recent_active.intersection_update(keep)

    def activate(self, triples):
        lp = self.lp
        for triple in triples:
            if triple in self.cut_ids:
                continue
            columns = sorted(self.pool_to_lp[j]+self.offset for j in self.pool.triplet_routes(triple)
                             if j in self.pool_to_lp)
            self.cut_ids[triple] = self.n+len(self.cut_masks)
            self.cut_masks.append(sum(1<<v for v in triple))
            self.cut_triples.append(triple)
            lp.addRow(0.,INF,len(columns),columns,np.ones(len(columns)))
        active = {self.cut_ids[t] for t in triples}
        changed = sorted(active ^ self.active_cuts)
        if changed:
            lp.changeRowsBounds(len(changed),changed,np.zeros(len(changed)),
                                [1. if j in active else INF for j in changed])
        self.active_cuts = active

    def _set_branch(self, no, yes):
        lp = self.lp
        mandatory = set().union(*(stations(e) for e in yes))
        blocked = self.pool.blocked(no, yes, set(self.pool_to_lp))
        disabled = {self.pool_to_lp[j] for j in blocked}
        diff = sorted(disabled ^ self.disabled)
        if diff:
            lp.changeColsBounds(len(diff), [v+self.offset for v in diff], np.zeros(len(diff)),
                                [0. if v in disabled else INF for v in diff])
        self.disabled = disabled
        changed = sorted(mandatory ^ self.required)
        if changed:
            amounts = [float(v in mandatory) for v in changed]
            lp.changeRowsBounds(len(changed), changed, amounts, np.ones(len(changed)))
            lp.changeColsBounds(len(changed), [v-1 for v in changed], np.zeros(len(changed)), amounts)
        self.required = mandatory
        self.branch = no, yes

    def fit(self, node, triples, seconds):
        values = self.pool.wage(self.wage)
        total = len(values)
        if self.seen_pool < total:
            new = [i for i in range(self.seen_pool, total) if i not in self.pool_to_lp]
            if len(self.lp_to_pool)+len(new) > self.MAX_COLS:
                self._compact(values)
            else:
                self._append_pool_ids(new, values)
                self.working_version += int(bool(new))
                self.seen_pool = total
        lp = self.lp
        self.activate(triples)
        self._set_branch(node.no, node.yes)
        old = node.bases.get(self.wage)
        if old is not None and len(old) == 3 and old[0] == self.generation:
            _, columns, rows = old
            basis = highspy.HighsBasis()
            basis.col_status = [*columns, *([highspy.HighsBasisStatus.kLower]*(len(self.lp_to_pool)+self.offset-len(columns)))]
            basis.row_status = [*rows,*([highspy.HighsBasisStatus.kBasic]*(lp.getNumRow()-len(rows)))]
            lp.setBasis(basis)
        allowance(lp,seconds)
        start = monotonic()
        lp.run()
        elapsed = monotonic()-start
        status = lp.getModelStatus()
        self.status = lp.modelStatusToString(status)
        if status != highspy.HighsModelStatus.kOptimal:
            return None
        x = lp.getSolution()
        duals = tuple(-p*self.unit for p in x.row_dual)
        rents = [0, *[max(0, round(p)) for p in duals[1:self.n]]]
        rents = [p if s or h else 0 for p, s, h in zip(rents, self.g['supply'], self.g['population'], strict=True)]
        basis = lp.getBasis()
        support = [(self.lp_to_pool[j], v) for j, v in enumerate(x.col_value[self.offset:]) if v > 1e-8 and j not in self.disabled]
        self.recent_active.update(pid for pid, _ in support)
        cut_duals = tuple(duals[self.cut_ids[t]] for t in triples)
        charges = [max(0,round(p)) for p in cut_duals]
        return Fit(rents, charges, duals[0], (0., *duals[1:self.n]), cut_duals,
                   support, (self.generation, basis.col_status, basis.row_status), elapsed,
                   lp.getInfo().simplex_iteration_count, sum(x.col_value[:self.offset]), -lp.getObjectiveValue()*self.unit)


