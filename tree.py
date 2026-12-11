"""One finite original-arc branch tree with integer price inequalities."""

import argparse
from dataclasses import dataclass, field
from fractions import Fraction as F
from functools import lru_cache
from heapq import heappush, heapreplace
import json
from pathlib import Path
from statistics import median
import os
from time import monotonic
from collections import defaultdict

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','HIGHS_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

from branching import Reliability
from certificate_json import dumps as dump_certificate
from graph_model import NativeRangeError, STATION, check_grid, energy, route_profile, upper_view, witness
from master import Pool, RestrictedMaster
from primal import Primal
from pricing import NO_ROUTE, PRICE_TABLE_LIMIT, OriginalArcs, PriceWorker, TableWork, Wage, edges, quote
from projection import Projection, cut_charge, site_domain
from strongroot import Root


def endpoints(event):
    return set(event) - {0, STATION}


class FleetDomain(OriginalArcs):
    def __init__(self, graph, denied, committed, owner=None, station_only=False):
        self.avoid = {v for u, v in denied if u == STATION}
        self.forbid = set(denied)
        self.successor, self.predecessor = defaultdict(set), defaultdict(set)
        for u,v in committed:
            if u > 0:
                self.successor[u].add(v)
            if u != STATION and v > 0:
                self.predecessor[v].add(u)
        if station_only and owner is not None:
            self.avoid.update(endpoints(owner))
        super().__init__(graph)
        self.required = None if station_only else owner

    def allows(self, i, j):
        return (i != j and i not in self.avoid and j not in self.avoid and (i, j) not in self.forbid
                and self.successor.get(i, {j}) == {j} and self.predecessor.get(j, {i}) == {i})


def physical_paths(domain, effort):
    """Bounded traversal of the same original-arc domain used by pricing."""
    n = domain.n
    t = domain.limit
    cost = domain.cost
    # Shortest return times only prune; every retained route uses original arcs.
    back = domain.return_times
    stack = [(0, t, 0, ())]
    paths, visits = [], 0
    while stack and visits < effort:
        u, remaining, used, path = stack.pop()
        visits += 1
        if path and cost[u][0] <= remaining:
            paths.append(path)
        for v in range(1, n):
            if not used & (1 << v) and cost[u][v]+back[v] <= remaining:
                stack.append((v, remaining-cost[u][v], used | (1 << v), (*path, v)))
    return paths, not stack


def complete_fleets(paths, graph, committed, effort, original=None):
    """Catalogue leaves use the same branch constraints and exact water fill."""
    target = (1 << len(committed))-1
    records = []
    for path in paths:
        roads = set(edges(path))
        covered = sum(1 << i for i, e in enumerate(committed) if (e[1] in path if e[0] == STATION else e in roads))
        records.append((sum(1 << v for v in path), route_profile(graph, path), covered, path))
    # Both views traverse the same feasible fleet combinations in the same order.
    original_atoms = {path: route_profile(original, path) for path in paths} if original else {}
    todo = [(0, 0, 0, [], ())]
    best, fleet, count = 0, (), 0
    exact, original_fleet = 0, ()
    while todo and count < effort:
        index, used, covered, atoms, selected = todo.pop()
        count += 1
        if covered == target:
            score = energy(atoms)
            if score > best:
                best, fleet = score, selected
            if original is not None:
                score = energy(atom for path in selected for atom in original_atoms[path])
                if score > exact:
                    exact, original_fleet = score, selected
        if len(selected) >= graph['vehicles']:
            continue
        for j in range(index, len(records)):
            m, profile, flags, path = records[j]
            if not used&m and (profile or flags & ~covered):
                todo.append((j+1, used|m, covered|flags, atoms+profile, (*selected, path)))
    return best, fleet, not todo, exact, original_fleet


@dataclass
class Node:
    no: tuple = ()
    yes: tuple = ()
    upper: int = 0
    inherited_from: int = 0
    point: tuple = (0, 0)
    rows: list = field(default_factory=list)
    split: tuple | None = None
    complete: str = ''
    original_upper: int | None = None
    bases: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)
    ancestors: tuple = ()
    projection_version: int = -1
    point_rows: int = 0

    def proof(self):
        proof = {}
        pending = [(self, proof)]
        while pending:
            node, out = pending.pop()
            out.update(upper=node.upper, rows=node.rows, enumeration=node.complete)
            if node.complete and node.original_upper is not None:
                out['original_upper'] = node.original_upper
            if node.split is not None:
                event, left, right = node.split
                left_proof, right_proof = {}, {}
                out['split'] = [event, left_proof, right_proof]
                pending.extend(((right, right_proof), (left, left_proof)))
        return proof


class Search:
    CG_BATCH = 32
    CG_REOPTS = 5

    def __init__(self, graph, unit, people_unit, digest, end, view=None):
        self.g,self.unit,self.people_unit,self.digest,self.end = graph,unit,people_unit,digest,end
        self.K = graph['vehicles']
        self.n = len(graph['supply'])
        self.stock,self.people = map(sum,(graph['supply'],graph['population']))
        if self.K:
            check_grid(self.stock,self.people)
        self.clock = monotonic()
        self.base = FleetDomain(graph,(),())
        self.root = Node(upper=self.stock*self.people if self.K else 0,point=(self.stock,self.people))
        self.pool = Pool(self.base)
        self.view = view
        self.original_best, self.original_witness = 0, []
        if view:
            self.original_profile = lru_cache(maxsize=8192)(lambda path: route_profile(view.original,path))
        self.ratio = int(unit / view.unit) if view else 1
        if view and (self.ratio < 1 or self.ratio * view.unit != unit):
            raise ArithmeticError('coarse inventory unit must be an integer multiple of the original')
        self.primal = Primal(graph,self.pool,end,self.observe if view else None)
        self.worker = PriceWorker()
        self.masters = {}
        self.global_proofs = {'linear_rows': [], 'rows': []}
        self.global_rows = []
        self.project = Projection(graph, ())
        self.root_hints = []
        self.root_time = 0.
        self.root_triples = set()
        self.branching = Reliability()
        self.profile = defaultdict(float)
        self.sr_quotes = []
        self.inherited_children = []
        self.retained_rows = 0
        self.steps = self.dead = self.partial = self.fractional = self.station_splits = self.probes = 0
        self.root_platform = None
        self.first_root_bound = None
        self.unavailable = defaultdict(int)
        self.child_rates = []
        self.lp_times = []
        self.lp_failures = {}
        self.root_prices = self.root_flow = 0
        self.root_work = None
        self.root_epoch = 0
        self.global_version = 0
        self.pool_skips = self.cutoff_hits = self.returned_columns = self.pricing_trials = 0
        self.reintroduced_columns = self.cg_rounds = self.cutoff_reopts = 0
        self.deferred_wages = set()
        self.table_rate = 250_000_000.

    @property
    def best(self):
        return self.original_best // self.ratio if self.view else self.primal.value

    def observe(self, paths):
        value = energy(atom for path in paths for atom in self.original_profile(tuple(path)))
        if value > self.original_best:
            verified, plans = witness(self.view.original, paths)
            if verified != value:
                raise ArithmeticError('original incumbent score differs from its witness')
            self.original_best, self.original_witness = value, plans
        return value

    def frontier(self, leaves):
        if not self.view:
            return self.best, max(self.best, *(n.upper for n in leaves))
        return self.original_best, max(
            self.original_best, *(n.original_upper if n.complete else n.upper*self.ratio for n in leaves))

    def emit(self,event,**values):
        print(json.dumps(dict(event=event,elapsed=monotonic()-self.clock,**values),separators=(',',':')),flush=True)

    def pricing_unavailable(self, oracle, reason):
        self.unavailable[oracle] += 1
        self.emit('pricing_unavailable',oracle=oracle,reason=str(reason))

    def catalogue(self,node,*, complete_first=False):
        start = monotonic()
        paths,closed = physical_paths(FleetDomain(self.g,node.no,node.yes),effort=512)
        if closed or not complete_first:
            self.pool.add(paths)
        if closed:
            original = self.view.original if self.view else None
            upper,solution,complete,exact,original_solution = complete_fleets(
                paths,self.g,node.yes,effort=80_000,original=original)
            if solution:
                self.primal.offer_paths(solution)
            if original_solution:
                self.observe(original_solution)
            if complete:
                node.upper,node.complete = upper,"catalogue"
                node.original_upper = exact if self.view else None
                self.emit('leaf_closed',method=node.complete,depth=len(node.no)+len(node.yes),upper=upper)
        self.profile["catalogue"] += monotonic()-start

    def relevant(self,node):
        return (*node.ancestors,*node.rows)

    def above(self,node,row=None):
        started = monotonic()
        no, yes = node.no, node.yes
        rows = self.relevant(node)
        if row is not None:
            rows = (*rows,row)
        ceiling,cell = self.project(rows,no,yes,node.upper,self.best)
        if row is not None:
            moves_peak = False
            if ceiling == node.upper and cell not in ((0,0),node.point) and node.point_rows < 2:
                limit = self.project.cutoff(node,Wage(**row['wage']),row['rent'],row['triples'])
                moves_peak = limit is not None and row['residual'] < limit
            if ceiling < node.upper or moves_peak:
                node.rows.append(row)
                node.point_rows += int(moves_peak)
                self.retained_rows += 1
            else:
                self.profile['project'] += monotonic()-started
                return
        node.upper = min(node.upper,ceiling)
        if cell != (0,0):
            node.point = cell
        node.projection_version = self.global_version
        self.profile['project'] += monotonic()-started

    def snapshot(self, leaves):
        lo,plans = witness(self.g,[self.pool.paths[p] for p in self.primal.routes])
        upper = max(lo, *(node.upper for node in leaves))
        if lo != self.primal.value:
            raise ArithmeticError('invalid incumbent')
        norm,raw = self.unit/max(1,self.people),self.unit*self.people_unit
        first_root = self.first_root_bound
        root = self.root.upper if self.root_platform is None else self.root_platform
        packet = dict(schema='strong-root-fleet-tree/v1',graph_sha256=self.digest,vehicles=self.raw_k,
                      root_upper=root,first_root_upper=first_root,root_ready=first_root is not None,
                      root_rows=self.global_proofs,L=str(lo*norm),U=str(upper*norm),
                      L_E=str(lo*raw),U_E=str(upper*raw),optimal=lo==upper,witness=plans,tree=self.root.proof(),
                      catalogue_leaves=sum(n.complete=='catalogue' for n in leaves),
                      terminal_leaves=sum(n.complete=='terminal' for n in leaves))
        if not self.view:
            return packet
        lo, hi = self.frontier(leaves)
        unit = self.view.unit
        norm, raw = unit/max(1,self.people),unit*self.people_unit
        return dict(schema='hpdp-inventory-tree/v1',graph_sha256=self.view.digest,vehicles=self.raw_k,
                    root_ready=packet['root_ready'],L=str(lo*norm),U=str(hi*norm),
                    L_E=str(lo*raw),U_E=str(hi*raw),optimal=lo==hi,witness=self.original_witness,
                    step=self.view.step,original_unit=str(unit),coarse_unit=str(self.unit),
                    coarse_graph=self.view.upper_bytes.decode('utf-8'),coarse=packet)

    def lp(self,node,wage,cuts,period=.40,deadline=None):
        remaining = (self.end if deadline is None else deadline)-monotonic()
        if remaining<.027:
            return None
        key = wage,cuts
        if wage not in self.masters:
            self.masters[wage] = RestrictedMaster(self.g,wage,self.pool)
        master = self.masters[wage]
        saved = node.fits.get(key)
        if saved is not None and saved[:2] == (len(self.pool.paths),master.working_version):
            return saved[2]
        started = monotonic()
        fit = master.fit(node,cuts,min(period,remaining-.01))
        self.profile['lp'] += monotonic()-started
        if fit is not None:
            node.fits[key] = len(self.pool.paths),master.working_version,fit
            node.bases[wage] = fit.basis
            self.lp_times.append((node is self.root,fit.seconds,fit.iterations,fit.artificial))
        else:
            status = self.masters[wage].status
            self.lp_failures[status] = self.lp_failures.get(status,0)+1
        return fit

    def pool_prices(self,node,master,fit,cuts,owner,slots,limit,*,start=0):
        """Screen pool routes and collect omitted columns for the current LP."""
        values = self.pool.wage(master.wage)
        candidates = range(start,len(values))
        selected = set(candidates) if start else None
        blocked = self.pool.blocked(node.no,node.yes,selected)
        owner_routes = self.pool.by_event[owner] if owner is not None else ()
        forbidden = sum(1<<v for v in endpoints(owner)) if owner is not None else 0
        taxes = [0]*len(candidates)
        dual_taxes = [0.]*len(candidates)
        for sites,fee,raw_fee in zip(cuts,fit.charges,fit.cut_duals,strict=True):
            if fee or raw_fee:
                for i in self.pool.triplet_routes(sites,selected):
                    taxes[i-start] += fee
                    dual_taxes[i-start] += raw_fee
        rent,dual = fit.rents.__getitem__,fit.station_duals.__getitem__
        tolerance = master.unit*1e-7
        present = master.pool_to_lp
        best,required = NO_ROUTE,None
        first = [0]*self.n
        departures = [None]*self.n
        tolls = {}
        missing = []
        for i in candidates:
            if i in blocked:
                continue
            path,mask,value = self.pool.paths[i],self.pool.masks[i],values[i]
            toll = tolls.get(mask)
            if toll is None:
                toll = sum(map(rent,path)),fit.vehicle_dual+sum(map(dual,path))
                tolls[mask] = toll
            in_master = i in present
            if not in_master:
                gain = value-toll[1]-dual_taxes[i-start]
                if gain > tolerance:
                    entry = gain,i
                    if len(missing) < self.CG_BATCH:
                        heappush(missing,entry)
                    elif entry > missing[0]:
                        heapreplace(missing,entry)
            is_owner = i in owner_routes
            if not is_owner and (not slots or mask & forbidden):
                continue
            net = value-toll[0]-taxes[i-start]
            if is_owner:
                if net>best or (net==best and in_master and required not in present):
                    best,required = net,i
            else:
                departure = path[0]
                if net>first[departure] or (net==first[departure]>0 and in_master and departures[departure] not in present):
                    first[departure],departures[departure] = net,i
        ordered = sorted(range(self.n),key=lambda v:(first[v],departures[v] in present),reverse=True)
        starts = [first[v] for v in ordered]
        known = sum(starts[:slots])
        skip = limit is not None and (owner is None or required is not None) and known+(best if owner else 0)>=limit
        ids = {i for _,i in missing}
        if skip:
            ids.update(i for i in (required,*(departures[v] for v in ordered[:slots]))
                       if i is not None and i not in present)
        optional = departures[ordered[0]] if ordered else None
        return best,required,first,optional,starts,known,skip,ids

    def call(self,domain,wage,rent,triples,seed,cutoff,deadline):
        prep_limit = deadline-.045
        if monotonic() >= prep_limit:
            return None,None,None
        effort = TableWork(domain,deadline=prep_limit)
        if effort.arcs is None:
            return None,None,None
        max_width = 5
        for _ in range(2):
            budget = min(1.3,deadline-monotonic()-.02)
            if budget<.035:
                break
            layout = None
            for width in range(max_width,-1,-1):
                layout = effort.layout(width,deadline=deadline-.04)
                if layout is None:
                    return None,None,None
                if width == 0 or (layout[0] <= PRICE_TABLE_LIMIT and effort.work(layout) <= .55*budget*self.table_rate):
                    break
            budget = min(1.3,deadline-monotonic()-.02)
            if budget < .035:
                break
            try:
                result = quote(domain,wage,rent,triples=triples,seconds=budget,width=width,seed=seed,
                               catalog=42,worker=self.worker,cutoff=cutoff)
            except NativeRangeError as error:
                self.pricing_unavailable('child', error)
                break
            duration = result['elapsed_seconds']
            build = result['build_seconds']
            rate = effort.work(layout,result.get('built_layers'))/max(build,1e-6)
            self.profile['price'] += duration
            if result.get('cutoff_hit'):
                path = tuple(result['path'])
                added = self.pool.add([path])
                self.cutoff_hits += 1
                self.returned_columns += added
                self.child_rates.append((duration,False))
                self.table_rate = .75*self.table_rate+.25*rate
                self.emit('child_price',cutoff=True,sr=len(triples),time=duration,added=added,
                          width=width,build=build,table=True)
                return None,None,self.pool.ids[path]
            self.child_rates.append((duration,result['exhausted']))
            if triples:
                self.sr_quotes.append((duration,result['exhausted'],len(triples)))
            complete = result['table_complete']
            self.emit('child_price',cutoff=False,sr=len(triples),time=duration,width=width,
                      exhausted=result['exhausted'],table=complete,build=build,search=result.get('search_seconds'))
            if complete:
                self.table_rate = .75*self.table_rate+.25*rate
                self.pool.add((result['path'],*result['columns']))
                cap = result['bound']
                proof = dict(B=cap,first=[min(v,max(0,cap)) for v in result['first_caps']],
                             width=width,exact=result['exhausted'])
                return proof,result['best'],None
            self.partial += 1
            if build:
                self.table_rate = min(self.table_rate,rate)
            if width == 0:
                if build:
                    self.pricing_unavailable('child', 'width 0 pricing table exceeded the allotted time')
                break
            max_width = width-1
        return None,None,None

    def row(self,node,wage,cuts,fit,deadline,can_reopt,repair_cutoff):
        master = self.masters[wage]
        rent = fit.rents
        triples = tuple((*sites,fee) for sites,fee in zip(cuts,fit.charges,strict=True) if fee)
        owner = node.yes[-1] if node.yes else None
        slots = self.K-int(owner is not None)
        started = monotonic()
        limit = self.project.cutoff(node,wage,rent,triples)
        best,required,first,optional,starts,known,skip,ids = self.pool_prices(
            node,master,fit,cuts,owner,slots,limit)
        self.profile['pool_screen'] += monotonic()-started
        self.pricing_trials += 1
        local_reason = bool(node.ancestors or node.rows) or fit.artificial >= 1e-7
        deferred = wage in self.deferred_wages and not local_reason
        if (ids and can_reopt and not deferred and (not skip or repair_cutoff or local_reason)
                and monotonic()<deadline-.035):
            return None,ids,None
        if skip or (ids and deferred):
            self.pool_skips += int(skip)
            return None,(),None
        required_path = self.pool.paths[required] if required is not None else ()
        optional_path = self.pool.paths[optional] if optional is not None else ()
        calls = []
        if owner is not None:
            domain = FleetDomain(self.g,node.no,node.yes,owner)
            cap,discovered,pid = self.call(domain,wage,rent,triples,required_path,
                                           None if limit is None else limit-known,deadline)
            if cap is None:
                return None,(),pid
            calls.append(cap)
            if discovered is not None:
                best = max(best,discovered)
        if slots:
            domain = FleetDomain(self.g,node.no,node.yes,owner,station_only=True)
            cutoff = None
            if limit is not None and (not owner or best!=NO_ROUTE):
                # The other slots can take the best distinct departures
                # after removing the class of the new witness.
                base = limit-sum(starts[:slots-1])-(best if owner else 0)
                cutoff = [base+max(0,value-starts[slots-1]) for value in first]
            cap,_,pid = self.call(domain,wage,rent,triples,optional_path,cutoff,deadline)
            if cap is None:
                return None,(),pid
            calls.append(cap)
        upper = (calls[0]['B'] if owner else 0)+(sum(sorted(calls[-1]['first'][1:],reverse=True)[:slots]) if slots else 0)
        return dict(wage=vars(wage),rent=rent,triples=triples,residual=upper,calls=calls),(),None

    def active(self,node):
        q,h = node.point
        banned,_ = site_domain(node.no,node.yes)
        winners = {}
        started = monotonic()
        for row,hint in zip(self.global_rows,self.root_hints,strict=True):
            n,d,a,b,c,net,rents,triples = row
            cap = net+sum(r for i,r in enumerate(rents) if i not in banned)+cut_charge(triples,banned)
            slack = cap-a*q-b*h
            rank = (slack//c)*max(n*h,d*q)//(n*d) if c else F(slack,max(1,abs(cap)))
            kind = bool(c)
            if kind not in winners or rank<winners[kind][0]:
                winners[kind] = rank,hint
        contact = winners.get(True)
        cuts = () if contact is None else tuple(sorted(
            t[:3] for t in contact[1][1] if sum(v not in banned for v in t[:3])>=2))
        if not winners:
            return [(Wage(self.primal.a,self.primal.b),cuts)]
        self.profile['active'] += monotonic()-started
        return [(winners[kind][1][0],cuts) for kind in (True,False) if kind in winners]

    def child(self,node,event,present):
        return Node(no=node.no if present else (*node.no,event),yes=(*node.yes,event) if present else node.yes,
                    upper=node.upper,inherited_from=node.upper,point=node.point,bases=node.bases.copy(),
                    ancestors=self.relevant(node))

    def bound_child(self,child):
        start = monotonic()
        deadline = min(self.end-.06,start+min(3.0,.28*(self.end-start)))
        if child.projection_version != self.global_version:
            self.above(child)
        reopts = 0
        repair_cutoff = None
        for wage,cuts in self.active(child):
            if child.upper<=self.best or deadline-monotonic()<.055:
                break
            fit = self.lp(child,wage,cuts,deadline=deadline)
            if fit is None:
                continue
            if repair_cutoff is None:
                # The first direction also supplies the branching LP. With an
                # integral fleet, skip prices already ruled out by pool routes.
                repair_cutoff = fit.artificial >= 1e-7 or any(1e-7<x<1-1e-7 for _,x in fit.support)
            self.inherited_children.append((len(cuts),sum(fee>0 for fee in fit.charges),child.inherited_from-child.upper))
            master = self.masters[wage]
            stalled = False
            try:
                while deadline-monotonic()>.035:
                    master.pinned.update(i for i,_ in fit.support)
                    can_reopt = reopts < self.CG_REOPTS and not stalled
                    before = len(self.pool.paths)
                    row,ids,pid = self.row(child,wage,cuts,fit,deadline,can_reopt,repair_cutoff)
                    if row is not None:
                        row_count = len(child.rows)
                        self.above(child,row)
                        if len(child.rows) > row_count:
                            self.deferred_wages.discard(wage)
                            can_reopt = reopts < self.CG_REOPTS
                        elif not all(cap['exact'] for cap in row['calls']):
                            # Revisit this direction with a ready pool or local
                            # evidence before funding more speculative reopts.
                            self.deferred_wages.add(wage)
                            can_reopt = False
                        if (child.upper > self.best and can_reopt and len(self.pool.paths) > before
                                and deadline-monotonic() > .055):
                            started = monotonic()
                            *_,ids = self.pool_prices(child,master,fit,cuts,None,0,None,start=before)
                            self.profile['pool_screen'] += monotonic()-started
                    if pid is not None:
                        ids = (pid,)
                    if not ids or not can_reopt or deadline-monotonic() < .035:
                        break
                    added = master.include(ids,(child.no,child.yes))
                    if not added:
                        break
                    if pid is None:
                        self.reintroduced_columns += added
                    reopts += 1
                    previous = fit
                    fit = self.lp(child,wage,cuts,deadline=deadline)
                    if fit is None:
                        break
                    self.cg_rounds += 1
                    self.cutoff_reopts += int(pid is not None)
                    # A flat LP may have new rents. Price them once and resume
                    # column generation only if the projected row is retained.
                    stalled = (fit.value <= previous.value + master.unit*1e-7
                               and fit.artificial >= previous.artificial - 1e-7)
            finally:
                master.pinned.clear()

    def split_variable(self,node):
        wage,cuts = self.active(node)[0]
        fit = self.lp(node,wage,cuts)
        locked = set(node.no)|set(node.yes)
        flow = defaultdict(float)
        if fit is not None:
            for i,x in fit.support:
                route = self.pool.paths[i]
                for e in (*edges(route),*((STATION,v) for v in route)):
                    if e not in locked:
                        flow[e] += x
        def children(e):
            return [self.child(node,e,p) for p in (False,True)]
        def rank(e):
            return self.branching.rank(e,flow[e]),-abs(flow[e]-.5),e[0]==STATION,e
        options = [e for e,x in flow.items() if 1e-7<x<1-1e-7]
        if options:
            tested = {}
            if fit.artificial<1e-7:
                started = monotonic()
                top = sorted(options,key=rank,reverse=True)[:self.branching.probe_candidates]
                unit = self.masters[wage].unit
                for event in top:
                    if self.branching.ready(event):
                        continue
                    tested[event] = children(event)
                    for present,child in enumerate(tested[event]):
                        trial = self.lp(child,wage,cuts,.065)
                        self.probes += 1
                        if trial is not None and trial.artificial<1e-7:
                            self.branching.update(event,present,flow[event],(fit.value-trial.value)/unit)
                self.profile['strong_branch_wall'] += monotonic()-started
            event = max(options,key=rank)
            if self.branching.ready(event) and event not in tested:
                self.branching.reliable += 1
            return event,flow[event],'LP',tested[event] if event in tested else children(event)
        if flow:
            event = max(flow,key=lambda e:(flow[e],e[0]==STATION,e))
            return event,flow[event],'integral restricted LP',children(event)
        for i,row in enumerate(FleetDomain(self.g,node.no,node.yes).cost):
            for j,cost in enumerate(row):
                if cost<=self.base.limit and (i,j) not in locked:
                    return (i,j),None,'unresolved arc',children((i,j))
        return None,None,None,[]

    def stat(self,leaves):
        reopts = [q[1] for q in self.lp_times if not q[0]]
        priced = [x[0] for x in self.child_rates]
        sr = self.sr_quotes
        lo, hi = self.frontier(leaves)
        factor = self.ratio if self.view else 1
        return dict(L=lo,U=hi,root_U=None if self.root_platform is None else self.root_platform*factor,first_root_U=None if self.first_root_bound is None else self.first_root_bound*factor,
                    unavailable=dict(self.unavailable),
                    nodes=1+2*self.steps,leaves=len(leaves),live=sum(not n.complete and n.upper>self.best for n in leaves),
                    pruned=sum(not n.complete and n.upper<=self.best for n in leaves),
                    exact_leaves=sum(bool(n.complete) for n in leaves),steps=self.steps,
                    catalogue_leaves=sum(n.complete=='catalogue' for n in leaves),
                    terminal_leaves=sum(n.complete=='terminal' for n in leaves),
                    max_depth=max(len(n.no)+len(n.yes) for n in leaves),
                    fraction_splits=self.fractional,station_splits=self.station_splits,
                    arc_splits=self.steps-self.station_splits,strong_probes=self.probes,
                    columns=len(self.pool.paths),root_quotes=self.root_prices,root_flow=self.root_flow,
                    root_rows=len(self.global_rows),root_sr=len(self.root_triples),
                    child_sr=sum(r>0 for r,_,_ in self.inherited_children),
                    lp_sr_sum=sum(r for r,_,_ in self.inherited_children),
                    priced_sr_sum=sum(r for _,r,_ in self.inherited_children),
                    inherited_improved=sum(delta>0 for _,_,delta in self.inherited_children),
                    inherited_max_drop=max((d for _,_,d in self.inherited_children),default=0),
                    retained_rows=self.retained_rows,root_time_s=self.root_time,
                    pool_trials=self.pricing_trials,pool_skips=self.pool_skips,cutoff_hits=self.cutoff_hits,
                    reintroduced_columns=self.reintroduced_columns,cg_rounds=self.cg_rounds,
                    cutoff_reopts=self.cutoff_reopts,
                    returned_columns=self.returned_columns,reliable_splits=self.branching.reliable,
                    projection_table_hits=self.project.minimum.cache_info().hits,
                    projection_peak_hits=self.project.peak.cache_info().hits,
                    child_quotes=len(priced),child_exact=sum(x[1] for x in self.child_rates),
                    sr_quotes=len(sr),sr_exact=sum(x[1] for x in sr),sr_priced=sum(x[2] for x in sr),
                    sr_seconds=sum(x[0] for x in sr),sr_median=median(x[0] for x in sr) if sr else 0.,
                    child_quote_seconds=sum(priced),child_quote_median=median(priced) if priced else 0.,
                    lp_child=len(reopts),lp_child_seconds=sum(reopts),lp_child_median=median(reopts) if reopts else 0.,
                    primal_seconds=self.primal.seconds-self.profile['root_primal'],milp_calls=self.primal.mip_calls,
                    repairs=self.primal.repairs,incomplete_tables=self.partial,negative_owner=self.dead,
                    profile=dict(self.profile),lp_failures=self.lp_failures)

    def bind_root(self,field):
        self.global_proofs = {'linear_rows': [], 'rows': []}
        self.global_rows, self.root_hints = [], []
        for (n,d,a,b,c,total), row in field.lines.items():
            if not c:
                pi, fee = row['proof']['rent'], ()
                self.global_proofs['linear_rows'].append(row)
            else:
                pi, fee = row['pi'], row.get('triples', ())
                self.global_proofs['rows'].append(row)
            self.global_rows.append((n,d,a,b,c,total-sum(pi)-sum(t[3] for t in fee),pi,fee))
            self.root_hints.append((Wage(a,b,c*d,n,d),tuple((*sorted(t[:3]),t[3]*d) for t in fee)))
        self.root_triples = {t[:3] for _,triples in self.root_hints for t in triples}

    def apply_global_cuts(self, work):
        """Propagate newly certified global P+C cuts monotonically across the entire tree."""
        work.field.grid.floor(self.best)
        cap, q, h, alive = work.field.grid.peak()
        if q and h and not self.root.rows:
            self.root.point = q, h
        if len(work.field.lines) != len(self.global_rows):
            self.bind_root(work.field)
            self.project.replace_global_rows(self.global_rows)
            self.global_version += 1
        if cap >= self.root.upper:
            return False, alive
        self.root.upper = cap
        if self.root_platform is not None:
            self.root_platform = min(self.root_platform, cap)
        stack = [(self.root, self.root.upper)]
        while stack:
            node, parent_cap = stack.pop()
            if not node.complete and node.upper > parent_cap:
                node.upper = parent_cap
                node.projection_version = -1
            if node.split is not None:
                _, left, right = node.split
                stack.append((left, node.upper))
                stack.append((right, node.upper))
        return True, alive

    def global_cut_wave(self, deadline, publish, leaves):
        """Run global Price-and-Cut steps interleaved with the branch tree."""
        work = self.root_work
        if work is None or self.root.upper <= self.best:
            return False
        before_U = self.root.upper
        before_alive = work.field.grid.peak()[3]
        last_post = monotonic()
        while deadline - monotonic() > .14 and self.root.upper > self.best:
            self.root_epoch += 1
            work.step(self.root_epoch, deadline)
            improved, alive = self.apply_global_cuts(work)
            if self.root_epoch % 2:
                self.primal.improve(min(deadline, monotonic() + 1.45 + min(4.0, .04 * self.root_epoch)),
                                    point=self.root.point, root_round=False)
                improved2, alive = self.apply_global_cuts(work)
                improved = improved or improved2
            if self.root.upper <= self.best:
                break
            if improved and monotonic() - last_post >= 2.5:
                publish(self.snapshot(leaves))
                last_post = monotonic()
        self.root_prices, self.root_flow = work.round, work.contact.calls
        self.profile['root_linear'] = work.linear_seconds
        self.profile['root_flow'] = work.flow_seconds
        after_alive = work.field.grid.peak()[3]
        return (self.root.upper < before_U) or (before_alive - after_alive >= max(1, before_alive // 200))

    def close_root(self,publish):
        check_grid(self.stock,self.people)
        root = self.root
        root_end = self.clock+.35*(self.end-self.clock)
        self.primal.improve(min(root_end,monotonic()+.86),bootstrap=True,point=root.point,root_round=True)
        work = Root(self)
        self.root_work = work
        reason = 'root budget'
        init_peak = work.field.grid.peak()
        previous = (*init_peak[:3],self.best)
        anchor_alive = init_peak[3]
        stable_phases = set()
        cycle = len(work.contact.damping_cycle)
        last_post = monotonic()
        while root_end-monotonic()>.14 and root.upper>self.best:
            self.root_epoch += 1
            epoch = self.root_epoch
            before = work.contact.calls
            work.step(epoch,root_end)
            cap,q,h,_ = work.field.grid.peak()
            root.upper = min(root.upper,cap)
            if q and h:
                root.point = q,h
            if epoch%2:
                self.primal.improve(min(root_end,monotonic()+1.45+min(8.,.06*epoch)),
                                    point=root.point,root_round=True)
            work.field.grid.floor(self.best)
            signature = work.field.grid.peak()
            root.upper = min(root.upper,signature[0])
            if signature[1] and signature[2]:
                root.point = signature[1:3]
            if root.upper<=self.best:
                reason = 'closed resource grid'
                break
            state = (*signature[:3],self.best)
            alive = signature[3]
            if state!=previous or work.field.last!=root.point or anchor_alive-alive>=max(1,anchor_alive//200):
                stable_phases.clear()
                anchor_alive = alive
            elif work.contact.calls>before:
                stable_phases.add(work.contact.calls % cycle)
            if len(stable_phases)==cycle:
                reason = 'stationary resource sweep'
                break
            previous = state
            if monotonic()-last_post>=2.5:
                self.bind_root(work.field)
                publish(self.snapshot([root]))
                last_post = monotonic()
        self.bind_root(work.field)
        self.project = Projection(self.g,self.global_rows)
        self.root_prices,self.root_flow = work.round,work.contact.calls
        self.profile['root_linear'] = work.linear_seconds
        self.profile['root_flow'] = work.flow_seconds
        self.profile['root_primal'] = self.primal.seconds
        self.emit('root_schedule',epochs=self.root_epoch,reason=reason,point=root.point,root_limit=root_end-self.clock)

    def terminal(self,node):
        # With no undecided admissible arc, every usable arc is required.
        # The union of required arcs fixes the fleet up to vehicle order.
        arcs = {e for e in node.yes if e[0] != STATION}
        successors = {i:j for i,j in arcs if i}
        remaining = set(arcs)
        fleet, used = [], set()
        for _,first in sorted(e for e in arcs if e[0] == 0):
            u, path = first, []
            while u and u not in used:
                used.add(u)
                path.append(u)
                u = successors.get(u,-1)
                if u < 0:
                    break
            if u == 0:
                remaining.difference_update(edges(path))
                fleet.append(path)
        domain = FleetDomain(self.g,node.no,node.yes)
        feasible = (not remaining and len(fleet)<=self.K
                and all(v in used for u,v in node.yes if u == STATION)
                and all(sum(domain.cost[i][j] for i,j in edges(p)) <= domain.limit for p in fleet))
        if feasible:
            score = self.primal.offer_paths(fleet)
        else:
            score = 0
        node.upper,node.complete = score,'terminal'
        if self.view:
            node.original_upper = self.observe(fleet) if feasible else 0
        self.emit('leaf_closed',method=node.complete,depth=len(node.no)+len(node.yes),upper=score)

    def run(self,publish):
        root = self.root
        leaves = [root]
        publish(self.snapshot([root]))
        catalogue_bound = root.upper
        if root.upper:
            self.catalogue(root,complete_first=True)
            exact_root = (root.upper,root.complete)
            root.upper,root.complete = catalogue_bound,''
            if exact_root[1]:
                self.emit('root_schedule',epochs=0,reason='complete route catalogue',point=root.point)
            else:
                self.close_root(publish)
        else:
            exact_root = (0,'')
        self.root_time = monotonic()-self.clock
        self.root_platform = self.first_root_bound = root.upper
        stats = self.stat(leaves)
        last = stats['L'],stats['U']
        publish(self.snapshot(leaves),root_handoff=True)
        self.emit('root',**stats)
        if exact_root[1]:
            root.upper,root.complete = exact_root
            last = self.frontier(leaves)
        last_post = monotonic()
        wave_start = monotonic()
        wave_U = last[1]
        wave_live = stats['live']
        wave_steps = 0
        cut_productive = True
        while monotonic()<self.end-.07 and last[0]<last[1]:
            opened = [n for n in leaves if not n.complete and n.upper>self.best]
            if not opened:
                break
            node = max(opened,key=lambda n:(n.upper,-len(n.no)-len(n.yes)))
            if node.projection_version != self.global_version:
                self.above(node)
            if node.upper>self.best:
                self.primal.improve(min(self.end,monotonic()+1.8),point=node.point)
            if node.upper>self.best and monotonic()<self.end-.06:
                event,x,source,children = self.split_variable(node)
                if event is None:
                    self.terminal(node)
                else:
                    node.split = (event,*children)
                    leaves.remove(node)
                    leaves.extend(children)
                    for child in children:
                        if child.upper>self.best and monotonic()<self.end-.075:
                            self.above(child)
                        if child.upper>self.best and monotonic()<self.end-.075:
                            self.catalogue(child)
                        if not child.complete and child.upper>self.best:
                            self.bound_child(child)
                        self.dead += sum(r['calls'][0]['B']<0 for r in child.rows if child.yes)
                    self.steps += 1
                    wave_steps += 1
                    self.fractional += source == 'LP'
                    self.station_splits += event[0]==STATION
                    self.emit('split',label=event,depth=len(node.yes)+len(node.no)+1,fraction=x,
                              source=source,parent=node.upper,children=[n.upper for n in children])
            stats = self.stat(leaves)
            interval = stats['L'],stats['U']
            if interval[0]<last[0] or interval[1]>last[1]:
                raise ArithmeticError('nonmonotonic certified interval')
            if interval!=last or monotonic()-last_post>=1.5:
                publish(self.snapshot(leaves))
                last_post = monotonic()
            last = interval
            self.emit('frontier',**stats)
            # Adaptive Return-on-Compute interleaving: when a branch wave neither
            # reduces global U nor shrinks the live frontier, run a global P+C wave
            # that tightens all open leaves simultaneously, while keeping B advancing.
            remaining = self.end - monotonic()
            branch_slice = min(15.0, max(3.5, .05 * remaining))
            if (self.root_work is not None and wave_steps >= 1 and remaining > 2.0
                    and last[0] < last[1] and monotonic() - wave_start >= branch_slice):
                branch_helped = (last[1] < wave_U) or (stats['live'] <= wave_live)
                if not branch_helped:
                    cut_slice = min(remaining - .5, 30.0 if cut_productive else 10.0)
                    cut_productive = self.global_cut_wave(monotonic() + cut_slice, publish, leaves)
                    stats = self.stat(leaves)
                    interval = stats['L'], stats['U']
                    if interval[0] < last[0] or interval[1] > last[1]:
                        raise ArithmeticError('nonmonotonic certified interval')
                    if interval != last or monotonic() - last_post >= 1.5:
                        publish(self.snapshot(leaves))
                        last_post = monotonic()
                    last = interval
                    self.emit('frontier', **stats)
                wave_start = monotonic()
                wave_U = last[1]
                wave_live = stats['live']
                wave_steps = 0
        stats = self.stat(leaves)
        publish(self.snapshot(leaves))
        self.emit('finish',**stats)
        self.emit('incumbents',observations=self.primal.improvements)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('graph', type=Path)
    p.add_argument('--seconds', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--vehicles', type=int)
    args = p.parse_args()
    end = monotonic()+args.seconds
    payload = args.graph.read_bytes()
    g, unit, units, sha, view = upper_view(payload,args.vehicles)
    tree = Search(g, unit, units[0], sha, end, view)
    tree.raw_k = g['raw_vehicles']
    if view:
        tree.emit('inventory_view',step=view.step,original_unit=str(view.unit),coarse_unit=str(unit),
                  original_points=sum(view.original['supply'])*tree.people,coarse_points=tree.stock*tree.people,
                  original_sha256=view.digest,coarse_sha256=sha)

    def publish(packet,root_handoff=False):
        encoded = dump_certificate(packet)
        temp = args.output.with_suffix('.tmp')
        temp.write_text(encoded+'\n')
        temp.replace(args.output)
        event = dict(event='certificate',L=packet['L'],U=packet['U'],
                     root_ready=packet['root_ready'],root_handoff=root_handoff)
        print(json.dumps(event,separators=(',',':'))[:-1]+',"packet":'+encoded+'}',flush=True)

    try:
        tree.run(publish)
    finally:
        tree.worker.close()


if __name__ == '__main__':
    main()
