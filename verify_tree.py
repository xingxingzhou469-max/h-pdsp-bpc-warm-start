"""Replay a fleet tree without its solver, LP, route pool or numerical libraries."""

import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction as F
from hashlib import sha256
from heapq import heappop, heappush
from math import gcd
import json
from pathlib import Path
from time import monotonic

from audit import Original, replay_price
from audit_src.original import decode_json, graph_from_data, replay_physical
from audit_src.pricing import Network, PriceReplay, parse_price
from audit_src.flow import reprice_flow, triple_charges


if not __debug__:  # Proof obligations use assertions.
    raise RuntimeError("run the verifier without Python optimisation")

STATION = -2
GRID_POINTS = 25_000_000
INT_MAX = 2**31 - 1


def members(e):
    return {v for v in e if v > 0}


def roads(g, no, yes, excluded=()):
    zero = any(g.clock[u][v] == 0 for u in range(g.n) for v in range(g.n) if u != v)
    factor, offset = (g.n, 1) if zero else (1, 0)
    time = factor*g.time + offset*g.n
    matrix = [[duration*factor+offset if u != v and duration <= g.time else time+1
               for v,duration in enumerate(row)] for u,row in enumerate(g.clock)]
    blocked = {v for u, v in no if u == STATION} | set(excluded)
    for u, v in no:
        if u != STATION:
            matrix[u][v] = time+1
    for u in range(g.n):
        for v in range(g.n):
            if u in blocked or v in blocked:
                matrix[u][v] = time+1
    for u, v in yes:
        if u == STATION:
            continue
        if u:
            for j in range(g.n):
                if j != v:
                    matrix[u][j] = time+1
        if v:
            for i in range(g.n):
                if i != u:
                    matrix[i][v] = time+1
    return matrix, time


def minimum(g, sizes, fee, yes, no):
    forced = set().union(*(members(a) for a in yes))
    forbidden = {v for u, v in no if u == STATION}
    baseline = sum(sizes[i] for i in forced)
    mass = sum(sizes)
    inf = 2*sum(map(abs, fee))+1
    prices = [inf]*(mass+1)
    prices[baseline] = sum(fee[i] for i in forced if sizes[i])
    current = baseline
    for i, w in enumerate(sizes):
        if not w or i in forced or i in forbidden:
            continue
        for p in range(current, -1, -1):
            if prices[p] < inf:
                prices[p+w] = min(prices[p+w], prices[p]+fee[i])
        current += w
    for p in range(mass-1, -1, -1):
        prices[p] = min(prices[p], prices[p+1])
    return prices, inf


def return_times(matrix, time):
    arrival = [time+1]*len(matrix)
    arrival[0] = 0
    heap = [(0, 0)]
    while heap:
        value, v = heappop(heap)
        if value != arrival[v]:
            continue
        for u, row in enumerate(matrix):
            if value+row[v] < arrival[u]:
                arrival[u] = value+row[v]
                heappush(heap, (arrival[u], u))
    return arrival


def physical_routes(g, no, yes):
    matrix, time = roads(g, no, yes)
    returned = return_times(matrix, time)
    pending = [((0,), time, 1)]
    while pending:
        path, left, mask = pending.pop()
        u = path[-1]
        if u and matrix[u][0] <= left:
            yield path[1:], mask ^ 1
        for v in range(1, g.n):
            if not mask & (1<<v) and matrix[u][v]+returned[v] <= left:
                pending.append(((*path, v), left-matrix[u][v], mask | (1<<v)))


def value_for_witness(g, witness, K):
    used = set()
    atoms = []
    assert len(witness) <= K
    for trip in witness:
        path = trip['nodes']
        assert path and all(type(i) is int and 0 < i < g.n for i in path)
        assert sum(g.clock[u][v] for u, v in zip([0, *path], [*path, 0])) <= g.time
        inventory = F(0)
        for v, amount in zip(path, trip['amounts'], strict=True):
            assert v not in used
            used.add(v)
            volume = F(amount)
            assert volume >= 0
            if g.stock[v]:
                assert volume <= g.stock[v]
                inventory += volume
            elif g.population[v]:
                inventory -= volume
                if volume:
                    atoms.append((volume, g.population[v]))
            else:
                assert volume == 0
            assert 0 <= inventory <= g.cap
    return pair_energy(atoms)


def pair_energy(atoms):
    # No interpolation or floating-point quantities are involved.
    sorted_atoms = sorted(((F(a)/h, a, h) for a, h in atoms if a), reverse=True)
    above, score = 0, 0
    for _, supply, people in sorted_atoms:
        score += supply*(2*above+people)
        above += people
    return score


def water_blocks(g, path):
    # Evaluate the greedy capped maximum delivery and its right derivative.
    def line(t):
        amount = slope = used = derivative = 0
        for v in path:
            if g.stock[v]:
                amount, slope = min((amount+g.stock[v], slope), (g.cap, 0))
            elif g.population[v]:
                h = g.population[v]
                drop, d = min((amount, slope), (t*h, h))
                used, derivative = used+drop, derivative+d
                amount, slope = amount-drop, slope-d
        return used-t*derivative, derivative

    first = line(F(0))
    last = line(F(sum(g.stock)+1))
    pending = [(first, last)]
    groups = []
    while pending:
        u, v = pending.pop()
        if u == v:
            continue
        q, h = v[0]-u[0], u[1]-v[1]
        t = F(q, h)
        middle = line(t)
        if middle[0]+t*middle[1] == u[0]+t*u[1]:
            groups.append((q, h))
        else:
            assert u[1] > middle[1] > v[1]
            pending.extend(((u, middle), (middle, v)))
    return groups


def enumerate_fleets(g, no, yes, K):
    paths = []
    for path, mask in physical_routes(g, no, yes):
        arcset = set(zip((0, *path), (*path, 0)))
        flags = sum(1<<i for i, e in enumerate(yes) if (e[1] in path if e[0] == STATION else e in arcset))
        blocks = water_blocks(g, path)
        if flags or blocks:
            paths.append((mask, flags, blocks))
    hit = (1 << len(yes))-1
    pending = [(0, K, 0, 0, [])]
    best = 0
    while pending:
        start, left, mask, required, atoms = pending.pop()
        if required == hit:
            best = max(best, pair_energy(atoms))
        if left:
            for j in range(start, len(paths)):
                visits, flags, blocks = paths[j]
                if not visits & mask:
                    pending.append((j+1, left-1, mask|visits, required|flags, atoms+blocks))
    return best


def terminal_value(g, no, yes, vehicles):
    """Rebuild the uniquely fixed set of depot tours from the committed arcs."""
    matrix, limit = roads(g,no,yes)
    required = {(i,j) for i,j in yes if i != STATION}
    locked = set(no) | required
    assert all((i,j) in locked or cost>limit for i,row in enumerate(matrix) for j,cost in enumerate(row))
    successors = {i:j for i,j in required if i}
    paths, visited, covered = [], set(), set()
    for _, first in sorted(edge for edge in required if edge[0] == 0):
        i,tail,route,total = 0,first,[],0
        while tail:
            if tail in visited or tail not in successors:
                return 0
            visited.add(tail)
            route.append(tail)
            covered.add((i,tail))
            total += matrix[i][tail]
            i,tail = tail,successors[tail]
        covered.add((i,0))
        if total+matrix[i][0] > limit:
            return 0
        paths.append(route)
    if (len(paths)>vehicles or covered != required
            or any(i == STATION and j not in visited for i,j in yes)):
        return 0
    return pair_energy([block for path in paths for block in water_blocks(g,path)])


def without_inventory(blob):
    """Mask inventory tokens, retaining every other byte of the original JSON."""
    text = blob.decode('utf-8')
    parse = json.JSONDecoder().raw_decode
    skip = lambda i: len(text) - len(text[i:].lstrip())
    pos = skip(0)
    assert text[pos]=='{'
    pos = skip(pos+1)
    spans = []
    while text[pos]!='}':
        name,j = parse(text,pos)
        colon = skip(j)
        assert text[colon]==':'
        start = skip(colon+1)
        _,stop = parse(text,start)
        if name in ('supply','capacity'):
            spans.append((start,stop))
        pos = skip(stop)
        if text[pos]=='}':
            break
        assert text[pos]==','
        pos = skip(pos+1)
    assert len(spans)==2 and skip(pos+1)==len(text)
    for start,stop in reversed(spans):
        text = text[:start]+'0'+text[stop:]
    return text.encode('utf-8')


def prove_minimal_step(stocks, capacity, budget, step):
    """Exclude every smaller M by grouping possible post-GCD units into intervals."""
    amounts = (*stocks, capacity)
    rounded = tuple(-(-v//step) for v in amounts)
    assert sum(rounded[:-1]) // gcd(*rounded) <= budget
    low, high = 1, capacity
    while low < high:
        mid = (low+high)//2
        if sum(-(-v//mid) for v in stocks) > budget:
            low = mid+1
        else:
            high = mid
    assert len(stocks) <= budget
    # At the effective unit x=M*d, write ceil(v/x)=r. A candidate is
    # valid exactly when x*r-v<M for every coefficient, with gcd(r)=1.
    x = low
    while True:
        r = [-(-v//x) for v in amounts]
        ends = [(v-1)//(k-1) for v,k in zip(amounts,r) if k>1]
        last = min(ends,default=None)
        if gcd(*r)==1:
            gap = max(x*k-v for v,k in zip(amounts,r))
            assert gap>0, 'original inventory normalization failed'
            d = (x-1)//gap
            while d:
                trial = (x-1)//d+1
                if trial >= step:
                    break
                first = (x-1)//trial+1
                effective = trial*first
                if (last is None or effective<=last) and max(
                        effective*k-v for v,k in zip(amounts,r)) < trial:
                    raise ValueError('inventory step is not minimal')
                d = first-1
        if last is None:
            return
        x = last+1


class Verifier:
    def __init__(self, graph, vehicles=None):
        self.blob = graph if isinstance(graph,bytes) else graph.read_bytes()
        raw = decode_json(self.blob)
        self.g = Original(self.blob,raw,vehicles)
        self.raw = graph_from_data(raw,self.g.K)
        self.network = Network(self.raw)
        self.root_cache = {'native': str(Path(__file__).with_name('audit_src')/'timed_core'),
                           'native_flow': str(Path(__file__).with_name('audit_src')/'timed_flow')}
        self.K = min(self.g.K, sum(s > 0 for s in self.g.stock), sum(h > 0 for h in self.g.population))
        self.checked = {}
        self.inequalities = {}
        self.enumerated = {}
        self.coarse = None

    def validate_row(self, row, no, yes):
        fingerprint = (no, yes, json.dumps(row, sort_keys=True))
        if fingerprint in self.checked:
            return
        g = self.g
        rent = row['rent']
        assert len(rent) == g.n and not rent[0]
        assert all(type(p) is int and p >= 0 for p in rent)
        assert not any(r for s, h, r in zip(g.stock, g.population, rent) if s == h == 0)
        w = row['wage']
        assert set(w) == {'a','b','c','numerator','denominator'}
        assert all(type(v) is int for v in w.values()) and w['denominator'] > 0
        assert w['c'] >= 0 and w['numerator'] >= 0
        triples = self.taxes(row['triples'])
        assert all(t[:3] in self.root_triples for t in triples)
        assert w['c'] == 0 or w['numerator'] > 0
        owner = yes[-1] if yes else None
        excluded = []
        if owner:
            excluded.append((owner, ()))
            if self.K > 1:
                excluded.append(((-1, -1), members(owner)))
        else:
            excluded.append(((-1, -1), ()))
        caps = []
        for (required, blocked), call in zip(excluded, row['calls'], strict=True):
            assert 0 <= call['width'] <= 8 and len(call['first']) == g.n
            assert type(call['B']) is int and (call['B'] >= 0 or required[1] >= 0)
            assert all(type(x) is int and 0 <= x <= max(0, call['B']) for x in call['first'])
            proof = dict(rents=rent, wage=w, width=call['width'])
            matrix, horizon = roads(g, no, yes, blocked)
            assert 0 <= horizon < INT_MAX, 'child certificate exceeds native replay horizon'
            outcome = replay_price(g, proof, call['B'], seconds=15, roads=(matrix,horizon),
                                   required=required, triples=triples)
            if outcome['timed_out']:
                raise TimeoutError('independent child pricing replay did not finish')
            assert outcome['pass'], (no, yes, call['B'], outcome)
            assert all(b >= min(max(0, call['B']), a) for a, b in zip(outcome['starts'], call['first'], strict=True))
            caps.append((call['B'], sorted(call['first'][1:], reverse=True)))
        if not owner:
            upper = sum(caps[0][1][:self.K])
        else:
            upper = caps[0][0]
            if self.K > 1:
                upper += sum(caps[1][1][:self.K-1])
        assert row['residual'] == upper
        self.checked[fingerprint] = True

    def taxes(self, rows):
        triples = triple_charges(self.raw, rows)
        assert len({t[:3] for t in triples}) == len(triples)
        return triples

    def root_rows(self, proofs):
        rows = []
        for row in proofs['linear_rows']:
            proof = row['proof']
            assert proof['kind'] == 'price' and proof.get('metric','linear') == 'linear'
            a,b,rent,B = parse_price(self.raw, proof)
            key = ('strong-root-linear',a,b,rent,B)
            if key not in self.root_cache:
                replay = PriceReplay(self.network,a,b,rent,proof['oracle'],
                                     self.root_cache.setdefault('relaxation', []),
                                     native=self.root_cache['native'])
                method = replay.prepare(B)
                if method is None:
                    assert next(replay.cover(B+1),None) is None, 'root linear price violated'
                self.root_cache[key] = True
            assert (row['a'],row['b'],row['total']) == (a,b,sum(rent)+self.K*B)
            rows.append((1,1,a,b,0,self.K*B,rent,()))
        for row in proofs['rows']:
            n,d,a,b,c = row['row']
            trips = self.taxes(row.get('triples',[]))
            _,rent,B,_ = reprice_flow(self.network,row,self.root_cache)
            rows.append((n,d,a,b,c,self.K*max(0,B),rent,trips))
        self.root_triples = {t[:3] for row in rows for t in row[-1]}
        return rows

    def close_resource(self, rows, no, yes, claim, global_rows):
        g = self.g
        banned = {v for u, v in no if u == STATION}
        required = set().union(*(members(e) for e in yes))
        if banned & required or not self.K:
            return True
        S = sum(w for i, w in enumerate(g.stock) if i not in banned)
        H = sum(w for i, w in enumerate(g.population) if i not in banned)
        if S*H <= claim:
            return True
        prepared = []
        for row in rows:
            cache = (frozenset(banned), frozenset(required), json.dumps(row, sort_keys=True))
            if cache not in self.inequalities:
                w = row['wage']
                fee = [w['denominator']*(w['a']*s+w['b']*h)-r for s,h,r in zip(g.stock,g.population,row['rent'])]
                a, ai = minimum(g,g.stock,fee,yes,no)
                b, bi = minimum(g,g.population,fee,yes,no)
                extent = bisect_left(b,bi)-1
                credit = sum(f for i,j,k,f in row['triples'] if len({i,j,k}-banned) >= 2)
                self.inequalities[cache] = (a,ai,b,extent,w['numerator'],w['denominator'],w['c'],row['residual']+credit)
            prepared.append(self.inequalities[cache])
        roots = []
        for p,d,a,b,c,net,rent,triples in global_rows:
            total = net+sum(r for i,r in enumerate(rent) if i not in banned)
            total += sum(f for i,j,k,f in triples if len({i,j,k}-banned) >= 2)
            roots.append((p,d,a,b,c,total))
        for s in range(claim//H+1, S+1):
            lo, hi = claim//s+1, H
            clipped = []
            for p,d,a,b,c,total in roots:
                capacity = total-a*s
                if b > 0:
                    hi = min(hi,capacity//b)
                elif b < 0:
                    lo = max(lo,-((-capacity)//b))
                elif capacity < 0:
                    hi = 0
                if c:
                    clipped.append((None,p,d,(claim+1)*p*d,capacity,b,c))
            for a,ai,b,extent,p,d,c,cap in prepared:
                if a[s] == ai:
                    hi = 0
                    break
                net = cap-a[s]
                hi = min(hi,extent,bisect_right(b,net)-1)
                if c:
                    clipped.append((b,p,d,(claim+1)*p*d,net,0,c))
            pending = [(lo,hi)] if lo <= hi else []
            while pending:
                l,h = pending.pop()
                if any(max(p*h,d*s)*((net-(cost[l] if cost is not None else b*(l if b>=0 else h)))//c)
                       < target for cost,p,d,target,net,b,c in clipped):
                    continue
                if l == h:
                    return False
                m = (l+h)//2
                pending.extend(((l,m),(m+1,h)))
        return True

    def check(self, packet):
        if packet['schema']=='hpdp-inventory-tree/v1':
            return self.check_inventory(packet)
        return self.check_tree(packet)

    def witness_value(self, packet):
        graph = self.g
        plans = packet['witness']
        physical = value_for_witness(graph,plans,self.K)
        canonical = pair_energy([block for path in plans for block in water_blocks(graph,path['nodes'])])
        assert physical == canonical and F(canonical).denominator == 1
        lower = int(canonical)
        original_area = graph.stock_unit*graph.population_unit
        reported_area = graph.stock_unit/max(1,sum(graph.population))
        original, _ = replay_physical(self.raw,[(r['nodes'],[graph.stock_unit*F(x) for x in r['amounts']],None) for r in plans])
        assert original == F(packet['L']) == lower*reported_area and F(packet['L_E']) == lower*original_area
        return lower, original_area, reported_area

    def exact_leaf(self, method, no, yes):
        key = method, no, yes
        if key not in self.enumerated:
            operation = terminal_value if method=='terminal' else enumerate_fleets
            self.enumerated[key] = operation(self.g,no,yes,self.K)
        return self.enumerated[key]

    def check_tree(self, packet, original=None):
        graph = self.g
        assert packet['schema']=='strong-root-fleet-tree/v1'
        assert type(packet['vehicles']) is int and packet['vehicles']==graph.K
        assert packet['graph_sha256']==graph.digest
        lower, original_area, reported_area = self.witness_value(packet)
        raw_lower, ratio, raw_upper = 0, 1, None
        if original is not None:
            original_checker, raw_lower, ratio = original
            raw_upper = raw_lower
        global_rows = self.root_rows(packet['root_rows'])
        root = packet['root_upper']
        assert type(root) is int and 0 <= root <= sum(graph.stock)*sum(graph.population)
        first = packet.get('first_root_upper',root if packet['root_ready'] else None)
        if packet['root_ready']:
            assert type(first) is int and root <= first <= sum(graph.stock)*sum(graph.population)
        else:
            assert first is None
        if not packet['tree']['enumeration']:
            assert packet['tree']['upper'] == root
        else:
            assert packet['root_ready']
        assert self.close_resource((),(),(),root,global_rows), 'unproved root bound'
        upper = lower
        count = catalogue = terminal = live = pruned = 0
        todo = [(packet['tree'],(),(),(),root)]
        while todo:
            node,no,yes,inherited,parent = todo.pop()
            count += 1
            assert type(node['upper']) is int and 0 <= node['upper'] <= parent
            for row in node['rows']:
                assert packet['root_ready']
                self.validate_row(row,no,yes)
            rows = (*inherited,*node['rows'])
            claim = node['upper']
            method = node['enumeration']
            raw_claim = claim*ratio
            if method:
                assert method in ('catalogue','terminal')
                assert self.exact_leaf(method,no,yes) == claim
                assert 'split' not in node
                catalogue += method=='catalogue'
                terminal += method=='terminal'
                if original is not None:
                    raw_claim = original_checker.exact_leaf(method,no,yes)
                    assert node['original_upper'] == raw_claim <= claim*ratio
            elif claim < parent:
                assert self.close_resource(rows,no,yes,claim,global_rows), (no,yes,claim)
            if 'split' not in node:
                upper = max(upper,claim)
                if raw_upper is not None:
                    raw_upper = max(raw_upper,raw_claim)
                if not method:
                    is_live = raw_claim > raw_lower if original is not None else claim > lower
                    live += is_live
                    pruned += not is_live
                continue
            assert packet['root_ready']
            label,left,right = node['split']
            u,v = label
            branch = u,v
            assert type(u) is int and type(v) is int
            assert (u == STATION and 0 < v < graph.n) or (0 <= u < graph.n and 0 <= v < graph.n and u != v)
            assert branch not in no and branch not in yes
            todo.append((right,no,(*yes,branch),rows,claim))
            todo.append((left,(*no,branch),yes,rows,claim))
        assert F(packet['U']) == upper*reported_area and F(packet['U_E']) == upper*original_area
        assert 0 <= lower <= upper <= root
        assert type(packet['root_ready']) is bool
        assert packet.get('catalogue_leaves',catalogue)==catalogue and packet.get('terminal_leaves',terminal)==terminal
        result = {'L': packet['L'], 'U': packet['U'], 'root_U': str(root*reported_area),
                  'first_root_U': None if first is None else str(first*reported_area),
                  'root_ready': packet['root_ready'], 'nodes': count, 'exact_leaves': catalogue+terminal,
                  'catalogue_leaves': catalogue, 'terminal_leaves': terminal,
                  'live_leaves': live, 'pruned_leaves': pruned, 'priced_rows': len(self.checked),
                  'root_rows': len(global_rows), 'root_sr': len(self.root_triples)}
        return result if raw_upper is None else (result, raw_upper)

    def check_inventory(self, packet):
        raw, g = self.raw, self.g
        assert packet['graph_sha256']==g.digest and type(packet['vehicles']) is int and packet['vehicles']==g.K
        assert self.K and raw.people>0
        budget = min(INT_MAX,GRID_POINTS//raw.people)
        assert raw.stock>budget
        step = packet['step']
        assert type(step) is int and 1<step<=raw.capacity
        assert F(packet['original_unit'])==raw.stock_unit
        blob = packet['coarse_graph'].encode('utf-8')
        assert packet['coarse']['graph_sha256']==sha256(blob).hexdigest()
        if self.coarse is None:
            assert without_inventory(blob)==without_inventory(self.blob)
            upper = Verifier(blob,g.K)
            assert upper.g.K==g.K and upper.K==self.K
            q = raw.stock_unit*step
            assert upper.raw.original_supply==tuple(q*(-(-s//step)) for s in raw.supply)
            assert upper.raw.original_capacity==q*(-(-raw.capacity//step))
            assert upper.raw.stock<=budget
            prove_minimal_step(tuple(s for s in raw.supply if s),raw.capacity,budget,step)
            self.coarse = blob,step,upper
        registered, expected_step, upper = self.coarse
        assert blob==registered and step==expected_step
        assert F(packet['coarse_unit'])==upper.g.stock_unit
        ratio = upper.g.stock_unit/g.stock_unit
        assert ratio.denominator==1 and ratio>=step
        lower, area, norm = self.witness_value(packet)
        result, bound = upper.check_tree(packet['coarse'],(self,lower,int(ratio)))
        assert F(packet['U'])==bound*norm and F(packet['U_E'])==bound*area
        assert packet['root_ready'] is result['root_ready']
        assert packet['optimal'] is (lower==bound)
        assert lower<=bound and F(packet['L'])<=F(result['L'])<=F(result['U'])
        assert bound*norm<=F(result['U'])
        return dict(result,L=packet['L'],U=packet['U'],optimal=packet['optimal'],mode='inventory',
                    step=step,original_sha256=g.digest,coarse_sha256=upper.g.digest,
                    original_unit=str(g.stock_unit),coarse_unit=str(upper.g.stock_unit),
                    original_points=raw.stock*raw.people,coarse_points=upper.raw.stock*upper.raw.people,
                    coarse_L=result['L'],coarse_U=result['U'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph', type=Path)
    parser.add_argument('packet', nargs='+', type=Path)
    parser.add_argument('--vehicles', type=int)
    parser.add_argument('--receipt', required=True, type=Path)
    args = parser.parse_args()
    begin = monotonic()
    checker = Verifier(args.graph,args.vehicles)
    output = []
    for p in args.packet:
        blob = p.read_bytes()
        result = checker.check(json.loads(blob))
        output.append(dict(file=str(p), sha256=sha256(blob).hexdigest(), **result))
        print(p.name, result, flush=True)
    args.receipt.write_text(json.dumps(dict(graph=checker.g.digest, elapsed_seconds=monotonic()-begin,
                                            L_gt_U=0, verified=output), indent=2)+'\n')


if __name__ == '__main__':
    main()
