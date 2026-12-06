"""Independent original-input replay for a visited-resource ownership box."""

import argparse
from collections import Counter
from functools import lru_cache
from heapq import heapify, heappop, heappush
import json

from audit_src.original import graph_from_data, integer, rational, read_json, replay_physical, require


def _role_access(g):
    edges = [[(j, cost) for j, cost in enumerate(row) if j != i and cost is not None]
             for i, row in enumerate(g.step)]
    reverse = [[] for _ in edges]
    for i, row in enumerate(edges):
        for j, cost in row:
            reverse[j].append((i, cost))

    def shortest(arcs, start, inner):
        times = [g.limit + 1] * g.n
        for node, value in start:
            times[node] = value
        heap = [(v, j) for j, v in enumerate(times) if v <= g.limit]
        heapify(heap)
        while heap:
            value, i = heappop(heap)
            if value != times[i]:
                continue
            for j, c in arcs[i]:
                if (not j and inner) or value+c >= times[j]:
                    continue
                times[j] = value+c
                heappush(heap, (value+c, j))
        return times

    go, back = shortest(edges, [(0,0)], False), shortest(reverse, [(0,0)], False)
    first = shortest(edges, ((i,go[i]) for i,s in enumerate(g.supply) if s), True)
    last = shortest(reverse, ((i,back[i]) for i,h in enumerate(g.population) if h), True)
    return [i for i in range(1,g.n) if first[i] + last[i] <= g.limit], edges, reverse


def _rows(g, edges, reverse, potential):
    T = g.limit
    shifted = [[(j,c+potential[i]-potential[j]) for j,c in row] for i,row in enumerate(edges)]
    require(all(c>=0 for row in shifted for _,c in row),'clock potential gives a negative physical arc')
    out = [min((c for _,c in row), default=T+1) for row in shifted]
    inc = [min((c for _,c in row), default=T+1) for row in reverse]
    both = [min((c+d for a,c in before for b,d in after if a != b), default=2*T+1)
            for before,after in zip(reverse,shifted)]
    return ((T-out[0],out), (T-inc[0],inc), (2*T-both[0],both))


def _resource_table(nodes, weights, costs, cap, unreachable):
    table = [0]+[unreachable]*cap
    for i in nodes:
        w = weights[i]
        if not w or w > cap:
            continue
        table[w:] = [min(a,b+costs[i]) for a,b in zip(table[w:],table[:-w])]
    return table


def _pick_owners(values, tick):
    groups = sorted(Counter(values).items(), reverse=True)
    subsets = [1]*(len(groups)+1)
    totals = [0]*(len(groups)+1)
    for j in range(len(groups)-1,-1,-1):
        weight,count=groups[j]
        sums=subsets[j+1]
        for _ in range(count):
            sums |= sums<<weight
        subsets[j]=sums
        totals[j]=totals[j+1]+weight*count

    @lru_cache(maxsize=100000)
    def owners(i, quotas):
        tick()
        if not quotas:
            return True
        total=sum(quotas)
        bits=subsets[i]
        if not (bits>>total&1) or any(not (bits>>q&1) for q in quotas):
            return False
        if len(quotas)==1:
            return True
        w,num=groups[i]
        need=max(0,(total-totals[i+1]+w-1)//w)
        assigned=[]

        def distribute(j,available,last):
            tick()
            if j==len(quotas):
                return num-available>=need and owners(i+1,tuple(sorted(v for v in assigned if v)))
            if num-available+sum(min(available,q//w) for q in quotas[j:])<need:
                return False
            q=quotas[j]
            hi=min(available,q//w)
            if j and q==quotas[j-1]:
                hi=min(hi,last)
            for take in range(hi,-1,-1):
                rem=q-w*take
                if not (subsets[i+1]>>rem&1):
                    continue
                assigned.append(rem)
                ok=distribute(j+1,available-take,take)
                assigned.pop()
                if ok:
                    return True
            return False

        return distribute(0,num,num)

    return lambda bins: owners(0,tuple(sorted(bins)))


def replay_balance(g, raw_box, target, *, clock_potential=None, max_axis=24000, max_points=512, max_work=3_000_000):
    box = [integer(q, 'balance coordinate') for q in raw_box]
    require(len(box)==4, 'balance box must have four coordinates')
    s0,s1,h0,h1=box
    target=integer(target,'balance bound')
    require(s0<=s1<=g.stock and h0<=h1<=g.people,'balance box outside original resource grid')
    if s1*h1<=target or not g.vehicles:
        return dict(points=0,work=0,energy_bound=target)
    require(max(s1,h1)<=max_axis,'balance receipt exceeds replay resource limit')
    nodes,edges,reverse = _role_access(g)
    potential = [0]*g.n if clock_potential is None else [integer(p,'clock potential') for p in clock_potential]
    require(len(potential)==g.n and potential[0]==0,'bad clock potential dimensions')
    rows=[]
    for lim,charges in _rows(g,edges,reverse,potential):
        unreachable=2*g.limit*g.vehicles+sum(charges)+1
        rows.append((lim,_resource_table(nodes,g.supply,charges,s1,unreachable),
                     _resource_table(nodes,g.population,charges,h1,unreachable)))
    work=0
    tested=0

    def tick():
        nonlocal work
        work+=1
        require(work<=max_work,'balance replay work limit reached')

    stock_owners = _pick_owners([g.supply[i] for i in nodes if g.supply[i]],tick)
    pop_owners = _pick_owners([g.population[i] for i in nodes if g.population[i]],tick)

    def partition(S,H,loss):
        if not stock_owners((S,)) or not pop_owners((H,)):
            return None
        known=[]
        for q in range(1,S+1):
            tick()
            hlo=max(1,(H*q-loss+S-1)//S)
            hhi=min(H,(H*q+loss)//S)
            for h in range(hlo,hhi+1):
                tick()
                if all(stock[q]+people[h]<=clock for clock,stock,people in rows):
                    known.append((q,h))
        types=set(known)
        prefix=[]

        def dfs(i,s,h,m,paid):
            tick()
            if paid+sum(abs(s*v-h*u) for u,v in prefix)>loss:
                return None
            if m==1:
                tail=(s,h)
                if tail in types and (not prefix or tail>=prefix[-1]):
                    groups=prefix+[tail]
                    if stock_owners([q for q,_ in groups]) and pop_owners([p for _,p in groups]):
                        return groups
                return None
            for j in range(i,len(known)):
                q,p=known[j]
                tick()
                if m*q>s:
                    break
                if p>=h:
                    continue
                charge=sum(abs(q*v-p*u) for u,v in prefix)
                prefix.append((q,p))
                answer=dfs(j,s-q,h-p,m-1,paid+charge)
                prefix.pop()
                if answer:
                    return answer
            return None

        for count in range(1,g.vehicles+1):
            if all(stock[S]+people[H]<=count*clock for clock,stock,people in rows):
                answer=dfs(0,S,H,count,0)
                if answer:
                    return answer
        return None

    for s in range(max(1,s0,target//max(1,h1)+1),s1+1):
        for h in range(max(1,h0,target//s+1),h1+1):
            tested+=1
            require(tested<=max_points,'balance replay box has too many competitive points')
            match=partition(s,h,s*h-target-1)
            require(match is None,f'balance box remains open at {(s,h)} with groups {match}')
    return dict(points=tested,work=work,energy_bound=target)


def verify(graph_path, result_path, case=None):
    source, digest = read_json(graph_path)
    doc, _ = read_json(result_path)
    if case is not None:
        doc=doc[case]
    graph=graph_from_data(source)
    require(digest==doc['graph_sha256'],'balance witness original graph digest differs')
    require(doc['vehicles']==graph.vehicles,'balance witness vehicle count differs')
    plan=[(r['nodes'],[graph.stock_unit*rational(x,'normalized route amount') for x in r['amounts']],None)
          for r in doc['routes']]
    lower,times=replay_physical(graph,plan)
    require(lower*graph.people/graph.stock_unit==doc['energy'],'balance physical numerator differs')
    proof=doc['upper']
    require(proof['kind']=='balance' and proof['status']=='proved','missing completed balance proof')
    require(proof['box']==[0,graph.stock,0,graph.people],
            'standalone balance U requires a box covering the complete original domain')
    row=replay_balance(graph,proof['box'],proof['energy_bound'],clock_potential=proof.get('clock_potential'))
    require(lower*graph.people/graph.stock_unit<=row['energy_bound'],'balance lower exceeds bound')
    upper=graph.stock_unit*row['energy_bound']/graph.people if graph.people else 0
    return dict(ok=True,L=str(lower),U=str(upper),times=times,**row)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('graph')
    parser.add_argument('result')
    parser.add_argument('--case')
    args=parser.parse_args()
    print(json.dumps(verify(args.graph,args.result,args.case),separators=(',',':')))
