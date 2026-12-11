"""Exact resource projection over the occupied stock and population."""
from functools import lru_cache

import numpy as np

from graph_model import STATION
from pricing import Wage


def minimum_site_cost(sizes, fees, mandatory, banned):
    """Exact minimum fee among site subsets reaching at least each mass."""
    inf = 1 + 2*sum(map(abs, fees))
    n = sum(sizes)
    dtype = np.int64 if inf < 2**60 else object
    cost = np.full(n+1, inf, dtype=dtype)
    base = sum(sizes[i] for i in mandatory)
    cost[base] = sum(fees[i] for i in mandatory if sizes[i])
    end = base
    for i, (size, fee) in enumerate(zip(sizes, fees, strict=True)):
        if not size or i in mandatory or i in banned:
            continue
        prev = cost[:end+1].copy()
        window = cost[size:size+end+1]
        np.minimum(window, np.where(prev == inf, inf, prev + fee), out=window)
        end += size
    return np.minimum.accumulate(cost[::-1])[::-1], inf


def site_domain(denied, committed):
    return (frozenset(v for u,v in denied if u == STATION),
            frozenset(v for e in committed for v in e if v > 0))


def cut_charge(triples, banned):
    return sum(fee for a,b,c,fee in triples if sum(v not in banned for v in (a,b,c)) >= 2)


class Projection:
    """Memoize the exact integer tables by resource domain and row."""
    def __init__(self, graph, global_rows):
        self.graph = graph
        self.global_rows = tuple(global_rows)
        self.resources = lru_cache(maxsize=512)(self.resources)
        self.minimum = lru_cache(maxsize=512)(self.minimum)
        self.peak = lru_cache(maxsize=512)(self.peak)

    def replace_global_rows(self, rows):
        self.global_rows = tuple(rows)
        self.resources.cache_clear()
        self.peak.cache_clear()

    def resources(self, banned):
        s,h = self.graph['supply'],self.graph['population']
        S,H = (sum(v for i,v in enumerate(mass) if i not in banned) for mass in (s,h))
        roots = {}
        for n,d,a,b,c,net,rents,triples in self.global_rows:
            cap = net+sum(r for v,r in enumerate(rents) if v not in banned)+cut_charge(triples,banned)
            direction = n,d,a,b,c
            roots[direction] = min(cap,roots.get(direction,cap))
        return S,H,tuple((*key,cap) for key,cap in roots.items())

    def minimum(self, banned, mandatory, wage, rent):
        fees = [v-r for v,r in zip(wage.vertex(self.graph),rent,strict=True)]
        left,left_inf = minimum_site_cost(self.graph['supply'],fees,mandatory,banned)
        right,right_inf = minimum_site_cost(self.graph['population'],fees,mandatory,banned)
        extent = int(np.searchsorted(right,right_inf,side='left'))-1
        return left,right,left_inf,right_inf,extent

    def cutoff(self, node, wage, rent, triples):
        """Smallest integer residual allowing the inherited bound at its peak."""
        q,h = node.point
        banned,mandatory = site_domain(node.no,node.yes)
        left,right,li,ri,_ = self.minimum(banned,mandatory,wage,tuple(rent))
        if left[q] == li or right[h] == ri:
            return None
        slack = 0
        if wage.c:
            multiplier = max(wage.numerator*h,wage.denominator*q)
            slack = (-(-(node.upper*wage.numerator*wage.denominator)//multiplier))*wage.c
        return int(left[q])+int(right[h])+slack-cut_charge(triples,banned)

    def __call__(self, price_rows, denied, committed, parent, threshold):
        rows = tuple((Wage(**r['wage']),tuple(r['rent']),tuple(map(tuple,r['triples'])),r['residual'])
                     for r in price_rows)
        return self.peak(*site_domain(denied,committed),parent,threshold,rows)

    def peak(self, banned, mandatory, parent, threshold, rows):
        if mandatory & banned:
            return threshold, (0, 0)
        S,H,rooted = self.resources(banned)
        ceiling = min(parent,S*H)
        if ceiling <= threshold:
            return threshold, (0, 0)
        narrow_prepared, wide_prepared = [], []
        narrow_rooted, wide_rooted = [], []
        ceiling_wide = max(S,H,ceiling) >= 2**60
        for wage,rent,triples,residual in rows:
            left,right,left_inf,right_inf,extent = self.minimum(banned,mandatory,wage,rent)
            B = residual+cut_charge(triples,banned)
            limit = (abs(B)+left_inf+right_inf)*max(1,S*wage.denominator,H*wage.numerator)
            row_wide = ceiling_wide or limit >= 2**60 or wage.c*wage.numerator*wage.denominator >= 2**60
            (wide_prepared if row_wide else narrow_prepared).append((wage,left,right,left_inf,extent,B))
        for num,den,a,b,weight,cap in rooted:
            row_wide = (ceiling_wide or (abs(cap)+abs(a)*S+abs(b)*H)*max(1,num*H,den*S) >= 2**60
                        or num*den >= 2**60 or weight*num*den >= 2**60)
            (wide_rooted if row_wide else narrow_rooted).append((num,den,a,b,weight,cap))
        all_prepared = narrow_prepared + wide_prepared
        all_rooted = narrow_rooted + wide_rooted
        dtype = object if ceiling_wide else np.int64
        best, cell = threshold, (0, 0)
        for q in range(S, threshold//max(1, H), -1):
            if q*H <= best:
                break
            lo, hi = max(1, best//q+1), H
            for wage, left, right, left_inf, reach, B in all_prepared:
                if left[q] == left_inf:
                    hi = 0
                    break
                cut = int(np.searchsorted(right, B-int(left[q]), side='right')) - 1
                hi = min(hi, cut, reach)
            for num,den,a,b,weight,cap in all_rooted:
                net = cap-a*q
                if b > 0:
                    hi = min(hi, net//b)
                elif b < 0:
                    lo = max(lo, -((-net)//b))
                elif net < 0:
                    hi = 0
            if hi < lo:
                continue
            people = np.arange(lo, hi+1, dtype=dtype)
            value = np.minimum(q*people, ceiling)
            for wage, left, right, _, _, B in narrow_prepared:
                if wage.c:
                    num, den = wage.numerator, wage.denominator
                    clipped = B-int(left[q])-right[lo:hi+1].astype(dtype, copy=False)
                    multiplier = np.maximum(people*num, q*den)
                    np.minimum(value, multiplier*(clipped//wage.c)//(num*den), out=value)
            for num,den,a,b,weight,cap in narrow_rooted:
                if weight:
                    slack = cap-a*q-b*people
                    clip = np.maximum(num*people, den*q)*(slack//weight)//(num*den)
                    np.minimum(value, clip, out=value)
            if wide_prepared or wide_rooted:
                active = np.flatnonzero(value > best)
                if not active.size:
                    continue
                p_obj = people[active].astype(object)
                v_obj = value[active].astype(object)
                for wage, left, right, _, _, B in wide_prepared:
                    if wage.c:
                        num, den = wage.numerator, wage.denominator
                        r_slice = right[lo:hi+1][active].astype(object)
                        clipped = B-int(left[q])-r_slice
                        multiplier = np.maximum(p_obj*num, q*den)
                        np.minimum(v_obj, multiplier*(clipped//wage.c)//(num*den), out=v_obj)
                for num,den,a,b,weight,cap in wide_rooted:
                    if weight:
                        slack = cap-a*q-b*p_obj
                        clip = np.maximum(num*p_obj, den*q)*(slack//weight)//(num*den)
                        np.minimum(v_obj, clip, out=v_obj)
                k = int(np.argmax(v_obj))
                cand = int(v_obj[k])
                if cand > best:
                    best, cell = cand, (q, lo+int(active[k]))
                    if best == ceiling:
                        break
            else:
                j = int(np.argmax(value))
                if int(value[j]) > best:
                    best, cell = int(value[j]), (q, lo+j)
                    if best == ceiling:
                        break
        return best, cell


