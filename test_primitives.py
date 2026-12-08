"""Exact cache parity, cutoff witnesses, and bidirectional reliability."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import gcd
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from branching import Reliability
from audit import replay_price
from graph_model import NativeRangeError, grid_stock_limit, minimum_step, upper_view
from pricing import OriginalArcs, Wage, quote
from projection import Projection, STATION, site_domain
from strongroot.contact_src import _triple_cuts
from strongroot.resource_grid import Grid, lib
from tree import FleetDomain, Node
from verify_tree import Verifier, prove_minimal_step, roads

HERE = Path(__file__).resolve().parent


def subset_table(sizes, fees, required, banned):
    candidates = [i for i,s in enumerate(sizes) if s and i not in required|banned]
    forced = [i for i in required if sizes[i]]
    masses = [(sum(sizes[i] for i in (*forced,*subset)),sum(fees[i] for i in (*forced,*subset)))
              for size in range(len(candidates)+1) for subset in combinations(candidates,size)]
    inf = 1+2*sum(map(abs,fees))
    return [min((fee for occupied,fee in masses if occupied>=target),default=inf)
            for target in range(sum(sizes)+1)],inf


def direct_projection(g, rows, no, yes, ceiling, threshold, global_rows):
    banned = {v for _,v in no}
    forced = {v for _,v in yes}

    def charge(triples):
        return sum(fee for a,b,c,fee in triples if len({a,b,c}-banned)>=2)

    S,H = (sum(x for i,x in enumerate(g[k]) if i not in banned) for k in ('supply','population'))
    local = []
    for row in rows:
        w = Wage(**row['wage'])
        fee = [w.denominator*(w.a*q+w.b*h)-r for q,h,r in zip(g['supply'],g['population'],row['rent'])]
        left,li = subset_table(g['supply'],fee,forced,banned)
        right,ri = subset_table(g['population'],fee,forced,banned)
        local.append((w,left,right,li,ri,row['residual']+charge(row['triples'])))
    best,point = threshold,(0,0)
    for q in range(S,0,-1):
        for h in range(1,H+1):
            value = min(q*h,ceiling)
            for n,d,a,b,c,residual,rents,triples in global_rows:
                slack = residual+sum(r for i,r in enumerate(rents) if i not in banned)+charge(triples)-a*q-b*h
                if slack<0:
                    value=0
                elif c:
                    value=min(value,(slack//c)*max(n*h,d*q)//(n*d))
            for w,left,right,li,ri,total in local:
                slack=total-left[q]-right[h]
                if left[q]==li or right[h]==ri or slack<0:
                    value=0
                elif w.c:
                    n,d=w.numerator,w.denominator
                    value=min(value,slack*max(n*h,d*q)//(n*d*w.c))
            if value>best:
                best,point=value,(q,h)
    return best,point


class Primitives(unittest.TestCase):
    def test_projection_bit_identity(self):
        rng = random.Random(3407)
        table_checks = peak_checks = cutoff_checks = 0
        for scale in (1,10**18):
            g = dict(supply=[0,17,2,0,0,4,0,3],population=[0,0,0,13,4,0,9,0])
            root = [(n,d,a,b,c,cap,[0,4,3,7,1,2,2,5],[(1,2,3,10)])
                    for n,d,a,b,c,cap in [(1,1,2,1,0,56),(3,5,2,-1,4,67),(3,5,2,-1,4,66)]]
            projection = Projection(g,root)
            for i in range(60):
                deleted = rng.sample(range(1,8),i%3)
                must = rng.sample([v for v in range(1,8) if v not in deleted],i%4)
                no,yes = tuple((STATION,v) for v in deleted),tuple((STATION,v) for v in must)
                banned,forced = site_domain(no,yes)
                wage = Wage(rng.randrange(-4,5)*scale,rng.randrange(-4,5)*scale,i%3,2,3)
                rent = tuple([0,*[rng.randrange(30)*scale for _ in range(7)]])
                fee = [x-y for x,y in zip(wage.vertex(g),rent,strict=True)]
                left,right,li,ri,_ = projection.minimum(banned,forced,wage,rent)
                for key,actual,inf in [('supply',left,li),('population',right,ri)]:
                    expected,ref_inf = subset_table(g[key],fee,forced,banned)
                    self.assertEqual(inf,ref_inf)
                    self.assertTrue(np.array_equal(actual,expected))
                    self.assertIs(actual,projection.minimum(banned,forced,wage,rent)[key=='population'])
                    table_checks += 1
                taxes = ((1,2,3,5),(2,4,5,8))
                row = dict(wage=vars(wage),rent=rent,triples=taxes,residual=rng.randrange(-50,50)*scale)
                expected = direct_projection(g,[row],no,yes,333,12,root)
                self.assertEqual(projection([row],no,yes,333,12),expected)
                self.assertEqual(projection([row],(*no,(1,2)),yes,333,12),expected)
                peak_checks += 2
                bound,cell = projection((),no,yes,333,12)
                if bound<=12:
                    continue
                node = Node(no=no,yes=yes,upper=bound,point=cell)
                cut = projection.cutoff(node,wage,rent,taxes)
                if cut is not None:
                    row['residual'] = cut
                    self.assertEqual(projection([row],no,yes,bound,12)[0],bound)
                    cutoff_checks += 1
            self.assertGreater(projection.peak.cache_info().hits,0)
        return dict(integer_dp_arrays=table_checks,projection_pairs=peak_checks,peak_cutoffs=cutoff_checks)

    def test_cutoff(self):
        g = dict(supply=[0,8,0],population=[0,0,4],capacity=8,limit=3,service=[0,0,0],
                 travel=[[0,1,4],[4,0,1],[1,4,0]])
        w = Wage(1,1,2,2,1)
        checks = 0
        for domain,rent,best in [(OriginalArcs(g),[0,0,0],28),
                                 (FleetDomain(g,(),((1,2),),(1,2)),[0,33,0],-5)]:
            for offset in (-1,0,1):
                r = quote(domain,w,rent,seconds=.25,width=1,cutoff=best+offset)
                self.assertEqual(r['best'],best)
                if offset<=0:
                    self.assertTrue(r['cutoff_hit'])
                    self.assertNotIn('bound',r)
                    self.assertEqual(r['path'],[1,2])
                else:
                    self.assertTrue(r['exhausted'])
                    self.assertEqual(r['bound'],best)
                checks += 1
        # Route [1,2] starts at 1. A lower threshold on any other
        # departure must have no effect on the status of this route.
        d = OriginalArcs(g)
        self.assertTrue(quote(d,w,[0,0,0],seconds=.25,width=1,cutoff=[-10,28,-10])['cutoff_hit'])
        self.assertEqual(quote(d,w,[0,0,0],seconds=.25,width=1,cutoff=[-10,29,-10])['bound'],28)
        soft = quote(d,w,[0,0,0],seconds=.25,width=1,cutoff=[-10,29,-10])
        self.assertEqual(soft['first_caps'][1],28)
        return dict(native_signed_and_optional_tests=checks+2)

    def test_native_domains(self):
        for q,h in ((2**31,1),(2**32+1,1),(1,2**31),(1,2**32+1),(25_000_001,1)):
            with self.assertRaises(NativeRangeError):
                Grid(q,h,0)
            self.assertIsNone(lib.grid_new(q,h,0))
        self.assertEqual(grid_stock_limit(1),25_000_000)
        with self.assertRaises(NativeRangeError):
            grid_stock_limit(2**31)
        grid = Grid(25_000_000,1,24_999_998)
        self.assertEqual(grid.peak(),(25_000_000,25_000_000,1,2))
        with self.assertRaises(NativeRangeError):
            grid.apply((1,1,2**48,0,1,0))
        grid.apply((2**47+1,2**47+5,-2**47,0,1,0))
        self.assertEqual(grid.peak(),(25_000_000,25_000_000,1,2))
        grid = Grid(4,5,0)
        grid.apply((2,3,2,1,3,15))
        values = [(min(q*h,((15-2*q-h)//3)*max(2*h,3*q)//6),q,h)
                  for q in range(1,5) for h in range(1,6) if 15-2*q-h>=0]
        self.assertEqual(grid.peak()[0],max(values)[0])

        tiny = dict(supply=[0,2,0],population=[0,0,1],capacity=2,limit=0,service=[0,0,0],
                    travel=[[0,0,1],[1,0,0],[0,1,0]],vehicles=1)
        w,rent = Wage(1,1),[0,0,0]
        self.assertEqual(quote(OriginalArcs(tiny),w,rent,seconds=.2,width=1)['bound'],3)
        with self.assertRaisesRegex(NativeRangeError,'horizon'):
            quote(OriginalArcs(dict(tiny,limit=2**31)),w,rent,seconds=.2,width=1)
        with self.assertRaisesRegex(NativeRangeError,'score'):
            quote(OriginalArcs(tiny),Wage(2**61,1),rent,seconds=.2,width=1)
        audit = Verifier(json.dumps(tiny).encode())
        for horizon in (2**31-1,2**31,2**32+1):
            with self.assertRaises(AssertionError):
                replay_price(audit.g,dict(rents=rent,wage=vars(w),width=1),3,
                             roads=([[0]],horizon),required=(-1,-1))
        self.assertTrue(replay_price(audit.g,dict(rents=[0,11,0],wage=vars(w),width=1),-8,
                                    roads=roads(audit.g,(),((1,2),)),required=(1,2))['pass'])
        return dict(native_domain_tests=18)

    def test_minimum_step(self):
        rng = random.Random(414)
        tested = 0
        for _ in range(900):
            capacity = rng.randrange(2,90)
            stocks = tuple(rng.randint(1,capacity) for _ in range(rng.randrange(2,9)))
            if gcd(*stocks,capacity)!=1 or sum(stocks)==len(stocks):
                continue
            budget = rng.randrange(len(stocks),sum(stocks))
            for m in range(1,capacity+1):
                q = [(x+m-1)//m for x in (*stocks,capacity)]
                if sum(q[:-1])//gcd(*q) <= budget:
                    break
            self.assertEqual(minimum_step(stocks,capacity,budget),m)
            prove_minimal_step(stocks,capacity,budget,m)
            if m>1:
                with self.assertRaises((AssertionError,ValueError)):
                    prove_minimal_step(stocks,capacity,budget,1)
            tested += 1
        return dict(minimum_step_bruteforce_cases=tested)

    def test_inventory_tree_and_zero_fleet(self):
        obj = dict(supply=[0,2,3,0,0],population=[0,0,0,1,6_000_000],
                   capacity=3,limit=3,service=[0]*5,
                   travel=[[0,None,1,None,None],[None,0,None,None,None],
                           [None,None,0,1,None],[1,None,None,0,None],[None,None,None,None,0]],
                   vehicles=1)
        with TemporaryDirectory(dir=HERE/'bench') as path:
            graph,certificate,receipt = (Path(path)/n for n in ('graph.json','tree.json','replay.json'))

            def solve(k):
                graph.write_text(json.dumps(dict(obj,vehicles=k),indent=2)+'\n')
                subprocess.run([sys.executable,'-B',str(HERE/'tree.py'),str(graph),'--seconds','1',
                                '--output',str(certificate)],capture_output=True,check=True)
                subprocess.run([sys.executable,'-B','-S',str(HERE/'verify_tree.py'),str(graph),
                                str(certificate),'--receipt',str(receipt)],capture_output=True,check=True)
                return json.loads(certificate.read_bytes())

            zero = solve(0)
            self.assertEqual((zero['schema'],zero['L'],zero['U']),('strong-root-fleet-tree/v1','0','0'))
            packet = solve(1)
            self.assertEqual(packet['step'],2)
            self.assertEqual((Fraction(packet['L_E']),Fraction(packet['coarse']['L_E'])),(3,4))
            self.assertTrue(packet['optimal'])

            # Replay a coarse-only closure at 4 on the same input. The price
            # a=b=1 bounds occupied stock and population by 3 on the only route.
            coarse = packet['coarse']
            coarse['tree'] = dict(upper=2,rows=[],enumeration='')
            coarse['catalogue_leaves'] = 0
            coarse['root_upper'] = 2
            g,_,_,_,_ = upper_view(graph.read_bytes(),1)
            n = len(g['supply'])
            oracle = dict(kind='original-arc-ng-v1',metric='linear',positive_bound=sum(g['supply'])+sum(g['population']),
                          rounds=[],active_round=None)
            coarse['root_rows']['linear_rows'] = [dict(a=1,b=1,total=3,proof=dict(kind='price',
                                                     a=1,b=1,rent=[0]*n,B=3,oracle=oracle))]
            packet.update(U=coarse['U'],U_E=coarse['U_E'],optimal=False)
            outcome = Verifier(graph).check(packet)
            self.assertFalse(outcome['optimal'])
            self.assertEqual(outcome['coarse_L'],outcome['coarse_U'])
            self.assertLess(Fraction(outcome['L']),Fraction(outcome['U']))
            bad=deepcopy(packet)
            bad['optimal']=True
            with self.assertRaises(AssertionError):
                Verifier(graph).check(bad)
            bad=deepcopy(packet)
            bad['coarse_graph']=bad['coarse_graph'].replace('"travel":','"travel" :')
            bad['coarse']['graph_sha256']=sha256(bad['coarse_graph'].encode()).hexdigest()
            with self.assertRaises(AssertionError):
                Verifier(graph).check(bad)
        return dict(inventory_counterexamples=1,zero_fleet_tests=1,inventory_control_rejections=2)

    def test_sparse_subset_row_separation(self):
        support = [(sum(1<<v for v in sites),sites) for sites in ((1,2),(1,3),(2,3))]
        self.assertEqual(_triple_cuts(support,[.5]*3,set(),4),[(1,2,3)])
        return dict(subset_row_support_tests=1)

    def test_reliability(self):
        r = Reliability()
        a,b = (STATION,1),(1,2)
        self.assertEqual(r.rank(a,.5),r.rank(b,.5))
        for _ in range(r.observations_required):
            r.update(a,False,.25,1.)
        self.assertFalse(r.ready(a))
        for _ in range(r.observations_required):
            r.update(a,True,.25,1.)
        self.assertTrue(r.ready(a))
        self.assertAlmostEqual(r.rank(a,.25),1.1)
        return dict(reliability_tests=1)


if __name__=='__main__':
    results = {}
    for name in sorted(n for n in vars(Primitives) if n.startswith('test_')):
        results.update(getattr(Primitives(name),name)())
    results['ok'] = True
    (HERE/'primitives_verification.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results))
