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
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from branching import Reliability
from audit import replay_price
from audit_src.flow import FlowReplay
from audit_src.native import supports as audit_native_supports
from audit_src.pricing import PriceReplay
from certificate_json import dumps as dump_certificate, loads as load_certificate
from graph_model import NativeRangeError, decode_graph, grid_stock_limit, minimum_step, upper_view
from master import RestrictedMaster
from pricing import OriginalArcs, TableWork, Wage, quote
from projection import Projection, STATION, site_domain
from strongroot.contact_src import Contact, _triple_cuts
from strongroot.resource_grid import Grid, lib
from tree import FleetDomain, Node, Search, physical_paths
from verify_tree import Verifier, physical_routes, prove_minimal_step, roads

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
                    value=min(value,(slack//w.c)*max(n*h,d*q)//(n*d))
            if value>best:
                best,point=value,(q,h)
    return best,point


def small_graph():
    return dict(supply=[0, 1, 0], population=[0, 0, 1], service=[0]*3, capacity=1,
                limit=3, travel=[[0, 1, None], [None, 0, 1], [1, None, 0]])


def cg_graph():
    return dict(supply=[0,8,0,1,0],population=[0,0,4,0,1],service=[0]*5,capacity=8,limit=3,
                travel=[[int(i!=j) for j in range(5)] for i in range(5)],vehicles=1)


def tree_packet(checker, tree, upper):
    return dict(schema='strong-root-fleet-tree/v1', graph_sha256=checker.g.digest,
                vehicles=checker.g.K, root_upper=tree['upper'], first_root_upper=tree['upper'],
                root_ready=True, root_rows=dict(linear_rows=[], rows=[]), L='0', U=str(upper),
                L_E='0', U_E=str(upper), optimal=upper == 0, witness=[], tree=tree,
                catalogue_leaves=0, terminal_leaves=0)


def solve_and_replay(raw, path, *, seconds='1'):
    graph, cert, receipt = (path/name for name in ('graph.json', 'tree.json', 'replay.json'))
    graph.write_bytes(raw)
    limit = max(10, int(float(seconds)) + 15)
    run = subprocess.run([sys.executable, '-B', str(HERE/'tree.py'), str(graph), '--seconds', seconds,
                          '--output', str(cert)], capture_output=True, check=True, timeout=limit)
    subprocess.run([sys.executable, '-B', '-S', str(HERE/'verify_tree.py'), str(graph), str(cert),
                    '--receipt', str(receipt)], capture_output=True, check=True, timeout=limit)
    events = [load_certificate(line) for line in run.stdout.splitlines() if line.startswith(b'{')]
    return load_certificate(cert.read_bytes()), [e for e in events if e['event'] == 'certificate']


class Primitives(unittest.TestCase):
    def test_child_residual_is_exact(self):
        raw = json.dumps(small_graph()).encode()
        checker = Verifier(raw, pricing_timeout=2)
        residual = 9_007_199_254_740_996
        wage = dict(a=residual-1, b=0, c=1, numerator=1, denominator=1)
        row = dict(wage=wage, rent=[0]*3, triples=[], residual=residual,
                   calls=[dict(B=residual, first=[0, residual, 0], width=0)])
        no = Node(upper=0)
        yes = Node(upper=0, rows=[row])
        tree = Node(upper=1, split=((STATION,1), no, yes)).proof()
        packet = tree_packet(checker, tree, 0)
        self.assertEqual(checker.exact_leaf('catalogue', (), ((STATION,1),)), 1)
        # In binary64 the residual and wage a round to the same value.
        row['residual'] = float(residual)
        self.assertEqual(row['residual']-wage['a'], 0)
        with self.assertRaisesRegex(AssertionError, 'residual must be an integer'):
            checker.check(load_certificate(dump_certificate(packet)))
        row['residual'] = residual
        with self.assertRaises(AssertionError):
            checker.check(load_certificate(dump_certificate(packet)))
        tree['split'][2]['upper'] = 1
        packet.update(U='1', U_E='1', optimal=False)
        self.assertEqual(checker.check(load_certificate(dump_certificate(packet)))['U'], '1')
        with TemporaryDirectory() as path:
            graph, cert, receipt = (Path(path)/name for name in ('graph.json','cert.json','receipt.json'))
            graph.write_bytes(raw)
            cert.write_text(dump_certificate(packet))
            subprocess.run([sys.executable,'-B','-S',str(HERE/'verify_tree.py'),str(graph),str(cert),
                            '--pricing-timeout','2','--receipt',str(receipt)],
                           capture_output=True, check=True, timeout=10)
            self.assertEqual(json.loads(receipt.read_bytes())['verified'][0]['priced_rows'],1)
        for target, field, bad in ((row, 'residual', True), (row['calls'][0], 'width', False),
                                   (row['calls'][0], 'B', float(residual)),
                                   (packet, 'root_upper', True), (packet, 'catalogue_leaves', False),
                                   (packet, 'optimal', 0), (packet, 'U', 1.0)):
            with self.subTest(field=field):
                saved = target[field]
                target[field] = bad
                with self.assertRaises(AssertionError):
                    checker.check(load_certificate(dump_certificate(packet)))
                target[field] = saved
        return dict(exact_residual_replay_tests=11)

    def test_strict_graph_json(self):
        raw = json.dumps(small_graph())
        invalid = [raw[:-1]+', "capacity": 1}', raw[:-1]+', "extra": {"a": 1, "a": 2}}']
        invalid += [raw.replace('"capacity": 1', f'"capacity": {x}') for x in
                    ('true', 'NaN', 'Infinity', '-Infinity')]
        invalid += [raw.replace('"service": [0, 0, 0]', '"service": [0, false, 0]'),
                    raw.replace('"travel": [[0, 1, null]', '"travel": [[0, true, null]'),
                    raw[:-1]+', "start": false}', raw[:-1]+', "vehicles": true}',
                    raw[:-1]+', "vehicles": 1.0}']
        obj = small_graph()
        invalid.extend(json.dumps(dict(obj, **{key: '010'}))
                       for key in ('supply','population','service','travel'))
        invalid.append(json.dumps(dict(obj, travel=['010', *obj['travel'][1:]])))
        for data in invalid:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    decode_graph(data.encode(),1)
                with self.assertRaises(ValueError):
                    Verifier(data.encode(),1)
        graph, *_ = decode_graph(raw.replace('"capacity": 1','"capacity": 1.0').encode())
        self.assertEqual(graph['capacity'],1)
        return dict(strict_graph_json_rejections=len(invalid)*2)

    def test_time_units_with_missing_arcs(self):
        obj = dict(supply=[0, 2, 0, 0], population=[0, 0, 1, 0], service=[0, 1, 2, 0],
                   capacity=2, limit=3000, travel=[[0, 600, None, None], [None, 0, 1000, None],
                                                   [1300, None, 0, None], [None, None, None, 0]])
        expected_routes = {(1,2)}
        baseline = None
        with TemporaryDirectory() as path:
            for factor in (Fraction(1), Fraction(60), Fraction(1,3)):
                with self.subTest(factor=factor):
                    def scale(value):
                        if value is None:
                            return None
                        result = value*factor
                        return int(result) if result.denominator == 1 else str(result)

                    scaled = dict(obj, limit=scale(obj['limit']), service=list(map(scale,obj['service'])),
                                  travel=[list(map(scale,row)) for row in obj['travel']])
                    raw = json.dumps(scaled).encode()
                    graph, _, (_, clock_unit), _ = decode_graph(raw)
                    checker = Verifier(raw)
                    self.assertEqual(clock_unit, factor)
                    self.assertEqual(checker.raw.time_unit, factor)
                    self.assertIsNone(checker.raw.step[0][2])
                    self.assertEqual(graph['travel'][0][2], graph['limit']+1)
                    self.assertEqual(graph['limit'], checker.g.time)
                    domain = OriginalArcs(graph)
                    if baseline is None:
                        baseline = domain.cost, domain.limit
                    self.assertEqual((domain.cost, domain.limit), baseline)
                    paths, complete = physical_paths(domain, 32)
                    self.assertTrue(complete)
                    self.assertEqual(set(paths), expected_routes)
                    self.assertEqual({p for p, _ in physical_routes(checker.g, (), ())}, expected_routes)
                    self.assertTrue(Contact(graph).native_clock)
                    self.assertTrue(audit_native_supports(checker.network, [0, 1, 1, 0], [0]*4, [0]*4, 2))
                    self.assertEqual(quote(domain,Wage(1,1),[0]*4,seconds=.25,width=1)['bound'],2)
                    packet, events = solve_and_replay(raw, Path(path))
                    self.assertEqual((packet['L'], packet['U'], packet['optimal']), ('2', '2', True))
                    self.assertEqual([e['root_handoff'] for e in events], [False, True, False])
                    self.assertEqual([e['root_ready'] for e in events], [False, True, True])
                    self.assertTrue(all(e['root_ready'] is e['packet']['root_ready'] for e in events))
        return dict(clock_scale_replays=3)

    def test_over_limit_arc_keeps_clock_unit(self):
        obj = small_graph()
        baseline, _, (_, clock), _ = decode_graph(json.dumps(obj).encode())
        obj['travel'][0][2] = '3.00000000000000000001'
        raw = json.dumps(obj).encode()
        graph, _, (_, changed_clock), _ = decode_graph(raw)
        checker = Verifier(raw)
        self.assertEqual((graph, changed_clock), (baseline, clock))
        self.assertEqual((checker.raw.limit, checker.raw.time_unit), (3, clock))
        domain = OriginalArcs(graph)
        self.assertEqual((domain.cost, domain.limit), roads(checker.g, (), ()))
        self.assertEqual(quote(domain,Wage(1,1),[0]*3,seconds=.25,width=0)['bound'],2)
        return dict(over_limit_arc_replays=1)

    def test_redundant_capacity_inventory(self):
        obj = dict(supply=[0, 1, 25_000_001, 0], population=[0, 0, 0, 1], service=[0]*4,
                   capacity=10**20, limit=4, travel=[[0,1,1,None], [None,0,1,1],
                                                   [None,None,0,1], [1,None,None,0]])
        raw = json.dumps(obj).encode()
        start = monotonic()
        coarse, unit, _, _, view = upper_view(raw,1)
        self.assertLess(monotonic()-start, 1)
        self.assertEqual(view.original['capacity'],25_000_002)
        self.assertEqual(view.step,2)
        self.assertEqual((unit, coarse['capacity']), (2, 12_500_001))
        self.assertEqual(Verifier(raw).raw.original_capacity,10**20)
        self.assertEqual(Verifier(raw).raw.capacity,view.original['capacity'])
        # A redundant capacity with a different prime factor cannot refine the stock lattice.
        even = json.dumps(dict(obj,supply=[0,2,4,0],capacity=10**20+1)).encode()
        ordinary, unit, *_ = decode_graph(even)
        self.assertEqual((unit,ordinary['capacity']), (2,3))
        self.assertEqual(Verifier(even).raw.stock_unit,unit)
        with TemporaryDirectory() as path:
            packet, _ = solve_and_replay(raw,Path(path))
        self.assertEqual(packet['schema'],'hpdp-inventory-tree/v1')
        self.assertEqual((packet['step'],packet['L'],packet['U']), (2,'25000002','25000002'))
        return dict(redundant_capacity_replays=1)

    def test_deep_tree_round_trip(self):
        n, depth = 38, 1250
        travel = [[0 if u == v else None for v in range(n)] for u in range(n)]
        raw = json.dumps(dict(supply=[0]*n, population=[0]*n, capacity=0,
                              service=[0]*n, limit=0, travel=travel, vehicles=0)).encode()
        checker = Verifier(raw)
        root = node = Node()
        labels = [(u,v) for u in range(n) for v in range(n) if u != v]
        for label in labels[:depth]:
            left, right = Node(), Node()
            node.split = label,left,right
            node = left
        packet = tree_packet(checker,root.proof(),0)
        encoded = dump_certificate(packet)
        self.assertEqual(checker.check(load_certificate(encoded))['nodes'],2*depth+1)
        nested = '['*6500+'0'+']'*6500
        self.assertEqual(dump_certificate(load_certificate(nested)),nested)
        for bad in ('{"a":1,"a":1}', '{"a":1,}', '[0,]', 'NaN', '[[]] true', '[1e999]', '[-1e999]'):
            with self.assertRaises(ValueError):
                load_certificate(bad)
        with TemporaryDirectory() as path:
            graph, cert, receipt = (Path(path)/name for name in ('graph.json','cert.json','receipt.json'))
            graph.write_bytes(raw)
            cert.write_text(encoded)
            subprocess.run([sys.executable,'-B','-S',str(HERE/'verify_tree.py'),str(graph),str(cert),
                            '--receipt',str(receipt)], capture_output=True, check=True, timeout=10)
            self.assertEqual(json.loads(receipt.read_bytes())['verified'][0]['nodes'],2*depth+1)
        return dict(deep_tree_nodes=2*depth+1)

    def test_long_original_arc_witness(self):
        n, fork = 1053, 1050
        travel = [[None]*n for _ in range(n)]
        for i in range(n):
            travel[i][i] = 0
        for i in range(fork):
            travel[i][i+1] = 0 if i == 1 else 1
        for end in (n-2,n-1):
            travel[fork][end] = travel[end][0] = 1
        graph = dict(supply=[0,1]+[0]*(n-2),population=[0]*(n-2)+[1,1],
                     service=[0]*n,travel=travel,limit=n,capacity=1)
        raw = json.dumps(graph).encode()
        with TemporaryDirectory() as path:
            packet, _ = solve_and_replay(raw,Path(path),seconds='12')
        self.assertEqual((packet['L'],packet['U'],packet['optimal']),('1/2','1/2',True))
        self.assertEqual(len(packet['witness'][0]['nodes']),1051)
        self.assertTrue(packet['root_rows']['linear_rows'])
        paths = [(*range(1,fork+1),end) for end in (n-2,n-1)]
        neighbors = [[],[2],*[[] for _ in range(n-2)]]
        rounds = [{'bound':2,'lambda':[0]*n,'neighborhoods':neighbors}]
        for clock in (0,1):
            travel[1][2] = clock
            network = Verifier(json.dumps(graph).encode()).network
            linear = PriceReplay(network,1,1,[0]*n,dict(kind='original-arc-ng-v1',
                                       positive_bound=3,rounds=rounds,active_round=0))
            self.assertIsNone(linear.prepare(1))
            flow = FlowReplay(network,(1,1,0,0,1),[0]*n,
                              dict(bound_kind='station-sum',directions=[0],neighborhoods=[neighbors]))
            for replay,threshold in ((linear,2),(flow,1)):
                self.assertEqual(list(replay.cover(threshold)),paths)
                self.assertEqual(replay.states,n-1)
        return dict(long_witness_stations=1051, iterative_arc_replays=4)

    def test_batch_replay_validates_each_packet(self):
        graph = small_graph()
        for field in ('supply','population','service'):
            graph[field].append(0)
        for row in graph['travel']:
            row.append(None)
        graph['travel'].append([None,None,None,0])
        raw = json.dumps(graph).encode()
        checker = Verifier(raw)
        trips = [[1,2,3,1]]
        oracle = dict(kind='original-arc-ng-v1',positive_bound=2,rounds=[],active_round=None)
        flow = dict(row=[1,1,0,0,1],pi=[0]*4,B=1,total=2,triples=trips,
                    oracle=dict(kind='original-arc-contact-v1',bound_kind='station-sum',directions=[0]))
        row = dict(wage=vars(Wage(1,1)),rent=[0]*4,triples=trips,residual=3,
                   calls=[dict(B=3,width=0,first=[0,3,0,0])])
        left, right = Node(upper=0), Node(upper=1,rows=[row,row])
        packet = tree_packet(checker,Node(upper=1,split=((STATION,1),left,right)).proof(),1)
        packet['root_rows'] = dict(
            linear_rows=[dict(a=1,b=1,total=2,proof=dict(kind='price',a=1,b=1,B=2,rent=[0]*4,oracle=oracle))],
            rows=[flow])
        with patch('verify_tree.replay_price',wraps=replay_price) as native:
            self.assertEqual(checker.check(packet)['priced_rows'],2)
            self.assertEqual(checker.check(packet)['priced_rows'],2)
            self.assertEqual(native.call_count,1)
        without_child_rows = deepcopy(packet)
        without_child_rows['tree']['split'][2]['rows'].clear()
        self.assertEqual(checker.check(without_child_rows)['priced_rows'],0)
        changes = [
            (('witness',), {}),
            (('witness',), ''),
            (('root_rows','rows'), []),
            (('root_rows','rows'), {}),
            (('root_rows','linear_rows'), {}),
            (('tree','split',2,'rows'), {}),
            (('root_rows','linear_rows',0,'proof','oracle','kind'), 'unknown'),
            (('root_rows','linear_rows',0,'proof','oracle','rounds'), {}),
            (('root_rows','rows',0,'oracle','directions'), [False]),
            (('root_rows','rows',0,'triples'), {}),
        ]
        child = ('tree','split',2,'rows',0)
        changes += [(child+key, value) for key,value in (
            (('rent',),[0,False,0,0]), (('wage','a'), True), (('triples',),{}),
            (('calls',),{}), (('calls',0,'first',0),False))]
        for fields,value in changes:
            with self.subTest(fields=fields):
                bad = load_certificate(dump_certificate(packet))
                target = bad
                for field in fields[:-1]:
                    target = target[field]
                target[fields[-1]] = value
                for verifier in (checker,Verifier(raw)):
                    with self.assertRaises((AssertionError,ValueError)):
                        verifier.check(bad)
        return dict(batch_replay_rejections=2*len(changes))

    def test_release_clock_and_source_binding(self):
        with patch.object(sys,'path',[str(HERE/'bench'),*sys.path]):
            import cold_run
            import verify_release
        with TemporaryDirectory() as path:
            directory = Path(path)
            event = dict(file='certificate.json',observed_seconds=Fraction(1,4),L='0',U='1',root_ready=True,root_handoff=True)
            case = dict(case='clock',graph='graph.json',vehicles=1,sha256='input',marks=[1],truth=None)
            clock = dict(case,slots=1,threads=dict.fromkeys(cold_run.THREADS,'1'),cutoffs=[1],returncode=0,
                         received=1,handoff=event,packets={'1':event},
                         start_wall_ns=1_000_000_000,stop_wall_ns=1_500_000_000,
                         start_mono_ns=2_000_000_000,stop_mono_ns=2_500_000_000,
                         elapsed_seconds=Fraction(1,2))
            log = directory/'events.jsonl'
            line = json.dumps(dict(event='certificate',**dict(event,observed_seconds=0.25)))
            log.write_text(line)
            self.assertEqual(verify_release.audit_clock(directory,clock,case),1)
            for value in ('2, "observed_seconds": 0.25','NaN','Infinity','1e999'):
                log.write_text(line.replace('0.25',value))
                with self.assertRaises(ValueError):
                    verify_release.audit_clock(directory,clock,case)
                clock_json = directory/'clock.json'
                clock_json.write_text(json.dumps(dict(event,observed_seconds=0.25)).replace('0.25',value))
                with self.assertRaises(ValueError):
                    verify_release.read(clock_json)
            for value in ('false','1.0000000000000000001','0.75'):
                log.write_text(line.replace('0.25',value))
                with self.assertRaises(AssertionError):
                    verify_release.audit_clock(directory,clock,case)
            log.write_text(line)
            for bad_clock in (
                dict(clock,elapsed_seconds=Fraction(-12)),
                dict(clock,elapsed_seconds=False),
                dict(clock,stop_mono_ns=clock['start_mono_ns']+100_000_000,stop_wall_ns=clock['start_wall_ns']+100_000_000),
                dict(clock,stop_mono_ns=clock['start_mono_ns']-1),
            ):
                with self.assertRaises(AssertionError):
                    verify_release.audit_clock(directory,bad_clock,case)
            self.assertEqual(cold_run.bind_sources()['bench/cold_run.py'],cold_run.digest(HERE/'bench/cold_run.py'))
            bench = directory/'bench'
            bench.mkdir()
            script = bench/'cold_run.py'
            script.write_text('# original clock recorder\n')
            with patch.object(cold_run,'ROOT',directory), patch.object(cold_run,'HERE',bench):
                clocks = [dict(source=cold_run.bind_sources())]
                verify_release.check_source_binding(clocks)
                script.write_text('# modified clock recorder\n')
                with self.assertRaisesRegex(AssertionError,'does not bind'):
                    verify_release.check_source_binding(clocks)
        return dict(release_clock_rejections=15, cold_source_mutations_rejected=1)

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

    def test_projection_child_integer_order(self):
        graph = cg_graph()
        checker = Verifier(json.dumps(graph).encode())
        projection = Projection(graph,())
        no = ((STATION,3),(STATION,4))
        for scale in (1,10**18):
            wage = Wage(0,0,3*scale,2,3)
            rent = [0]*5
            for residual,bound in ((8*scale,8),(5*scale,4),(-1,0)):
                row = dict(wage=vars(wage),rent=rent,triples=(),residual=residual)
                checked = ((0,0,wage.c,2,3),tuple(rent),(),residual)
                self.assertEqual(projection([row],no,(),32,0)[0],bound)
                self.assertTrue(checker.close_resource([checked],no,(),bound,()))
                if bound:
                    self.assertFalse(checker.close_resource([checked],no,(),bound-1,()))
            node = Node(no=no,upper=5,point=(8,4))
            self.assertEqual(projection.cutoff(node,wage,rent,()),6*scale)
        return dict(child_rounding_replays=6)

    def test_wide_root_projection(self):
        obj = dict(small_graph(),travel=[[0,None,None],[None,0,None],[None,None,0]])
        raw = json.dumps(obj).encode()
        graph = decode_graph(raw)[0]
        checker = Verifier(raw)
        for p,d,weight in ((2**40+1,2**40-1,1),(2**16+1,2**16-1,2**63)):
            proof = dict(row=[p,d,0,0,weight],pi=[0]*3,B=0,
                         oracle=dict(kind='original-arc-contact-v1',bound_kind='station-sum',directions=[0]))
            rows = checker.root_rows(dict(linear_rows=[],rows=[proof]))
            self.assertTrue(checker.close_resource((),(),(),0,rows))
            self.assertEqual(Projection(graph,rows)((),(),(),1,0),(0,(0,0)))
        return dict(wide_root_projections=2)

    def test_working_set_switches_cached_branch_and_caps_pins(self):
        graph = cg_graph()
        search = Search(graph,1,1,'',monotonic()+5)
        wage = Wage(1,1)
        search.pool.add([(1,),(3,),(1,2),(3,4)])
        master = RestrictedMaster(graph,wage,search.pool)
        master.MAX_COLS, master.KEEP_COLS = 3, 1
        search.masters[wage] = master
        denied, open_node = Node(no=((STATION,1),)), Node()
        cached = search.lp(denied,wage,())
        search.lp(open_node,wage,())
        self.assertIs(search.lp(denied,wage,()),cached)
        pid = search.pool.ids[1,2]
        self.assertNotIn(pid,master.pool_to_lp)
        self.assertEqual(master.include([pid],(denied.no,denied.yes)),1)
        self.assertEqual(master.branch,(denied.no,denied.yes))
        self.assertIn(master.pool_to_lp[pid],master.disabled)
        fresh = RestrictedMaster(graph,wage,search.pool)
        fresh.MAX_COLS = 3
        self.assertEqual(fresh.include(range(4)),3)
        self.assertEqual(fresh.include(range(4)),0)
        self.assertEqual(len(fresh.pinned),len(fresh.lp_to_pool))
        self.assertEqual(len(fresh.lp_to_pool),fresh.MAX_COLS)
        fresh.pinned.add(3)
        with self.assertRaisesRegex(ValueError,'pinned routes exceed'):
            fresh.include(range(4))
        return dict(working_set_boundary_replays=3)

    def test_working_set_child_reopt(self):
        graph = cg_graph()
        search = Search(graph,1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        wage,cuts = Wage(1,1),((1,2,3),)
        search.active = lambda _: [(wage,cuts)]
        search.pool.add([(1,2),(3,),(1,)])
        node = Node(no=((STATION,3),(STATION,4)),yes=((1,2),),upper=32)
        with patch.object(RestrictedMaster,'MAX_COLS',2), patch.object(RestrictedMaster,'KEEP_COLS',1):
            before = search.lp(node,wage,cuts)
            master = search.masters[wage]
            self.assertGreater(before.artificial,0)
            self.assertNotIn(0,master.pool_to_lp)
            old_size,version = len(search.pool.paths),master.working_version
            search.bound_child(node)
            after = search.lp(node,wage,cuts)
            self.assertEqual((search.reintroduced_columns,search.cg_rounds),(1,1))
            self.assertEqual(len(search.pool.paths),old_size)
            self.assertGreater(master.working_version,version)
            self.assertEqual(after.artificial,0)
            self.assertAlmostEqual(after.value,12)
            self.assertFalse(master.pinned)
            self.assertIs(search.lp(node,wage,cuts),after)
            # Compaction while including a blocked route preserves the active
            # cut, branch requirements and the still-pinned feasible route.
            master.pinned.add(0)
            self.assertEqual(master.include([1]),1)
            self.assertIn(master.pool_to_lp[1],master.disabled)
            self.assertEqual(master.required,{1,2})
            self.assertEqual(master.active_cuts,{master.cut_ids[cuts[0]]})
            self.assertIn(0,master.pool_to_lp)
            self.assertLessEqual(len(master.lp_to_pool),master.MAX_COLS)
            self.assertIsNot(search.lp(node,wage,cuts),after)
        return dict(child_in_pool_reopts=1)

    def test_pool_cutoff_stops_integral_child_reopts(self):
        graph = cg_graph()
        search = Search(graph,1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        wage = Wage(1,1)
        search.active = lambda _: [(wage,())]
        search.pool.add([(1,2),(3,),(1,)])
        node = Node(no=((STATION,3),(STATION,4),(2,1)),upper=32)
        with patch.object(RestrictedMaster,'MAX_COLS',2), patch.object(RestrictedMaster,'KEEP_COLS',1):
            fit = search.lp(node,wage,())
            self.assertEqual(fit.artificial,0)
            self.assertNotIn(search.pool.ids[1,2],search.masters[wage].pool_to_lp)
            search.bound_child(node)
        self.assertEqual((node.upper,search.pool_skips),(32,1))
        self.assertEqual((search.cg_rounds,search.reintroduced_columns,len(search.child_rates)),(0,0,0))
        return dict(integral_pool_cutoff_stops=1)

    def test_pool_cutoff_repairs_fractional_child(self):
        graph = dict(cg_graph(),vehicles=2)
        search = Search(graph,1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        wage = Wage(1,1)
        search.active = lambda _: [(wage,())]
        search.pool.add([(3,2),(2,1),(2,3),(4,1),(1,3),(1,4),(3,4)])
        node = Node(no=((0,4),),upper=45)
        with patch.object(RestrictedMaster,'MAX_COLS',6), patch.object(RestrictedMaster,'KEEP_COLS',3):
            search.above(node)
            fit = search.lp(node,wage,())
            self.assertEqual([x for _,x in fit.support],[.5,.5,.5])
            limit = search.project.cutoff(node,wage,fit.rents,())
            *_,skip,ids = search.pool_prices(node,search.masters[wage],fit,(),None,2,limit)
            self.assertTrue(skip and ids)
            search.bound_child(node)
            self.assertEqual((fit.value,search.lp(node,wage,()).value,search.cg_rounds),(10,14,1))
        return dict(fractional_pool_cutoff_repairs=1)

    def test_flat_child_reopt_prices_last_fit(self):
        graph = cg_graph()
        wage = Wage(1,1)
        # With an unchanged LP objective, the new rents can still separate
        # the peak. A failed final price should not start another reopt.
        for paths,cap,before,after in (
                ([(2,),(4,),(1,)],2,45,32),
                ([(4,2),(3,),(4,3),(3,4),(3,1),(1,3)],4,36,36)):
            search = Search(graph,1,1,'',monotonic()+6)
            self.addCleanup(search.worker.close)
            search.CG_BATCH = 1
            search.active = lambda _: [(wage,())]
            search.pool.add(paths)
            node = Node(no=((0,4),),upper=before)
            with patch.object(RestrictedMaster,'MAX_COLS',cap), patch.object(RestrictedMaster,'KEEP_COLS',1), \
                    patch.object(search,'row',wraps=search.row) as price, patch.object(search,'emit'):
                search.bound_child(node)
            fits = [args[3] for args,_ in price.call_args_list]
            self.assertEqual(len(fits),2)
            self.assertEqual(fits[0].value,fits[1].value)
            self.assertEqual((search.cg_rounds,len(search.child_rates),node.upper),(1,1,after))
            self.assertEqual(bool(node.rows),after<before)
        return dict(flat_reopt_prices_checked=2)

    def test_child_prices_after_reopt_budget(self):
        graph = cg_graph()
        search = Search(graph,1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        wage = Wage(1,1)
        search.active = lambda _: [(wage,())]
        search.CG_REOPTS = 0
        search.pool.add([(2,3),(1,2),(4,),(2,),(3,4),(4,2)])
        node = Node(no=((0,4),),upper=45)
        with patch.object(RestrictedMaster,'MAX_COLS',4), patch.object(RestrictedMaster,'KEEP_COLS',3), \
                patch.object(search,'emit'):
            search.above(node)
            fit = search.lp(node,wage,())
            limit = search.project.cutoff(node,wage,fit.rents,())
            *_,skip,ids = search.pool_prices(node,search.masters[wage],fit,(),None,1,limit)
            self.assertFalse(skip)
            self.assertTrue(ids)
            search.bound_child(node)
        self.assertEqual((search.cg_rounds,len(search.child_rates),node.upper),(0,1,32))
        return dict(final_price_with_omitted_columns=1)

    def test_unretained_incomplete_price_stops_reopts(self):
        search = Search(dict(cg_graph(),vehicles=2),1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        wage = Wage(1,1)
        search.active = lambda _: [(wage,())]
        node = Node(no=((4,3),),upper=45)

        def incomplete(*_):
            search.pool.add([(3,2)])
            return dict(B=14,first=[0,14,14,14,14],width=0,exact=False),5,None

        with patch.object(search,'call',side_effect=incomplete) as price:
            search.bound_child(node)
        self.assertEqual((price.call_count,search.cg_rounds,len(node.rows),node.upper),(1,0,0,45))

        search.pool.add([(2,1),(2,3),(4,1),(1,3),(1,4),(3,4)])
        other = Node(no=((0,4),),upper=45)
        with patch.object(RestrictedMaster,'MAX_COLS',6), patch.object(RestrictedMaster,'KEEP_COLS',3), \
                patch.object(search,'emit'):
            fit = search.lp(other,wage,())
            self.assertEqual([x for _,x in fit.support],[.5,.5,.5])
            search.bound_child(other)
            self.assertEqual((search.pool_skips,search.cg_rounds,other.upper),(1,0,45))
            ready = Node(no=((STATION,3),(STATION,4),(0,1),(0,2)),upper=45)
            search.bound_child(ready)
            self.assertEqual((ready.upper,len(ready.rows)),(0,1))
            search.bound_child(other)
            self.assertEqual((search.cg_rounds,search.lp(other,wage,()).value),(1,14))
        return dict(unretained_incomplete_price_stops=1)

    def test_native_cutoff_child_reopt(self):
        graph = cg_graph()
        search = Search(graph,1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        wage = Wage(1,1)
        search.active = lambda _: [(wage,())]
        node = Node(no=((STATION,3),(STATION,4),(2,1)),upper=32)
        self.assertEqual(search.lp(node,wage,()).value,0)
        with patch.object(search,'emit'):
            search.bound_child(node)
        master = search.masters[wage]
        self.assertEqual((search.returned_columns,search.cutoff_reopts,search.cg_rounds),(1,1,1))
        self.assertIn(search.pool.ids[1,2],master.pool_to_lp)
        self.assertAlmostEqual(search.lp(node,wage,()).value,12)
        self.assertFalse(master.pinned)
        return dict(child_cutoff_reopts=1)

    def test_full_price_child_reopt(self):
        travel = [[0,1,1,2,2,2],[1,0,2,4,1,1],[2,1,0,1,4,1],
                  [2,1,1,0,1,1],[4,2,2,4,0,1],[4,1,4,1,1,0]]
        raw = json.dumps(dict(supply=[0,1,5,3,0,0],population=[0,0,0,0,1,3],
                              service=[0]*6,capacity=9,limit=3,travel=travel)).encode()
        graph,unit,(people_unit,_),digest = decode_graph(raw)
        control = Search(graph,unit,people_unit,digest,monotonic()+8)
        self.addCleanup(control.worker.close)
        control.CG_REOPTS = 0
        first_pass = Node(upper=36,no=((1,2),))
        with patch.object(control,'emit'):
            control.bound_child(first_pass)
        self.assertEqual((first_pass.upper,control.cg_rounds),(3,0))
        search = Search(graph,unit,people_unit,digest,monotonic()+8)
        self.addCleanup(search.worker.close)
        node = Node(upper=36,no=((1,2),))
        with patch.object(search,'emit'), patch.object(search,'above',wraps=search.above) as project:
            search.bound_child(node)
        rows = [args[1] for args,_ in project.call_args_list if len(args)>1]
        self.assertGreaterEqual(len(rows),2)
        self.assertEqual(search.cg_rounds,1)
        self.assertEqual(search.cutoff_reopts,0)
        self.assertEqual(node.upper,0)
        checker = Verifier(raw)
        checker.root_rows(dict(linear_rows=[],rows=[]))
        first = checker.validate_row(rows[0],node.no,node.yes)
        self.assertEqual(Projection(graph,())([rows[0]],node.no,node.yes,36,0)[0],3)
        self.assertTrue(checker.close_resource([first],node.no,node.yes,3,()))
        checked = [checker.validate_row(row,node.no,node.yes) for row in node.rows]
        self.assertTrue(checker.close_resource(checked,node.no,node.yes,0,()))
        self.assertEqual(checker.exact_leaf('catalogue',node.no,node.yes),0)
        return dict(full_price_reopt_bound_drop=3)

    def test_child_pricing_wall_budget(self):
        n, span = 600, .13
        graph = dict(supply=[0,1]+[0]*(n-2),population=[0,0,1]+[0]*(n-3),service=[0]*n,
                     limit=3,capacity=1,vehicles=1,
                     travel=[[0 if i==j else 1 if (i<12)==(j<12) else 4 for j in range(n)] for i in range(n)])
        search = Search(graph,1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        domain, wage, rent = FleetDomain(graph,(),()), Wage(1,1), [0]*n
        with patch.object(search,'emit'):
            start = monotonic()
            search.call(domain,wage,rent,(),(),None,start+span)
            self.assertLess(monotonic()-start,span+.07)
        start = monotonic()
        answer = quote(domain,wage,rent,seconds=span,width=0,worker=search.worker)
        self.assertLess(monotonic()-start,span+.07)
        if answer['table_complete']:
            self.assertEqual(answer['bound'],2)
        else:
            self.assertFalse(answer['exhausted'])

        clock = [0.]
        small = FleetDomain(cg_graph(),(),())
        self.assertEqual(quote(small,wage,[0]*5,seconds=.25,width=0,worker=search.worker)['bound'],12)
        layout = TableWork.layout

        def late_layout(work,width,deadline=None):
            clock[0] = .09
            return layout(work,width,deadline=deadline)

        with patch('tree.monotonic',side_effect=lambda:clock[0]), patch.object(TableWork,'layout',late_layout):
            with patch('tree.quote') as dispatch:
                self.assertEqual(search.call(small,wage,[0]*5,(),(),None,span),(None,None,None))
                dispatch.assert_not_called()

        class SlowRow(list):
            def __iter__(self):
                clock[0] = elapsed
                return super().__iter__()

        small.cost[-1] = SlowRow(small.cost[-1])
        for elapsed in (.08,.14):
            clock[0] = 0.
            worker = SimpleNamespace(quote=lambda *_: b'{"table_complete":false}')
            with patch('pricing.time.monotonic',side_effect=lambda:clock[0]), patch.object(
                    worker,'quote',wraps=worker.quote) as dispatch:
                quote(small,wage,[0]*5,seconds=span,width=0,worker=worker)
                self.assertEqual(dispatch.call_count,int(elapsed<span))
                if dispatch.called:
                    packet, seconds = dispatch.call_args.args
                    self.assertAlmostEqual(seconds,.05)
                    self.assertEqual(int(packet.split()[5]),45)
        n = 1053
        travel = [[None]*n for _ in range(n)]
        for i in range(n):
            travel[i][i] = 0
        for i in range(n-1):
            travel[i][i+1] = 1
        travel[n-1][0] = travel[2][0] = 1
        big_raw = json.dumps(dict(supply=[0,1]+[0]*(n-2),population=[0,0,1]+[0]*(n-3),
                                  service=[0]*n,travel=travel,limit=10,capacity=1,vehicles=1)).encode()
        big_g = decode_graph(big_raw,1)[0]
        big_search = Search(big_g,1,1,'',monotonic()+4)
        self.addCleanup(big_search.worker.close)
        big_search.emit = lambda *_,**__: None
        big_domain = FleetDomain(big_g,(),())
        t0 = monotonic()
        big_search.call(big_domain,wage,[0]*n,(),(),None,t0+span)
        self.assertLess(monotonic()-t0,span+.03)
        return dict(child_pricing_budget_checks=7)

    def test_adaptive_width_replay(self):
        graph = cg_graph()
        checker = Verifier(json.dumps(graph).encode(),pricing_timeout=2)
        search = Search(graph,1,1,'',monotonic()+6)
        self.addCleanup(search.worker.close)
        wage,rent = Wage(1,1),[0]*5
        no = ((STATION,3),(STATION,4))
        domain = FleetDomain(graph,no,())
        widths = []

        def timeout_once(*args,**options):
            widths.append(options['width'])
            if len(widths)==1:
                options['seconds'] = 0
            return quote(*args,**options)

        with patch.object(search,'emit'), patch('tree.quote',side_effect=timeout_once):
            proof,best,pid = search.call(domain,wage,rent,(),(),None,search.end)
        self.assertEqual(widths,[5,4])
        self.assertEqual(search.partial,1)
        self.assertFalse(search.unavailable)
        self.assertEqual((proof['width'],best,pid),(4,12,None))
        row = dict(wage=vars(wage),rent=rent,triples=[],residual=max(proof['first']),calls=[proof])
        self.assertEqual(checker.validate_row(row,no,())[-1],12)

        # The same domain has 24 cells at widths 1..5 and 16 at width 0.
        with patch.object(search,'emit'), patch('tree.PRICE_TABLE_LIMIT',20):
            proof,best,pid = search.call(domain,wage,rent,(),(),None,search.end)
        self.assertEqual((proof['width'],best,pid),(0,12,None))
        row = dict(row,residual=max(proof['first']),calls=[proof])
        self.assertEqual(checker.validate_row(row,no,())[-1],12)
        return dict(adaptive_width_replays=2)

    def test_local_point_feedback(self):
        graph = dict(supply=[0,2,2,1,3,0],population=[0,0,0,0,0,4],service=[0]*6,capacity=8,limit=3,
                     travel=[[int(i!=j) for j in range(6)] for i in range(6)],vehicles=1)
        search = Search(graph,1,1,'',monotonic()+2)
        node = Node(no=((1,2),),upper=12)
        search.above(node)
        self.assertEqual(node.point,(8,2))
        for residual,point in ((6,(6,2)),(4,(4,3)),(3,(4,3))):
            row = dict(wage=vars(Wage(1,0)),rent=[0]*6,triples=(),residual=residual)
            search.above(node,row)
            self.assertEqual((node.upper,node.point),(12,point))
        self.assertEqual(len(node.rows),2)

        grid = SimpleNamespace(floor=lambda _:None,peak=lambda:(31,8,4,3))
        field = SimpleNamespace(grid=grid,lines={(1,1,1,0,0,3):dict(proof=dict(rent=[0]*6))})
        work = SimpleNamespace(field=field)
        search.root.split = ((1,2),node,Node(yes=((1,2),),upper=32))
        self.assertEqual(search.apply_global_cuts(work),(True,3))
        self.assertEqual((node.upper,node.point),(12,(4,3)))
        self.assertNotEqual(node.projection_version,search.global_version)
        with patch.object(search,'active',return_value=[]):
            search.bound_child(node)
        self.assertEqual((node.upper,node.point),(12,(3,4)))
        self.assertEqual(node.projection_version,search.global_version)
        return dict(local_point_updates=3)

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
        with TemporaryDirectory() as path:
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
        case = Primitives(name)
        try:
            results.update(getattr(case,name)())
        finally:
            case.doCleanups()
    results['ok'] = True
    (HERE/'primitives_verification.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results))
