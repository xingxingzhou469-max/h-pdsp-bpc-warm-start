"""Independently replay all selected cold certificates and bind their clocks."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys
from time import monotonic

from cold_run import HERE, ROOT, THREADS, bind_sources, digest, write

sys.path.insert(0, str(ROOT))
from certificate_json import dumps as dump_certificate, loads as decode_json
from verify_tree import GRID_POINTS, INT_MAX, Verifier


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f'duplicate JSON field {key!r}')
        data[key] = value
    return data


def _invalid_constant(value):
    raise ValueError(f'invalid JSON numeric constant {value!r}')


def _exact_finite_float(text):
    if not isfinite(float(text)):
        raise ValueError(f'non-finite JSON number {text!r}')
    return F(text)


def decode_exact_json(raw):
    return json.loads(raw, parse_float=_exact_finite_float, parse_constant=_invalid_constant,
                      object_pairs_hook=_unique_keys)


def exact_seconds(value):
    assert type(value) in (int, F), f'invalid timestamp: {value!r}'
    result = F(value)
    assert result >= 0, f'negative timestamp: {value!r}'
    return result


def read(path):
    return decode_exact_json(path.read_bytes())


def check_packet(checker, directory, info, cache):
    name = info['file']
    assert re.fullmatch(r'[0-9a-f]{64}\.json',name)
    blob = (directory/name).read_bytes()
    assert sha256(blob).hexdigest()+'.json'==name
    if name not in cache:
        cache[name] = checker.check(decode_json(blob))
    replay = cache[name]
    assert (replay['L'],replay['U'])==(info['L'],info['U'])
    assert replay['root_ready'] is info['root_ready']
    return dict(file=name,sha256=name[:-5],observed_seconds=float(exact_seconds(info['observed_seconds'])),**replay)


def replace_value(text, key, replacement):
    match = re.search(r'"'+re.escape(key)+r'"\s*:\s*',text)
    assert match is not None
    start = match.end()
    _,end = json.JSONDecoder().raw_decode(text,start)
    return text[:start]+replacement+text[end:]


def negative_controls(graph, k, packet):
    rejected = []
    encoded = dump_certificate(packet)

    def reject(name, change):
        bad = decode_json(encoded)
        change(bad)
        try:
            Verifier(graph,k).check(bad)
        except (AssertionError, ValueError, KeyError, TypeError) as error:
            candidate = (dump_certificate(bad)+'\n').encode()
            rejected.append(dict(check=name,sha256=sha256(candidate).hexdigest(),error=type(error).__name__,
                                 detail=str(error)))
        else:
            raise ArithmeticError(f'accepted corrupted packet: {name}')

    def coarse_change(doc, key, replacement):
        text = replace_value(doc['coarse_graph'],key,replacement)
        doc['coarse_graph'] = text
        doc['coarse']['graph_sha256'] = sha256(text.encode()).hexdigest()

    reject('original graph SHA',lambda p:p.update(graph_sha256='0'*64))
    reject('reported upper bound',lambda p:p.update(U=str(F(p['U'])+1)))
    reject('original optimality flag',lambda p:p.update(optimal=not p['optimal']))
    reject('non-boolean optimality flag',lambda p:p.update(optimal=int(p['optimal'])))
    if packet['witness']:
        reject('negative witness action',lambda p:p['witness'][0]['amounts'].__setitem__(0,'-1'))
    if packet['schema']=='hpdp-inventory-tree/v1':
        reject('inventory rounding step',lambda p:p.update(step=p['step']+1))
        reject('original inventory unit',lambda p:p.update(original_unit=str(F(p['original_unit'])+1)))
        reject('coarse inventory unit',lambda p:p.update(coarse_unit=str(F(p['coarse_unit'])+1)))
        reject('fleet size',lambda p:p.update(vehicles=k+1))
        reject('coarse fleet size',lambda p:p['coarse'].update(vehicles=k+1))
        reject('coarse graph SHA',lambda p:p['coarse'].update(graph_sha256='0'*64))
        coarse = decode_json(packet['coarse_graph'])
        supply = coarse['supply'].copy()
        j = next(i for i,v in enumerate(supply) if F(v)>0)
        supply[j] = str(F(supply[j])+1)
        reject('rounded supplier stock',lambda p:coarse_change(p,'supply',json.dumps(supply)))
        reject('rounded vehicle capacity',lambda p:coarse_change(p,'capacity',json.dumps(str(F(coarse['capacity'])+1))))
        reject('original clock bytes',lambda p:coarse_change(p,'limit',json.dumps(str(F(coarse['limit'])+1))))
        reject('coarse optimality flag',lambda p:p['coarse'].update(optimal=not p['coarse']['optimal']))
    else:
        reject('fleet size',lambda p:p.update(vehicles=k+1))
        if packet['tree']['enumeration']:
            reject('exact leaf objective',lambda p:p['tree'].update(upper=p['tree']['upper']-1))
        if 'split' in packet['tree']:
            reject('split label',lambda p:p['tree']['split'].__setitem__(0,[0,0]))
        for i,row in enumerate(packet['root_rows']['rows']):
            if row.get('triples'):
                reject('negative three-site charge',lambda p:p['root_rows']['rows'][i]['triples'][0].__setitem__(3,-1))
                break
    return rejected


def audit_clock(directory, clock, case):
    assert clock['case']==case['case'] and clock['graph']==case['graph']
    assert clock['vehicles']==case['vehicles'] and clock['sha256']==case['sha256']
    assert clock['cutoffs']==case['marks'] and clock['truth']==case['truth']
    assert clock['slots']==1 and clock['threads']==dict.fromkeys(THREADS,'1')
    assert clock['returncode'] in (0,-15)
    for key in ('start_wall_ns','stop_wall_ns','start_mono_ns','stop_mono_ns'):
        assert type(clock[key]) is int and clock[key] >= 0
    assert clock['stop_mono_ns'] >= clock['start_mono_ns']
    assert clock['stop_wall_ns'] >= clock['start_wall_ns']
    span = F(max(clock['stop_wall_ns']-clock['start_wall_ns'],
                 clock['stop_mono_ns']-clock['start_mono_ns']), 10**9)
    elapsed_sec = exact_seconds(clock['elapsed_seconds'])
    slack = F(1, 10**6)
    assert span - slack <= elapsed_sec
    events = directory/'events.jsonl'
    observed = []
    last_t, lo, hi = F(0), F(0), None
    ready = False
    for row in map(decode_exact_json,events.read_bytes().splitlines()):
        seen = exact_seconds(row['observed_seconds'])
        assert last_t<=seen<=case['marks'][-1] and seen<=span+slack
        last_t=seen
        if row['event']!='certificate':
            continue
        lower,upper=F(row['L']),F(row['U'])
        assert lo<=lower<=upper and (hi is None or upper<=hi)
        lo,hi=lower,upper
        assert type(row['root_ready']) is bool and type(row['root_handoff']) is bool
        assert not ready or row['root_ready']
        assert row['root_handoff'] is (row['root_ready'] and not ready)
        ready = row['root_ready']
        observed.append({k:row[k] for k in ('file','observed_seconds','L','U','root_ready','root_handoff')})
    assert len(observed)==clock['received']
    assert [p for p in observed if p['root_handoff']]==[clock['handoff']]
    assert {str(s):[p for p in observed if exact_seconds(p['observed_seconds'])<=s][-1] for s in case['marks']}==clock['packets']
    return len(observed)


def check_case(output, case, clock):
    start = monotonic()
    directory = output/case['case']
    graph = HERE/'inputs'/case['graph']
    assert digest(graph)==case['sha256']
    assert read(directory/'clock.json') == clock
    observed = audit_clock(directory,clock,case)
    cache = {}
    checker = Verifier(graph,case['vehicles'])
    handoff = check_packet(checker,directory,clock['handoff'],cache)
    assert handoff['root_ready'] and handoff['U']==handoff['root_U']==handoff['first_root_U']
    assert handoff['nodes']==1
    checkpoints = {}
    for s in case['marks']:
        mark = str(s)
        pkt_info = clock['packets'][mark]
        q = checkpoints[mark] = check_packet(checker,directory,pkt_info,cache)
        lo,hi = F(q['L']),F(q['U'])
        obs = exact_seconds(pkt_info['observed_seconds'])
        assert lo<=hi and obs<=s
        if q['root_ready']:
            assert F(q['root_U'])<=F(handoff['root_U']) and F(q['first_root_U'])==F(handoff['root_U'])
            assert hi<=F(handoff['U'])
        else:
            assert obs<exact_seconds(clock['handoff']['observed_seconds'])
        if case['truth'] is not None:
            assert lo<=F(case['truth'])<=hi
    final = checkpoints[str(case['marks'][-1])]
    is_inventory = final.get('mode')=='inventory'
    stock, people = checker.raw.stock, checker.raw.people
    expected_inventory = checker.K > 0 and (max(stock,people) > INT_MAX or stock*people > GRID_POINTS)
    assert is_inventory == expected_inventory
    mutants = negative_controls(graph,case['vehicles'],decode_json((directory/final['file']).read_bytes()))
    print(case['case'],f"{len(checkpoints)} checkpoints, {len(cache)} unique packet(s), {len(mutants)} rejections",
          f"[{final['L']}, {final['U']}]",flush=True)
    return dict(case=case['case'],group=case['group'],graph_sha256=case['sha256'],vehicles=case['vehicles'],
                truth=case['truth'],checkpoints=checkpoints,handoff=handoff,
                independent_packets=len(cache),observed_packets=observed,mutations_rejected=mutants,
                elapsed_seconds=float(exact_seconds(clock['elapsed_seconds'])),replay_seconds=monotonic()-start,
                clock_sha256=digest(directory/'clock.json'),events_sha256=digest(directory/'events.jsonl'),
                final_stats=json.loads(json.dumps(clock.get('finish',clock.get('frontier')),default=float)))


def check_source_binding(clocks):
    cold = clocks[0]['source']
    current = bind_sources()
    assert all(c['source']==cold for c in clocks)

    def solver_only(files):
        independent = {'audit.py','audit_price','audit_price.cpp','verify_tree.py','test_primitives.py'}
        return {k:v for k,v in files.items() if k not in independent and not k.startswith('audit_src/')}

    assert solver_only(cold)==solver_only(current), 'cold run does not bind the current solver sources'
    return cold,current


def main():
    if not __debug__ or not sys.flags.no_site:
        raise RuntimeError('invoke the release checker with python3 -B -S')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='cold')
    args=parser.parse_args()
    output=HERE/args.run
    clocks=read(output/'clocks.json')
    registry=read(HERE/'cases.json')
    assert [c['case'] for c in registry]==[c['case'] for c in clocks]
    cold_sources, sources = check_source_binding(clocks)
    for clock in clocks:
        assert clock['start_wall_ns']<=clock['stop_wall_ns'] and clock['start_mono_ns']<=clock['stop_mono_ns']
    overlap=sum(a['stop_wall_ns']>b['start_wall_ns'] or a['stop_mono_ns']>b['start_mono_ns']
                for a,b in zip(clocks,clocks[1:]))
    assert overlap==0
    start = monotonic()
    checked=[]
    for case,clock in zip(registry,clocks,strict=True):
        checked.append(check_case(output,case,clock))
        write(output/'verified_cases.json',checked)
    primitives=ROOT/'primitives_verification.json'
    primitive_receipt = read(primitives)
    assert primitive_receipt['ok']
    receipt=dict(technical_verification=True,
                 registered_checkpoints=sum(len(r['checkpoints']) for r in checked),
                 inventory_cases=sum(r['handoff'].get('mode')=='inventory' for r in checked),
                 independent_packets=sum(c['independent_packets'] for c in checked),
                 mutation_rejections=sum(len(c['mutations_rejected']) for c in checked),
                 L_gt_U=0,clock_overlap=overlap,primitives=primitive_receipt,
                 primitive_receipt_sha256=digest(primitives),sources=sources,cold_sources=cold_sources,
                 bench_sources={p.name:digest(p) for p in (HERE/'cold_run.py',Path(__file__),HERE/'cases.json')},
                 sum_solve_seconds=sum(c['elapsed_seconds'] for c in checked),
                 verify_wall_seconds=monotonic()-start,cases=checked)
    write(ROOT/'release_verification.json',receipt)
    print(f"Verified {len(checked)} cases and {receipt['registered_checkpoints']} registered checkpoints",flush=True)


if __name__=='__main__':
    main()
