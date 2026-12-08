"""Independently replay all selected cold certificates and bind their clocks."""

from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import monotonic

from cold_run import HERE, ROOT, THREADS, bind_sources, digest, write

sys.path.insert(0, str(ROOT))
from verify_tree import Verifier


def read(path):
    return json.loads(path.read_bytes())


def check_packet(checker, directory, info, cache):
    name = info['file']
    assert re.fullmatch(r'[0-9a-f]{64}\.json',name)
    blob = (directory/name).read_bytes()
    assert sha256(blob).hexdigest()+'.json'==name
    if name not in cache:
        cache[name] = checker.check(json.loads(blob))
    replay = cache[name]
    assert (replay['L'],replay['U'])==(info['L'],info['U'])
    return dict(file=name,sha256=name[:-5],observed_seconds=info['observed_seconds'],**replay)


def replace_value(text, key, replacement):
    match = re.search(r'"'+re.escape(key)+r'"\s*:\s*',text)
    assert match is not None
    start = match.end()
    _,end = json.JSONDecoder().raw_decode(text,start)
    return text[:start]+replacement+text[end:]


def negative_controls(graph, k, packet):
    rejected = []

    def reject(name, change):
        bad = deepcopy(packet)
        change(bad)
        try:
            Verifier(graph,k).check(bad)
        except (AssertionError, ValueError, KeyError, TypeError) as error:
            candidate = (json.dumps(bad,separators=(',',':'))+'\n').encode()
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
    if packet['witness']:
        reject('negative witness action',lambda p:p['witness'][0]['amounts'].__setitem__(0,'-1'))
    if packet['schema']=='hpdp-inventory-tree/v1':
        reject('inventory rounding step',lambda p:p.update(step=p['step']+1))
        reject('original inventory unit',lambda p:p.update(original_unit=str(F(p['original_unit'])+1)))
        reject('coarse inventory unit',lambda p:p.update(coarse_unit=str(F(p['coarse_unit'])+1)))
        reject('fleet size',lambda p:p.update(vehicles=k+1))
        reject('coarse fleet size',lambda p:p['coarse'].update(vehicles=k+1))
        reject('coarse graph SHA',lambda p:p['coarse'].update(graph_sha256='0'*64))
        coarse = json.loads(packet['coarse_graph'])
        supply = coarse['supply'].copy()
        j = next(i for i,v in enumerate(supply) if F(v)>0)
        supply[j] = str(F(supply[j])+1)
        reject('rounded supplier stock',lambda p:coarse_change(p,'supply',json.dumps(supply)))
        reject('rounded vehicle capacity',lambda p:coarse_change(p,'capacity',json.dumps(str(F(coarse['capacity'])+1))))
        reject('original clock bytes',lambda p:coarse_change(p,'limit',str(coarse['limit']+1)))
        reject('original optimality flag',lambda p:p.update(optimal=not p['optimal']))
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
    events = directory/'events.jsonl'
    observed = []
    last_t, lo, hi = 0., F(0), None
    for row in map(json.loads,events.read_bytes().splitlines()):
        seen = row['observed_seconds']
        assert last_t<=seen<=case['marks'][-1]
        last_t=seen
        if row['event']!='certificate':
            continue
        lower,upper=F(row['L']),F(row['U'])
        assert lo<=lower<=upper and (hi is None or upper<=hi)
        lo,hi=lower,upper
        observed.append({k:row[k] for k in ('file','observed_seconds','L','U','root_ready')})
    assert len(observed)==clock['received']
    assert next(p for p in observed if p['root_ready'])==clock['handoff']
    assert {str(s):[p for p in observed if p['observed_seconds']<=s][-1] for s in case['marks']}==clock['packets']
    return len(observed)


def check_case(output, case, clock, joint, old):
    start = monotonic()
    directory = output/case['case']
    graph = HERE/'inputs'/case['graph']
    assert digest(graph)==case['sha256']
    observed = audit_clock(directory,clock,case)
    cache = {}
    checker = Verifier(graph,case['vehicles'])
    handoff = check_packet(checker,directory,clock['handoff'],cache)
    assert handoff['root_ready'] and handoff['U']==handoff['root_U']==handoff['first_root_U']
    assert handoff['nodes']==1
    checkpoints, comparisons = {}, {}
    for s in case['marks']:
        mark = str(s)
        q = checkpoints[mark] = check_packet(checker,directory,clock['packets'][mark],cache)
        lo,hi = F(q['L']),F(q['U'])
        assert lo<=hi and q['observed_seconds']<=s
        if q['root_ready']:
            assert F(q['root_U'])<=F(handoff['root_U']) and F(q['first_root_U'])==F(handoff['root_U'])
            assert hi<=F(handoff['U'])
        else:
            assert q['observed_seconds']<handoff['observed_seconds']
        if case['truth'] is not None:
            assert lo<=F(case['truth'])<=hi
        if joint:
            assert case['sha256']==joint['graph_sha256']==old['input_sha256']
            assert case['vehicles']==joint['vehicles']==old['vehicles']
            base, frozen=joint['checkpoints'][mark],old['checkpoints'][mark]
            assert F(base['L'])<=hi and lo<=F(base['U'])
            assert F(frozen['L'])<=hi and lo<=F(frozen['U'])
            comparisons[mark] = dict(joint={k:base[k] for k in ('L','U','sha256')},frozen=frozen,
                                     L_delta=str(lo-F(base['L'])),U_delta=str(hi-F(base['U'])),
                                     dominates_joint=lo>=F(base['L']) and hi<=F(base['U']))
    final = checkpoints[str(case['marks'][-1])]
    is_inventory = final.get('mode')=='inventory'
    assert is_inventory==(case['case'] in ('hfb-a4','latet-2209'))
    mutants = negative_controls(graph,case['vehicles'],read(directory/final['file']))
    print(case['case'],f"{len(checkpoints)} checkpoints, {len(cache)} unique packet(s), {len(mutants)} rejections",
          f"[{final['L']}, {final['U']}]",flush=True)
    return dict(case=case['case'],group=case['group'],graph_sha256=case['sha256'],vehicles=case['vehicles'],
                truth=case['truth'],checkpoints=checkpoints,handoff=handoff,comparison=comparisons,
                independent_packets=len(cache),observed_packets=observed,mutations_rejected=mutants,
                elapsed_seconds=clock['elapsed_seconds'],replay_seconds=monotonic()-start,
                clock_sha256=digest(directory/'clock.json'),events_sha256=digest(directory/'events.jsonl'),
                final_stats=clock.get('finish',clock.get('frontier')))


def check_source_binding(clocks):
    cold = clocks[0]['source']
    current = bind_sources()
    assert all(c['source']==cold for c in clocks)

    def solver_only(files):
        independent = {'audit.py','audit_price','audit_price.cpp','verify_tree.py','test_primitives.py'}
        return {k:v for k,v in files.items() if k not in independent and not k.startswith('audit_src/')}

    measured, packaged = solver_only(cold), solver_only(current)
    grid_source = 'strongroot/resource_grid.cpp'
    if measured[grid_source]!=packaged[grid_source]:
        evidence = read(HERE/'grid_warning_fix.json')
        binary = 'strongroot/resource_grid_kernel.so'
        assert measured[grid_source]==evidence['cold_source_sha256']
        assert packaged[grid_source]==evidence['clean_source_sha256']
        assert measured[binary]==packaged[binary]==evidence['original_binary_sha256']==evidence['rebuilt_binary_sha256']
        measured[grid_source]=packaged[grid_source]
    assert measured==packaged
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
    baseline=HERE/'baseline_joint.json'
    frozen=HERE/'baseline_frozen.json'
    joint={r['case']:r for r in read(baseline)['cases']}
    prior=read(frozen)
    start = monotonic()
    checked=[]
    for case,clock in zip(registry,clocks,strict=True):
        name=case['case']
        checked.append(check_case(output,case,clock,joint.get(name),prior['cases'].get(name)))
        write(output/'verified_cases.json',checked)
    pair=[r for r in checked if r['group']=='pair']
    failures=[dict(case=row['case'],second=int(s),L_delta=p['L_delta'],U_delta=p['U_delta'])
              for row in pair for s,p in row['comparison'].items() if not p['dominates_joint']]
    primitives=ROOT/'primitives_verification.json'
    assert read(primitives)['ok']
    receipt=dict(technical_verification=True,strict_no_regression=not failures,release_ready=not failures,
                 regression_cases=len(pair),regression_checkpoints=sum(len(r['checkpoints']) for r in pair),
                 regression_handoffs=len(pair),inventory_cases=len(checked)-len(pair),
                 independent_packets=sum(c['independent_packets'] for c in checked),
                 mutation_rejections=sum(len(c['mutations_rejected']) for c in checked),
                 L_gt_U=0,clock_overlap=overlap,regressions=failures,primitives=read(primitives),
                 primitive_receipt_sha256=digest(primitives),baseline_joint_sha256=digest(baseline),
                 baseline_frozen_sha256=digest(frozen),frozen_commit=prior['commit'],sources=sources,cold_sources=cold_sources,
                 bench_sources={p.name:digest(p) for p in (HERE/'cold_run.py',Path(__file__),HERE/'cases.json')},
                 sum_solve_seconds=sum(c['elapsed_seconds'] for c in checked),
                 verify_wall_seconds=monotonic()-start,cases=checked)
    write(ROOT/'release_verification.json',receipt)
    print(f"Verified {len(checked)} cases and {receipt['regression_checkpoints']} registered paired checkpoints",flush=True)


if __name__=='__main__':
    main()
