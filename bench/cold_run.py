"""Run the registered cold arms serially and bind complete wall-clock packets."""
import argparse
from fractions import Fraction
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
from time import monotonic_ns, time_ns


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from certificate_json import dumps as dump_certificate, loads as load_certificate

THREADS = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','HIGHS_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bind_sources():
    paths = [p for p in ROOT.iterdir() if p.is_file() and (
        p.suffix in {'.py','.cpp','.hpp','.sh'} or p.name in {'price','audit_price'})]
    paths.extend(p for section in ('strongroot','primal_src','audit_src') for p in (ROOT/section).rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts)
    paths.append(HERE/'cold_run.py')
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def write(path, doc):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)


def run_case(registration, output, source):
    case, vehicles, marks, truth = (registration[k] for k in ('case','vehicles','marks','truth'))
    graph = HERE/'inputs'/registration['graph']
    if digest(graph)!=registration['sha256']:
        raise ValueError(f'{case}: input hash differs from registration')
    directory = output/case
    directory.mkdir()
    env = dict(os.environ,**dict.fromkeys(THREADS,'1'),PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',TMPDIR=str(output))
    seconds = marks[-1]
    command = [sys.executable,'-B',str(ROOT/'tree.py'),str(graph),'--vehicles',str(vehicles),
               '--seconds',str(seconds),'--output',str(directory/'current.json')]
    clock = dict(case=case,graph=registration['graph'],sha256=digest(graph),vehicles=vehicles,truth=truth,
                 slots=1,threads={t:env[t] for t in THREADS},cutoffs=marks,packets={},source=source)
    observed, progress = [], []
    print(f'{case} started, {seconds}s wall budget',flush=True)
    with (directory/'events.jsonl').open('w') as events, (directory/'stderr.log').open('w') as errors:
        start_wall,start = time_ns(),monotonic_ns()
        def elapsed():
            return max(time_ns()-start_wall,monotonic_ns()-start)/1e9
        process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors,start_new_session=True,env=env)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout,selectors.EVENT_READ)
                buffered = b''
                while (remaining := seconds-elapsed()) > 0:
                    if not selector.select(min(.2,remaining)):
                        continue
                    block = os.read(process.stdout.fileno(),524288)
                    if not block:
                        break
                    buffered += block
                    *lines,buffered = buffered.split(b'\n')
                    for raw in lines:
                        received = elapsed()
                        if received>seconds:
                            break
                        try:
                            data = load_certificate(raw)
                        except json.JSONDecodeError:
                            data = dict(event='diagnostic',text=raw.decode('utf-8','replace'))
                        if data['event']=='certificate':
                            packet = data.pop('packet')
                            if (type(data['root_ready']) is not bool or type(data['root_handoff']) is not bool
                                    or data['root_ready'] is not packet['root_ready']
                                    or (data['root_handoff'] and not data['root_ready'])):
                                raise ValueError(f'{case}: inconsistent root handoff event')
                            encoded = (dump_certificate(packet)+'\n').encode()
                            name = sha256(encoded).hexdigest()+'.json'
                            save = directory/name
                            if not save.exists():
                                save.write_bytes(encoded)
                            data['file'] = name
                            observed.append(dict(file=name,observed_seconds=received,L=data['L'],U=data['U'],
                                                 root_ready=data['root_ready'],root_handoff=data['root_handoff']))
                        if data['event'] in ('root','frontier','finish'):
                            progress.append(data)
                        data['observed_seconds'] = received
                        events.write(json.dumps(data)+'\n')
                    events.flush()
        finally:
            if process.poll() is None and elapsed()>=seconds:
                os.killpg(process.pid,signal.SIGTERM)
            try:
                returncode = process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                returncode = process.wait()
        stop_wall,stop_mono = time_ns(),monotonic_ns()
    for mark in marks:
        packets = [q for q in observed if q['observed_seconds']<=mark]
        if packets:
            clock['packets'][str(mark)] = packets[-1]
    for tag in ('root','finish'):
        found = [d for d in progress if d['event']==tag]
        if found:
            clock[tag] = found[-1]
    if progress:
        clock['frontier'] = progress[-1]
    handoffs = [q for q in observed if q['root_handoff']]
    ready = next((q for q in observed if q['root_ready']),None)
    if len(handoffs)==1 and handoffs[0]==ready:
        clock['handoff'] = ready
    clock.update(returncode=returncode,received=len(observed),start_wall_ns=start_wall,start_mono_ns=start,
                 stop_wall_ns=stop_wall,stop_mono_ns=stop_mono,elapsed_seconds=elapsed())
    write(directory/'clock.json',clock)
    if returncode not in (0,-signal.SIGTERM) or set(clock['packets'])!=set(map(str,marks)) or 'handoff' not in clock:
        raise RuntimeError(f'{case}: missing packet or solver failure (return code {returncode})')
    if truth:
        last = clock['packets'][str(seconds)]
        if not Fraction(last['L']) <= Fraction(truth) <= Fraction(last['U']):
            raise ArithmeticError(f'{case}: interval excludes the known optimum')
    final = clock['packets'][str(seconds)]
    print(f"{case} stopped after {clock['elapsed_seconds']:.2f}s at [{final['L']}, {final['U']}]",flush=True)
    return clock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='cold')
    args = parser.parse_args()
    output = HERE/args.out
    if output.parent != HERE or output == HERE:
        raise ValueError('cold output must be a direct child of bench')
    output.mkdir()
    cases = json.loads((HERE/'cases.json').read_bytes())
    with (HERE/'cold.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source = bind_sources()
        clocks = []
        for case in cases:
            if bind_sources()!=source:
                raise RuntimeError('release source changed during the cold run')
            clocks.append(run_case(case,output,source))
            write(output/'clocks.json',clocks)


if __name__=='__main__':
    main()
