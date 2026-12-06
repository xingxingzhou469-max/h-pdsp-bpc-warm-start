"""Cold, single-threaded, certificate-producing exact fleet search."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
from time import monotonic

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","HIGHS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

from model import load, witness
from physical import Physical

def solve(original,seconds,publish,log,vehicles=None):
    start=monotonic()
    end=float('inf') if seconds is None else start+seconds
    g,unit,_,digest=load(original,vehicles)
    raw_k=json.loads(Path(original).read_bytes()).get('vehicles',1) if vehicles is None else vehicles
    S,H,K=sum(g['supply']),sum(g['population']),g['vehicles']
    lower=0
    upper=S*H if K else 0
    best_routes=[]
    certificate={'kind':'stock'}
    last=(-1,-1)
    last_post=-1e8
    def post(force=False):
        nonlocal last,last_post
        if lower>upper:raise ArithmeticError("inconsistent candidate interval")
        if (lower,upper)==last:return
        now=monotonic()
        if not force and now-last_post<.7:return
        scale=unit/(H or 1)
        doc=dict(graph_sha256=digest,vehicles=raw_k,L=str(lower*scale),U=str(upper*scale),
                 witness=best_routes,proof=certificate)
        publish(doc)
        last=(lower,upper);last_post=now
    def incumbent(paths):
        nonlocal lower,best_routes
        e,wr=witness(g,paths)
        if e>lower:lower,best_routes=e,wr
    post(True)
    if not upper:return
    physical=Physical(g)
    def complete_physical():
        nonlocal upper,certificate
        if physical.best>lower:incumbent(physical.fleet)
        if physical.complete:
            upper=physical.best
            certificate={'kind':'physical','target':upper}
            post(True)
            return True
        return False
    physical.advance(300)
    if complete_physical():return
    if monotonic()>=end:return
    native_ok=(len(g['supply'])<=128 and g['limit']<2**18 and
               max(S,H)<2**24 and S*H<=25_000_000 and
               64*S*H*(g['limit']+len(g['supply'])+2)<2**57)
    if not native_ok:
        from primal import Primal
        constructor=Primal(g)
        incumbent(constructor.advance(min(.4,max(0,end-monotonic()))))
        post(True)
        waves=0
        while monotonic()<end:
            physical.advance(512)
            waves+=1
            if waves%8==0:incumbent(constructor.advance(min(.1,max(0,end-monotonic()))))
            if complete_physical():return
            post()
        post(True)
        return
    from engine import OriginalFleet
    master=OriginalFleet(g)
    master.initialize()
    incumbent(master.best_paths)
    post(True)
    while monotonic()<end and lower<upper:
        physical.advance(20)
        if complete_physical():return
        master.step(end-monotonic())
        incumbent(master.best_paths)
        value,point,leaf=master.upper()
        if value<upper:
            upper=value
            certificate=master.proof(value)
        post(lower==upper)
        log(dict(epoch=master.epoch,elapsed=round(monotonic()-start,3),
                 columns=len(master.bank),physical_columns=len(master.feasible),supports=len(master.field.lines),
                 contact=point,active_points=leaf,patches=len(master.field.patches),last_local=master.last_local,
                 E_L=lower,E_U=upper))
    post(True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graph',type=Path)
    parser.add_argument('--vehicles',type=int)
    parser.add_argument('--seconds',type=float,help="wall budget in seconds, omit to run to exact closure")
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stream',action='store_true',help="emit complete certificates for an external clock")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    def publish(doc):
        data=json.dumps(doc,separators=(',',':'))
        tmp=args.out/'current.tmp';tmp.write_text(data+'\n');tmp.replace(args.out/'current.json')
        if args.stream:print(data,flush=True)
    with (args.out/'progress.jsonl').open('w',buffering=1) as progress:
        solve(args.graph,args.seconds,publish,lambda e:progress.write(json.dumps(e)+'\n'),args.vehicles)
    if not args.stream:
        end=json.loads((args.out/'current.json').read_text())
        print(json.dumps({k:end[k] for k in ['L','U','graph_sha256']}))

if __name__=='__main__':main()
