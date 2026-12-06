"""Conditioned contact pricing with a complete high-net route disjunction."""

from ctypes import CDLL, POINTER, c_int, c_int64, c_uint64, c_void_p
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from heapq import nlargest
from math import isfinite
from operator import index
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from threading import RLock
from time import monotonic
from weakref import finalize

from . import Contact, _blocks, _ints

_SOURCE = Path(__file__).with_name("pivot_catalog.cpp")
_BINARY = _SOURCE.with_suffix(".so")
_BASE = _SOURCE.with_name("core.cpp")
_BUDGET = _SOURCE.with_name("pivot_budget.cpp")
_CATALOGUE_LOCK = RLock()


def build_catalogue():
    if _BINARY.exists() and _BINARY.stat().st_mtime_ns >= max(
        source.stat().st_mtime_ns for source in (_SOURCE, _BASE, _BUDGET)
    ):
        return _BINARY
    with NamedTemporaryFile(prefix="pivot-build-", dir=_SOURCE.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared", "-fPIC",
             str(_SOURCE), "-o", str(temp)], check=True, capture_output=True, text=True,
        )
        temp.replace(_BINARY)
    finally:
        temp.unlink(missing_ok=True)
    return _BINARY


@lru_cache(maxsize=1)
def _library():
    lib = CDLL(str(build_catalogue()))
    ip, lp = POINTER(c_int), POINTER(c_int64)
    lib.setup.argtypes, lib.setup.restype = [c_int]*3 + [ip]*4, None
    lib.set_triples.argtypes, lib.set_triples.restype = [c_int, ip], None
    lib.pivot_catalog.argtypes = [ip] + [c_int]*5 + [ip, c_int, c_int64, c_int64,
                                                               c_int, c_int, lp, ip]
    lib.pivot_catalog.restype = c_int
    lib.pivot_budget_new.argtypes, lib.pivot_budget_new.restype = [c_int, lp], c_void_p
    lib.pivot_budget_free.argtypes, lib.pivot_budget_free.restype = [c_void_p], None
    lib.pivot_budget_need.argtypes = [c_void_p, lp, c_int64, c_int64, lp, c_uint64, c_uint64,
                                    c_int, c_int64, c_int, ip, c_int, c_int64, lp]
    lib.pivot_budget_need.restype = c_int
    return lib


def _ceiling_div(n, d):
    return -(-n//d)


def _dot(left, right):
    return sum(min(a*h, q*b) for a, b in left for q, h in right)


@dataclass(frozen=True)
class Line:
    row: tuple
    pi: tuple
    B: int
    triples: tuple
    directions: tuple
    rent_orders: tuple
    fees: tuple

    def wage(self, q, h, atoms):
        tn, td, a, b, c = self.row
        return a*q + b*h + c*sum(min(td*s, tn*p) for s, p in atoms)

    def rent(self, free, q_room, h_room):
        value = Fraction(sum(fee for v, _, fee in self.rent_orders[2] if free >> v & 1))
        for order, room in zip(self.rent_orders[:2], (q_room, h_room)):
            for v, amount, fee in order:
                if not room:
                    break
                if free >> v & 1:
                    take = min(room, amount)
                    value += fee if take == amount else Fraction(fee*take, amount)
                    room -= take
        return int(value)

    def need(self, box, fixed_q, fixed_h, fixed_wage, free, target):
        qlo, qhi, hlo, hhi = box
        tn, td, a, b, c = self.row
        max_rate_scale = max(tn*hhi, td*qhi)
        flow = _ceiling_div((target+1)*tn*td, max_rate_scale)
        wage = c*flow + min(a*qlo, a*qhi) + min(b*hlo, b*hhi)
        available_fees = sum(fee for mask, fee in self.fees if (mask & free).bit_count() >= 2)
        return wage - fixed_wage - self.rent(free,qhi-fixed_q,hhi-fixed_h) - available_fees


def _line(g, data):
    n = len(g["supply"])
    row = tuple(map(index, data["row"]))
    pi = tuple(map(index, data["pi"]))
    triples = tuple(tuple(map(index, r)) for r in data.get("triples", []))
    B = index(data["B"])
    oracle = data["oracle"]
    if oracle["kind"] not in ("original-arc-flow-v1", "original-arc-contact-v1"):
        raise ValueError("invalid pivot row kind")
    if len(row) != 5 or min(row[0], row[1], row[4]) <= 0 or len(pi) != n or pi[0] or min(pi) < 0:
        raise ValueError("invalid pivot coefficients or rents")
    if any(len({a,b,c})!=3 or not 0<min(a,b,c)<=max(a,b,c)<n or fee<0 for a,b,c,fee in triples):
        raise ValueError("invalid pivot triples")
    scale = 4 if oracle["kind"] == "original-arc-flow-v1" else 256
    directions = tuple(index(x)*(256//scale) for x in oracle["directions"])
    if not directions or any(not 0 <= d <= 256 for d in directions):
        raise ValueError("invalid pivot direction")
    orders = [], [], []
    for v, (s,h,fee) in enumerate(zip(g["supply"],g["population"],pi)):
        if fee:
            orders[0 if s else 1 if h else 2].append((v,s or h,fee))
    for order in orders[:2]:
        order.sort(key=lambda e: Fraction(e[2], e[1]), reverse=True)
    masks = tuple(((1<<a)|(1<<b)|(1<<c), fee) for a,b,c,fee in triples)
    return Line(row, pi, B, triples, directions, tuple(orders), masks)


def _catalogue(graph, line, threshold, seconds, maximum, work):
    source = Contact(graph)
    if not (0 < seconds and source._native_ok(line.row,line.pi,line.triples)
            and -(2**60) < threshold < 2**60):
        return (), 0, False
    lib = _library()
    n = source.n
    output = (c_int * (maximum*129))()
    info = (c_int64*2)()
    with _CATALOGUE_LOCK:
        lib.setup(n, source.limit, source.S, _ints(source.s), _ints(source.h),
                  _ints([0]*n), _ints(c for row in source.cost for c in row))
        lib.set_triples(len(line.triples), _ints(i for row in line.triples for i in row))
        count = lib.pivot_catalog(
            _ints(line.pi), *line.row, _ints(line.directions),len(line.directions),threshold,work,
            max(1,min(int(1000*seconds),2**31-1)),maximum,info,output
        )
    paths = [tuple(output[j*129+1:j*129+1+output[j*129]]) for j in range(count)]
    return paths, int(info[0]), bool(info[1])


@dataclass(frozen=True)
class Candidate:
    mask: int
    path: tuple
    q: int
    h: int
    atoms: tuple
    own: int
    gross: tuple
    net: int


def _offset_box(box, q, h, stock, people):
    qlo,qhi,hlo,hhi = box
    return max(qlo,q), min(qhi,q+stock), max(hlo,h), min(hhi,h+people)


def _geometry_upper(fixed, value, q, h):
    return value + q*h + 2*sum(min(a*h,q*b) for a,b in fixed)


def _cutoff(deficit, slots):
    return _ceiling_div(deficit,slots) if deficit>0 else deficit


def _active_box(box, q, h, fixed, value, stock, people, target):
    qlo,qhi,hlo,hhi = _offset_box(box,q,h,stock,people)
    if qlo>qhi or hlo>hhi or _geometry_upper(fixed,value,qhi-q,hhi-h)<=target:
        return None
    # The largest allowed partner is the safest way to rule out a marginal
    # resource level before taking coefficients of opposite signs into account.
    def first(low,high,upper):
        while low<high:
            p=(low+high)//2
            if upper(p)>target:
                high=p
            else:
                low=p+1
        return low
    qlo=first(qlo,qhi,lambda x:_geometry_upper(fixed,value,x-q,hhi-h))
    hlo=first(hlo,hhi,lambda y:_geometry_upper(fixed,value,qhi-q,y-h))
    return qlo,qhi,hlo,hhi


def _marginal_support(box, q, h, reachable):
    """Narrow both intervals to attainable subset totals of the free stations."""
    endpoints=[]
    for lo,hi,offset,bits in zip(box[::2],box[1::2],(q,h),reachable):
        if bits is None:
            endpoints.extend((lo,hi))
            continue
        allowed=(bits>>(lo-offset))&((1<<(hi-lo+1))-1)
        if not allowed:
            return None
        endpoints.extend((lo+(allowed&-allowed).bit_length()-1,lo+allowed.bit_length()-1))
    return tuple(endpoints)


def _cells(box, pieces):
    qlo,qhi,hlo,hhi=box
    def partition(first,last):
        cuts=sorted({first+(last-first+1)*j//pieces for j in range(pieces+1)})
        return zip(cuts,cuts[1:])
    return [(a,b-1,c,d-1) for a,b in partition(qlo,qhi) for c,d in partition(hlo,hhi)]


def _deficits(lines, box, q,h, gross, free, slots, target, *, pieces=1, anchor_cap=None):
    """Small box subdivisions tighten signed coefficients and rent allowances."""
    minimum=None
    for tile in _cells(box,pieces):
        if tile[1]*tile[3]<=target:
            continue
        net=[]
        for j,(line,wage) in enumerate(zip(lines,gross)):
            need=line.need(tile,q,h,wage,free,target)
            capacity=slots*max(0,line.B)
            if anchor_cap is not None and j==anchor_cap[0]:
                capacity=min(capacity,anchor_cap[1])
            if need>capacity:
                break
            net.append(need)
        else:
            if minimum is None:
                minimum=net
            else:
                minimum=[min(x,y) for x,y in zip(minimum,net)]
    return minimum


class _Budget:
    def __init__(self, lines, n, k, S, H, target):
        self.lines = lines
        self.state = None
        # All coefficients are exact. Larger instances still use the Python checker.
        if n>128 or max(S,H)>2**30 or target>=2**61:
            return
        data=[]
        for line in lines:
            tn,td,a,b,c=line.row
            magnitude=abs(a)*S+abs(b)*H+c*(td*S+tn*H)+sum(line.pi)+sum(t[-1] for t in line.triples)
            if max(tn,td)>=2**31 or (k+1)*max(magnitude,abs(line.B))>=2**57:
                return
            data.extend((*line.row,max(0,line.B)))
            for order in line.rent_orders:
                data.extend((len(order),*(x for entry in order for x in entry)))
            data.extend((len(line.triples),*(x for entry in line.triples for x in entry)))
        self.lib=_library()
        self.state=self.lib.pivot_budget_new(len(lines),(c_int64*len(data))(*data))
        self._close=finalize(self,self.lib.pivot_budget_free,self.state)
        self.order=_ints(range(len(lines)))

    def prioritize(self, deficits, slots, anchor):
        if self.state:
            order=sorted(range(len(self.lines)),key=lambda i:(
                i!=anchor,-_ratio(_cutoff(deficits[i],slots),self.lines[i].B)))
            self.order=_ints(order)

    def need(self,box,q,h,gross,free,slots,target,*,pieces,anchor_cap=None):
        if not self.state:
            return _deficits(self.lines,box,q,h,gross,free,slots,target,
                             pieces=pieces,anchor_cap=anchor_cap)
        anchor, cap=anchor_cap or (-1,0)
        count=len(self.lines)
        out=(c_int64*count)()
        valid=self.lib.pivot_budget_need(self.state,(c_int64*4)(*box),q,h,
            (c_int64*count)(*gross),free&((1<<64)-1),free>>64,slots,target,
            pieces,self.order,anchor,cap,out)
        return list(out) if valid else None


def _ratio(cutoff, maximum):
    return Fraction(cutoff,max(1,maximum))


def prove_box(g, box, target, rows, seconds, *, anchor=None, threshold=None, max_routes=35_000,
              max_nodes=100_000, pieces=3):
    """Prove one resource box from pre-certified rows; otherwise return incomplete."""
    start=monotonic()
    if not isfinite(seconds) or seconds<0 or not 1<=pieces<=8 or max_routes<=0 or max_nodes<=0:
        raise ValueError("invalid contact pivot work budget")
    end=start+seconds
    target=index(target)
    box=tuple(map(index,box))
    qlo,qhi,hlo,hhi=box
    S,H,k=sum(g["supply"]),sum(g["population"]),g["vehicles"]
    if not (0<=qlo<=qhi<=S and 0<=hlo<=hhi<=H and target>=0 and rows):
        raise ValueError("invalid contact pivot resource box")
    lines=tuple(_line(g,row) for row in rows)
    stock,people=g["supply"],g["population"]
    full=(1<<len(stock))-2
    result=dict(status="incomplete", proof=None, nodes=0, by_geometry=0, by_budget=0,
                paths=0, catalogue_nodes=0, catalogue_complete=False)
    proof=dict(kind="contact-pivot-box-v1",box=list(box),target=target,energy_bound=target,
               rows=list(rows),anchor=None,threshold=None,pieces=pieces,
               subset_bound=True,canonical_pivot=True,cell_product_filter=True)

    def close():
        result.update(status="proved",proof=proof)
        return result

    @lru_cache(maxsize=1536)
    def reachability(available):
        totals=[]
        for values,overall in ((stock,S),(people,H)):
            if overall>30_000:
                totals.append(None)
                continue
            bits=1
            for v,amount in enumerate(values):
                if amount and available>>v&1:
                    bits|=bits<<amount
            totals.append(bits)
        return totals

    active=_active_box(box,0,0,(),0,S,H,target)
    if active:
        active=_marginal_support(active,0,0,reachability(full))
    if not active or not k:
        result["by_geometry"]+=1
        return close()
    budget=_Budget(lines,len(g["supply"]),k,S,H,target)
    minimum=budget.need(active,0,0,(0,)*len(lines),full,k,target,pieces=pieces)
    if minimum is None:
        result["by_budget"]+=1
        return close()
    cutoffs=[_cutoff(need,k) for need in minimum]
    if anchor is None:
        anchor=max(range(len(lines)),key=lambda j:_ratio(cutoffs[j],lines[j].B))
    anchor=index(anchor)
    budget.prioritize(minimum,k,anchor)
    line=lines[anchor]
    root=cutoffs[anchor]
    base_floor=minimum[anchor]-(k-1)*max(0,line.B)
    limit=max(base_floor,root-max(1,2*(line.B-root)//3)) if threshold is None else index(threshold)
    proof.update(anchor=anchor,threshold=limit)
    result.update(anchor=anchor, root_pivot=root, threshold=limit,
                  ratio=str(_ratio(root,line.B)), base_floor=base_floor)
    if root<limit:
        return result
    paths, nodes, complete=_catalogue(g,line,limit,max(0,.73*(end-monotonic())),max_routes,2**60)
    result.update(paths=len(paths),catalogue_nodes=nodes,catalogue_complete=complete)
    if not complete:
        return result

    candidates=[]
    seen=set()
    bank={}
    for path in paths:
        if monotonic()>=end:
            return result
        mask=sum(1<<u for u in path)
        roles=tuple((stock[u],people[u]) for u in path if stock[u] or people[u])
        if roles not in bank:
            bank[roles]=_blocks(path,stock,people)
        atoms=bank[roles]
        key=mask,atoms
        if key in seen:
            continue
        seen.add(key)
        q,h=sum(stock[u] for u in path),sum(people[u] for u in path)
        if q>qhi or h>hhi:
            continue
        gross=tuple(price.wage(q,h,atoms) for price in lines)
        paid=sum(line.pi[v] for v in path)+sum(fee for m,fee in line.fees if (mask&m).bit_count()>=2)
        net=gross[anchor]-paid
        if net<limit:
            raise ArithmeticError("catalogue route below contact threshold")
        if any(wage-sum(price.pi[v] for v in path)-sum(fee for m,fee in price.fees
                if (mask&m).bit_count()>=2)>price.B for price,wage in zip(lines,gross)):
            raise ArithmeticError("catalogue route violates a supplied row")
        candidates.append(Candidate(mask,path,q,h,atoms,_dot(atoms,atoms),gross,net))
    candidates.sort(key=lambda x:(-x.net,x.mask,x.atoms))
    result["retained"]=len(candidates)
    width=(len(candidates)+7)//8
    station=[bytearray(width) for _ in stock]
    for pos,route in enumerate(candidates):
        word,bit=divmod(pos,8)
        for v in route.path:
            station[v][word]|=1<<bit
    station=[int.from_bytes(row,"little") for row in station]
    tail=min(line.B,limit-1)

    def visit(selected, occupied,q,h, fixed,value,gross,slots,available):
        if result["nodes"]>=max_nodes or monotonic()>=end:
            return None
        result["nodes"]+=1
        if qlo<=q<=qhi and hlo<=h<=hhi and value>target:
            result.update(counterexample=[candidates[j].path for j in selected],energy=value)
            return False
        free=full ^ occupied
        unused=[v for v in range(1,len(stock)) if free>>v&1]
        suppliers=[v for v in unused if stock[v]]
        outlets=[v for v in unused if people[v]]
        sr=sum(stock[v] for v in suppliers)
        hr=sum(people[v] for v in outlets)
        slots=min(slots,len(suppliers),len(outlets))
        active=_active_box(box,q,h,fixed,value,sr,hr,target)
        if active:
            active=_marginal_support(active,q,h,reachability(free))
        if not active or not slots:
            result["by_geometry"]+=1
            return True
        def site_cap(v):
            mask=station[v]&available
            return max(0,candidates[(mask&-mask).bit_length()-1].net if mask else tail)
        price_cap=min(sum(nlargest(slots,map(site_cap,suppliers))),
                      sum(nlargest(slots,map(site_cap,outlets))))
        minimum=budget.need(active,q,h,gross,free,slots,target,pieces=pieces,
                            anchor_cap=(anchor,price_cap))
        if minimum is None:
            result["by_budget"]+=1
            return True
        cutoff=max(base_floor,_cutoff(minimum[anchor],slots))
        if cutoff<limit:
            result["uncovered_cutoff"]=cutoff
            result["uncovered_selected"]=[candidates[j].path for j in selected]
            return None
        remaining=available
        while remaining:
            bit=remaining&-remaining
            remaining-=bit
            j=bit.bit_length()-1
            route=candidates[j]
            if route.net<cutoff:
                break
            if q+route.q>qhi or h+route.h>hhi:
                continue
            # Choose the largest remaining anchor price, with canonical ties.
            # Any earlier compatible catalogue column belongs to a sibling.
            child=remaining
            for v in route.path:
                child&=~station[v]
            status=visit((*selected,j),occupied|route.mask,q+route.q,h+route.h,
                         (*fixed,*route.atoms),value+route.own+2*_dot(fixed,route.atoms),
                         tuple(x+y for x,y in zip(gross,route.gross)),slots-1,child)
            if status is not True:
                return status
        return True

    status=visit((),0,0,0,(),0,(0,)*len(lines),k,(1<<len(candidates))-1)
    if status is True:
        return close()
    if status is False:
        result["status"]="violated"
    return result
