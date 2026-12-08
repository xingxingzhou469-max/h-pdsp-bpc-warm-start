"""Exact units, cut profiles and original-arc witnesses for a single fleet."""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache, reduce
from math import gcd, lcm
import hashlib
import json
from pathlib import Path

STATION = -2
NATIVE_INT_MAX = 2**31 - 1
GRID_POINT_LIMIT = 25_000_000
GRID_POINT_BYTES = 16
GRID_BYTE_LIMIT = 400_000_000
GRID_ROW_LIMIT = 2**48


class NativeRangeError(ValueError):
    """A native oracle cannot produce a certified result on this input."""


def grid_stock_limit(people):
    if not 0 < people <= NATIVE_INT_MAX:
        raise NativeRangeError('population axis is outside the positive grid range')
    return min(NATIVE_INT_MAX, GRID_POINT_LIMIT // people,
               GRID_BYTE_LIMIT // (GRID_POINT_BYTES * people))


def check_grid(stock, people):
    if any(type(axis) is not int or not 0 <= axis <= NATIVE_INT_MAX for axis in (stock, people)):
        raise NativeRangeError('resource grid axes exceed signed 32-bit range')
    points = stock * people
    if points > GRID_POINT_LIMIT or points * GRID_POINT_BYTES > GRID_BYTE_LIMIT:
        raise NativeRangeError('resource grid exceeds its point or memory budget')


def integers(numbers):
    vals = list(map(F, numbers))
    den = lcm(*(v.denominator for v in vals))
    a = [int(v * den) for v in vals]
    step = reduce(gcd, a, 0) or 1
    return [v // step for v in a], F(step, den)

def load(path, vehicles=None):
    return decode_graph(Path(path).read_bytes(), vehicles)


def decode_graph(raw, vehicles=None):
    data = json.loads(raw, parse_float=F)
    if data.get('start',0)!=0 or data.get('end',0)!=0:
        raise ValueError("this model requires the same depot 0 at both ends")
    s, h, v, t = (data[k] for k in ('supply','population','service','travel'))
    n = len(s)
    t = [[(F(data['limit'])+1 if v is None else v) for v in row] for row in t]
    if not (n == len(h) == len(v) == len(t) and n >= 1 and all(len(row)==n for row in t)):
        raise ValueError("matrix dimensions")
    if any(F(x)<0 for x in [*s,*h,*v,*(x for row in t for x in row),data['limit'],data['capacity']]):
        raise ValueError("nonnegative inputs required")
    if any(F(a) and F(b) for a,b in zip(s,h)) or F(s[0]) or F(h[0]) or F(v[0]):
        raise ValueError("role or depot")
    k = data.get('vehicles',1) if vehicles is None else vehicles
    if vehicles is not None and 'vehicles' in data and vehicles != data['vehicles']:
        raise ValueError('vehicle count disagrees with original graph')
    if type(k) is not int or k < 0: raise ValueError("vehicle count")
    st, unit = integers([F(data['capacity']),*(min(F(x),F(data['capacity'])) for x in s)])
    pops, popunit = integers(h)
    times, timeunit = integers([data['limit'],*v,*(x for row in t for x in row)])
    active=min(k,sum(v>0 for v in st[1:]),sum(v>0 for v in pops))
    g = dict(capacity=st[0],supply=st[1:],population=pops,vehicles=active,
             limit=times[0],service=times[1:n+1],
             travel=[times[n+1+i*n:n+1+(i+1)*n] for i in range(n)])
    return g,unit,(popunit,timeunit),hashlib.sha256(raw).hexdigest()

def cut(g, path, num, den):
    # A pair stores the cut intercept, its slope and its source-side agencies.
    # Compare value at num/den, and choose the right derivative at a tie.
    a = b = (0,0,0)
    cap = g['capacity']
    for i in path:
        def key(x): return x[0]*den+x[1]*num, x[1]
        supply, people = g['supply'][i], g['population'][i]
        source = min(a,b,key=key)
        sink = min(b,(a[0]+cap,a[1],a[2]),key=key)
        a = (source[0],source[1]+people,source[2] | ((1<<i) if people else 0))
        b = (sink[0]+supply,sink[1],sink[2])
    return min(a,b,key=lambda x:(x[0]*den+x[1]*num,x[1]))

def route_profile(g,path):
    """Atoms (integer volume, people, station mask). Their rate is volume/people."""
    people=g['population']
    h=sum(people[i] for i in path)
    if not h: return []
    mask=sum(1<<i for i in path if people[i])
    top=sum(g['supply'][i] for i in path)
    right=cut(g,path,top+1,1)
    assert right[1]==0
    todo=[((0,h,mask),right)]
    atoms=[]
    while todo:
        a,b=todo.pop()
        q=a[1]-b[1]
        m=b[0]-a[0]
        c=cut(g,path,m,q)
        if c[0]*q+c[1]*m==a[0]*q+a[1]*m:
            assert q>0 and m>=0 and b[2]&~a[2]==0
            atoms.append((m,q,a[2]^b[2]))
        else:
            assert a[1]>c[1]>b[1]
            todo.extend([(c,b),(a,c)])
    return atoms

def uncapped_blocks(path, supply, population):
    pending, atoms = 0, []
    for v in path:
        pending += supply[v]
        h = population[v]
        if h:
            q, pending = pending, 0
            while atoms and atoms[-1][0] * h >= q * atoms[-1][1]:
                stock, people = atoms.pop()
                q, h = q + stock, h + people
            atoms.append((q, h))
    return tuple(atoms)


def energy(atoms):
    items=sorted(((F(s,h),s,h) for s,h,*_ in atoms if s and h),reverse=True)
    above=0
    result=0
    for _,s,h in items:
        result+=s*(2*above+h)
        above+=h
    return result

def witness(g,paths):
    seen=set()
    routes=[]
    atoms=[]
    if len(paths)>g['vehicles']: raise ValueError("vehicle count")
    for path in paths:
        if not path: continue
        last=0
        used=0
        for i in path:
            if type(i) is not int or not 0<i<len(g['supply']) or i in seen: raise ValueError("visits")
            seen.add(i)
            used+=g['travel'][last][i]+g['service'][i]
            last=i
        if used+g['travel'][last][0]>g['limit']: raise ValueError("time")
        blocks=route_profile(g,path)
        atoms.extend(blocks)
        delivery={}
        for vol,pop,mask in blocks:
            while mask:
                bit=mask & -mask
                i=bit.bit_length()-1
                delivery[i]=F(vol*g['population'][i],pop)
                mask-=bit
        need=0
        backward=[]
        for i in reversed(path):
            if g['supply'][i]:
                take=min(g['supply'][i],need)
                need-=take
            else:
                take=delivery.get(i,0)
                need+=take
            if need>g['capacity']: raise ValueError("inventory")
            backward.append(str(take))
        if need: raise ValueError("initial inventory")
        routes.append(dict(nodes=list(path),amounts=backward[::-1]))
    return energy(atoms), routes


def ceil_div(a, b):
    return (a + b - 1) // b


@lru_cache(maxsize=16)
def minimum_step(stocks, capacity, stock_limit):
    """Least integer rounding step after canonical inventory renormalization."""
    if len(stocks) > stock_limit:
        raise NativeRangeError('too many positive suppliers for the resource grid budget')
    values = (*stocks, capacity)
    low, high = 1, capacity
    while low < high:
        mid = (low + high) // 2
        if sum(ceil_div(s, mid) for s in stocks) <= stock_limit:
            high = mid
        else:
            low = mid + 1
    best = low
    # M*d is the effective step after dividing rounded coefficients by their GCD d.
    # The canonical coefficients ceil(a/(M*d)) stay constant across each interval.
    while True:
        q = tuple(ceil_div(a, low) for a in values)
        end = min(((a - 1) // (c - 1) for a,c in zip(values,q) if c > 1), default=None)
        if gcd(*q) == 1:
            residual = max(low*c-a for a,c in zip(values,q))
            if residual == 0:
                # The input coefficients are primitive, so an exact common step is 1.
                return 1
            divisor = (low - 1) // residual
            while divisor:
                step = ceil_div(low, divisor)
                if step >= best:
                    break
                # At fixed step the smallest possible divisor minimizes every residual.
                first = ceil_div(low, step)
                effective = step * first
                if (end is None or effective <= end) and all(
                        effective*c-a < step for a,c in zip(values,q)):
                    best = step
                    break
                divisor = first - 1
        if end is None:
            return best
        low = end + 1


def inventory_bytes(payload, supply, capacity):
    """Replace only the two inventory value tokens in the original JSON."""
    text = payload.decode('utf-8')
    decoder = json.JSONDecoder()
    spans = {}
    i = len(text) - len(text.lstrip()) + 1
    while True:
        i += len(text[i:]) - len(text[i:].lstrip())
        if text[i] == '}':
            break
        key, j = decoder.raw_decode(text, i)
        colon = j + len(text[j:]) - len(text[j:].lstrip())
        i = colon + 1
        i += len(text[i:]) - len(text[i:].lstrip())
        _, j = decoder.raw_decode(text, i)
        if key in ('supply','capacity'):
            if key in spans:
                raise ValueError(f'duplicate graph field {key!r}')
            spans[key] = i,j
        i = j + len(text[j:]) - len(text[j:].lstrip())
        if text[i] == '}':
            break
        i += 1

    def token(value):
        return str(value.numerator) if value.denominator == 1 else json.dumps(str(value))

    replacements = {'supply': '['+','.join(map(token,supply))+']', 'capacity': token(capacity)}
    for key in sorted(replacements, key=spans.__getitem__, reverse=True):
        i,j = spans[key]
        text = text[:i] + replacements[key] + text[j:]
    return text.encode('utf-8')


@dataclass(frozen=True)
class InventoryView:
    original: dict
    unit: F
    digest: str
    step: int
    upper_bytes: bytes


def upper_view(payload, vehicles):
    graph, unit, units, digest = decode_graph(payload, vehicles)
    stock, people = sum(graph['supply']), sum(graph['population'])
    if not graph['vehicles']:
        return graph, unit, units, digest, None
    try:
        check_grid(stock, people)
    except NativeRangeError:
        limit = grid_stock_limit(people)
    else:
        return graph, unit, units, digest, None
    step = minimum_step(tuple(s for s in graph['supply'] if s), graph['capacity'], limit)
    quantum = unit * step
    upper = inventory_bytes(payload, [quantum*ceil_div(s,step) for s in graph['supply']],
                            quantum*ceil_div(graph['capacity'],step))
    coarse, coarse_unit, coarse_units, coarse_digest = decode_graph(upper, vehicles)
    check_grid(sum(coarse['supply']), people)
    return coarse, coarse_unit, coarse_units, coarse_digest, InventoryView(graph,unit,digest,step,upper)
