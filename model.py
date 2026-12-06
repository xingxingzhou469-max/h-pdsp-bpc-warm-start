"""Exact units, cut profiles and original-arc witnesses for a single fleet."""
from fractions import Fraction as F
from functools import reduce
from math import gcd, lcm
import hashlib
import json
from pathlib import Path

def integers(numbers):
    vals = list(map(F, numbers))
    den = lcm(*(v.denominator for v in vals))
    a = [int(v * den) for v in vals]
    step = reduce(gcd, a, 0) or 1
    return [v // step for v in a], F(step, den)

def load(path, vehicles=None):
    raw = Path(path).read_bytes()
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


def floating_graph(g):
    """Uniform rescaling by dimension is only for optional floating proposals."""
    if max((int(v).bit_length() for k in ('supply','population','service') for v in g[k]),default=0)<=52 and max(
        g['limit'].bit_length(),g['capacity'].bit_length(),max((max(r).bit_length() for r in g['travel']),default=0))<=52:
        return g
    def factor(vals):
        return 1 << max(0,max((v.bit_length() for v in vals),default=0)-40)
    us=factor([*g['supply'],g['capacity']]);uh=factor(g['population'])
    ut=factor([g['limit'],*g['service'],*(x for r in g['travel'] for x in r)])
    return dict(g,supply=[x/us for x in g['supply']],population=[x/uh for x in g['population']],
                capacity=g['capacity']/us,limit=g['limit']/ut,service=[x/ut for x in g['service']],
                travel=[[x/ut for x in r] for r in g['travel']])
