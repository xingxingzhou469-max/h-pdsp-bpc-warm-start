"""Elementary physical-column refinement, preserving exactness when relaxed connectors collide."""
from model import route_profile, energy


class Physical:
    def __init__(self,g):
        self.g=g
        self.columns=[]
        self.best=0
        self.fleet=[]
        self.complete=False
        self.work=0
        self._walk=self._traverse()

    def _traverse(self):
        g=self.g
        n=len(g['supply'])
        # Explicit stack: no graph-size dependence on Python's recursion setting.
        stack=[((),0,0,0)]
        while stack:
            path,mask,elapsed,stock=stack.pop()
            yield
            u=path[-1] if path else 0
            if path and stock and elapsed+g['travel'][u][0]<=g['limit']:
                levels=route_profile(g,path)
                if any(q for q,_,_ in levels):
                    self.columns.append((path,mask,levels))
            for v in range(n-1,0,-1):
                used=elapsed+g['travel'][u][v]+g['service'][v]
                if not mask>>v&1 and used<=g['limit']:
                    stack.append((path+(v,),mask | (1<<v),used,stock+g['supply'][v]))
        # At equal station mask, profiles with larger clipped delivery at every
        # breakpoint dominate. Do not merge incomparable profiles.
        bymask={}
        for path,mask,levels in self.columns:
            yield
            arr=bymask.setdefault(mask,[])
            signature=tuple(sorted((q,h) for q,h,_ in levels if q))
            if not any(other[0]==signature for other in arr):
                arr.append((signature,path,levels))
        cols=[(p,m,b) for m,arr in bymask.items() for _,p,b in arr]
        self.columns.clear()
        stack=[(0,0,[],[])]
        while stack:
            start,used,paths,atoms=stack.pop()
            yield
            e=energy(atoms)
            if e>self.best:self.best,self.fleet=e,paths
            if len(paths)<g['vehicles']:
                for j in range(len(cols)-1,start-1,-1):
                    p,m,b=cols[j]
                    if not m&used:
                        stack.append((j+1,used|m,paths+[p],atoms+b))
        self.complete=True

    def advance(self,count):
        for _ in range(count):
            if self.complete:break
            next(self._walk,None)
            self.work+=1
