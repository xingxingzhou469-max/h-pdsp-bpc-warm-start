"""Physical integer columns in a support direction of the current fleet curve."""
from fractions import Fraction
from time import monotonic
import warnings

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

from model import route_profile, witness


class IntegerColumns:
    def __init__(self,g):
        self.g=g
        self.paths=[]
        self.atoms=[]
        self.signatures=set()
        self.active=set()
        self.attempt=0

    def add(self,p):
        g=self.g
        if sum(g['supply'][i] for i in p)<=g['capacity']:
            stack=[];pending=0
            for i in p:
                pending+=g['supply'][i];h=g['population'][i]
                if h:
                    q=pending;pending=0
                    while stack and stack[-1][0]*h>=q*stack[-1][1]:
                        q0,h0=stack.pop();q+=q0;h+=h0
                    stack.append((q,h))
            atoms=tuple((q,h) for q,h in stack if q)
        else:
            atoms=tuple((q,h) for q,h,_ in route_profile(g,p) if q)
        key=(sum(1<<i for i in p),atoms)
        if not atoms or key in self.signatures:return
        self.signatures.add(key)
        self.paths.append(p);self.atoms.append(atoms)

    def search(self,incumbent,point,seconds):
        self.attempt+=1
        if not self.paths:return incumbent
        n=len(self.g['supply']);k=self.g['vehicles']
        best,_=witness(self.g,incumbent)
        if self.attempt%3==0 and best:
            head=[(q,h) for p in incumbent for q,h,_ in route_profile(self.g,p) if q]
        else:
            q,h=point
            if not q or not h:q,h=sum(self.g['supply']),sum(self.g['population'])
            head=[(q,h)]
        # The sparse primal LP selects attractive columns by reduced cost before
        # branching on integrality. Integer solutions go through the raw witness.
        if len(self.paths)<=36000:
            ids=list(range(len(self.paths)))
        else:
            stride=(len(self.paths)+26999)//27000
            ids=sorted(self.active | set(range(self.attempt%stride,len(self.paths),stride)) |
                       set(range(max(0,len(self.paths)-3500),len(self.paths))))
        pay=np.array([sum(min(q*hh,qq*h) for q,h in self.atoms[i] for qq,hh in head) for i in ids],dtype=float)
        if not pay.max():return incumbent
        weight=(pay/pay.max())*1000
        rid=[];off=[0]
        for i in ids:
            rid.extend((0,*self.paths[i]));off.append(len(rid))
        matrix=csc_matrix((np.ones(len(rid)),rid,off),shape=(n,len(ids)))
        rhs=np.ones(n);rhs[0]=k
        work=set(np.argsort(-weight)[:100].tolist())
        work.update(j for j,i in enumerate(ids) if i in self.active)
        red=weight.copy()
        for _ in range(28):
            ix=sorted(work)
            lp=linprog(-weight[ix],A_ub=matrix[:,ix],b_ub=rhs,method='highs-ds',
                       options={'threads':1,'parallel':False})
            if not lp.success:break
            self.active.update(ids[ix[j]] for j in np.flatnonzero(lp.x>1.e-8))
            rents=np.maximum(0,-lp.ineqlin.marginals)
            red=weight-matrix.T@rents
            if np.max(red)<1.e-5:break
            work.update(np.argpartition(-red,min(79,len(red)-1))[:min(80,len(red))].tolist())
        top=min(4800,len(ids))
        ix=sorted(set(np.argpartition(-red,top-1)[:top].tolist()) |
                  {j for j,i in enumerate(ids) if i in self.active})
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options.*')
            fit=milp(-weight[ix],integrality=np.ones(len(ix)),bounds=Bounds(0,1),
                     constraints=LinearConstraint(matrix[:,ix],0,rhs),
                     options={'threads':1,'parallel':False,'time_limit':seconds,'mip_rel_gap':0.0})
        if fit.x is not None:
            selected=[self.paths[ids[ix[j]]] for j in np.flatnonzero(fit.x>.5)]
            joined=[v for p in selected for v in p]
            if len(selected)<=k and len(joined)==len(set(joined)) and witness(self.g,selected)[0]>best:
                return selected
        return incumbent
