"""Physical integer columns in a support direction of the current fleet curve."""
from time import monotonic
import warnings

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

from graph_model import route_profile, uncapped_blocks, witness


class IntegerColumns:
    def __init__(self,pool,observe=None):
        self.pool=pool
        self.g=pool.domain.graph
        self.observe=observe
        self.route_ids=[]
        self.col_rows=[]
        self.col_ptr=[0]
        self.atom_col=[]
        self.atom_q=[]
        self.atom_h=[]
        self.signatures=set()
        self.active=set()
        self.attempt=0

    def add(self,route_id):
        g=self.g
        p=self.pool.paths[route_id]
        if self.pool.total[route_id][0]<=g['capacity']:
            atoms=tuple((q,h) for q,h in uncapped_blocks(p,g['supply'],g['population']) if q)
        else:
            atoms=tuple((q,h) for q,h,_ in route_profile(g,p) if q)
        key=(self.pool.masks[route_id],atoms)
        if not atoms or key in self.signatures:return
        self.signatures.add(key)
        cid=len(self.route_ids)
        self.route_ids.append(route_id)
        self.col_rows.extend((0,*p))
        self.col_ptr.append(len(self.col_rows))
        for q,h in atoms:
            self.atom_col.append(cid)
            self.atom_q.append(q)
            self.atom_h.append(h)

    def search(self,incumbent,point,seconds):
        deadline = monotonic()+seconds
        self.attempt+=1
        total_cols=len(self.route_ids)
        if not total_cols or seconds < .10:return incumbent
        n=len(self.g['supply']);k=self.g['vehicles']
        best,_=witness(self.g,incumbent)
        if self.attempt%3==0 and best:
            head=[(q,h) for p in incumbent for q,h,_ in route_profile(self.g,p) if q]
        else:
            q,h=point
            if not q or not h:q,h=sum(self.g['supply']),sum(self.g['population'])
            head=[(q,h)]
        # Vectorized column valuation over stored canonical atoms.
        aq=np.asarray(self.atom_q,dtype=np.float64)
        ah=np.asarray(self.atom_h,dtype=np.float64)
        ac=np.asarray(self.atom_col,dtype=np.int32)
        pay_all=np.zeros(total_cols,dtype=np.float64)
        for qq,hh in head:
            np.add.at(pay_all,ac,np.minimum(aq*hh,ah*qq))
        if total_cols<=36000:
            ids=np.arange(total_cols,dtype=np.int32)
            pay=pay_all
            matrix=csc_matrix((np.ones(len(self.col_rows)),self.col_rows,self.col_ptr),shape=(n,total_cols))
        else:
            stride=(total_cols+26999)//27000
            ids=np.array(sorted(self.active | set(range(self.attempt%stride,total_cols,stride)) |
                                set(range(max(0,total_cols-3500),total_cols))),dtype=np.int32)
            pay=pay_all[ids]
            rid=[];off=[0]
            for i in ids:
                s0,s1=self.col_ptr[i],self.col_ptr[i+1]
                rid.extend(self.col_rows[s0:s1]);off.append(len(rid))
            matrix=csc_matrix((np.ones(len(rid)),rid,off),shape=(n,len(ids)))
        pmax=float(pay.max())
        if not pmax:return incumbent
        weight=(pay/pmax)*1000.0
        rhs=np.ones(n);rhs[0]=k
        work=set(np.argsort(-weight)[:100].tolist())
        active_set=self.active
        work.update(j for j,i in enumerate(ids.tolist()) if i in active_set)
        red=weight.copy()
        price_end = monotonic()+max(0.,deadline-monotonic())*.35
        for _ in range(28):
            if (remaining := price_end-monotonic()) < .025:break
            ix=sorted(work)
            lp=linprog(-weight[ix],A_ub=matrix[:,ix],b_ub=rhs,method='highs-ds',
                       options={'threads':1,'parallel':False,'time_limit': max(.005,remaining*.40)})
            if not lp.success:break
            self.active.update(int(ids[ix[j]]) for j in np.flatnonzero(lp.x>1.e-8))
            rents=np.maximum(0,-lp.ineqlin.marginals)
            red=weight-matrix.T@rents
            if np.max(red)<1.e-5:break
            before = len(work)
            work.update(np.argpartition(-red,min(79,len(red)-1))[:min(80,len(red))].tolist())
            if len(work)==before:break
        if (remaining := deadline-monotonic()) < .06:return incumbent
        top=min(2400,len(ids))
        ix=sorted(set(np.argpartition(-red,top-1)[:top].tolist()) |
                  {j for j,i in enumerate(ids.tolist()) if i in self.active})
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options.*')
            fit=milp(-weight[ix],integrality=np.ones(len(ix)),bounds=Bounds(0,1),
                     constraints=LinearConstraint(matrix[:,ix],0,rhs),
                     options={'threads':1,'parallel':False,'time_limit':max(.02,remaining*.85),'mip_rel_gap':0.0})
        if fit.x is not None:
            selected=[self.pool.paths[self.route_ids[int(ids[ix[j]])]] for j in np.flatnonzero(fit.x>.5)]
            joined=[v for p in selected for v in p]
            if len(selected)<=k and len(joined)==len(set(joined)):
                if self.observe is not None:
                    self.observe(selected)
                if witness(self.g,selected)[0]>best:
                    return selected
        return incumbent
