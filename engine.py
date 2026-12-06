"""One Lorenz-curve master on the original fleet's stock-population resource domain."""
from time import monotonic

from model import witness
from dual import Rents, compact
from pricing import price
from pricing_shape import ShapeSearch
from resource_grid import ResourceMaster,cap_at
from pack_balance import check_box,find_witness
from pricing_envelope import derive_envelope,certify_envelope_box
from contact_src.pivot import prove_box
from primal import Primal
from primal_polar import diverse_seeds
from integer_master import IntegerColumns


class OriginalFleet:
    def __init__(self,graph):
        self.g=graph
        self.k=graph['vehicles']
        self.bank={}
        self.feasible=set()
        self.primal=Primal(graph)
        self.linear=Rents(graph)
        self.shape=ShapeSearch(graph)
        self.center=None
        self.best_linear=None
        self.epoch=0
        self.linear_it=0
        self.best_paths=[]
        self.best=0
        self.point_counts={}
        self.pending=[]
        self.contact=None
        self.integer=IntegerColumns(graph)
        self.contact_seen=set()

    def install(self,route,walk=None):
        p=tuple(route)
        if p not in self.bank:
            self.bank[p]=None
            if len(self.linear.rows)<1800 or len(self.bank)%41==0:
                self.linear.add(p)
        if walk is not None:
            raw=tuple(walk)
            if raw not in self.feasible and len(raw)==len(set(raw)):
                g=self.g
                time=sum(g['travel'][i][j]+g['service'][j] for i,j in zip((0,)+raw,raw+(0,)))
                if time<=g['limit']:
                    self.feasible.add(raw)
                    self.pending.append(raw)
                    self.integer.add(raw)

    def accept(self,paths):
        value,_=witness(self.g,paths)
        if value>self.best:self.best=value;self.best_paths=[list(x) for x in paths]

    def initialize(self):
        self.accept(self.primal.advance(.8))
        for p in diverse_seeds(self.g,self.primal,320):
            self.install(p,p)
        self.shape.add_paths(list(self.bank)[-180:])
        self.shape.target=self.best
        self.field=ResourceMaster(self.g,self.best)
        self.balance_calls=0
        self.local_attempts={}
        self.last_local=None
        if max(map(max,self.g['travel']),default=0)<2**20 and self.g['limit']<2**18:
            from contact_src import Contact
            self.contact=Contact(self.g)

    def support(self,seconds):
        g=self.g
        self.linear_it+=1
        i=self.linear_it
        prev=self.center
        pi_center=None if prev is None else [x/(2**25) for x in prev]
        a,b,pi=self.linear.suggest(center=pi_center,trust=.042 if i%5 in (1,2) else 1.)
        if prev is not None and i%5==1:
            pi=[(2*x+y)//3 for x,y in zip(pi,prev)]
        quote=price(g,a,b,pi,seconds=seconds,max_rounds=1,neighborhoods=self.linear.width,
                    node_limit=3000+35*i,max_routes=28,relaxed_walk_limit=None)
        for r in quote['routes']:
            self.install(r['core'],r['walk'][1:-1])
        walks=[p for r in quote['cert']['rounds'] for p in r['relaxed_walks']]
        for p in walks:self.linear.add(p,relaxed=True)
        if i%4==0 and not quote['complete']:self.linear.enrich(walks)
        total=sum(pi)+self.k*quote['bound']
        e=total*total//(4*a*b)
        proof=compact(dict(kind='price',a=a,b=b,rent=pi,B=quote['bound'],metric='linear',oracle=quote['cert']))
        current=self.field.last
        cuts_contact=a*current[0]+b*current[1]>total
        if self.best_linear is None or e<self.best_linear[0] or cuts_contact and i%5==0:
            self.field.add_linear(a,b,total,proof)
        if self.best_linear is None or e<self.best_linear[0]:
            self.best_linear=e,proof
            self.center=pi
        elif i%15==0:self.center=pi

    def offer_paths(self,seconds):
        g=self.g
        pending=self.pending
        self.pending=[]
        self.accept(self.primal.advance(max(.05,.36*seconds),pending[:300]))
        seeds=diverse_seeds(g,self.primal,180)
        for p in seeds:self.install(p,p)
        fleet=self.integer.search(self.best_paths,self.shape.last,max(.12,.66*seconds))
        self.accept(fleet)
        self.primal.offer_fleet(self.best_paths)
        self.field.grid.floor(self.best)

    def step(self,remaining):
        g=self.g
        start=monotonic();self.epoch+=1
        epoch=self.epoch
        rounds=8 if epoch<=8 else 3 if epoch%3 else 5
        for _ in range(rounds):
            if monotonic()-start>=remaining:return
            self.support(min(1.2,.20+.002*self.linear_it))
        if not self.best_paths:self.accept(self.primal.advance(.08))
        self.field.grid.floor(self.best)
        upper,q,h,alive=self.field.grid.peak()
        if not alive or monotonic()-start>=remaining:return
        self.field.last=(q,h)
        self.shape.last=(q,h)
        repeats=self.point_counts.get((q,h),0)
        self.point_counts[q,h]=repeats+1
        # A near-full point with disjoint integer ownership is one more test
        # of the same resource node. Its feasible realization returns to the
        # same incumbent. Local tests never replace the global search.
        if (q,h)==(self.field.s,self.field.h) and (epoch==1 or epoch%4==0):
            self.balance_calls+=1
            slice_=min(max(.05,remaining-(monotonic()-start)),1.2+1.8*self.balance_calls)
            proposal=find_witness(g,monotonic()+slice_,seed=7+self.balance_calls-1,
                                  beam=min(768,256+16*self.balance_calls))
            if proposal['paths']:
                self.accept(proposal['paths'])
                self.primal.offer_fleet(self.best_paths)
                for p in self.best_paths:self.install(p,p)
                self.field.grid.floor(self.best)
            # The stationary resource point may admit positive dispersion even
            # when the witnessed partner is slightly weaker. Bisect the loss.
            high=q*h
            end_balance=monotonic()+min(max(.02,remaining-(monotonic()-start)),1.0+.1*self.balance_calls)
            if high-self.best<2*max(q,h) and high>self.best:
                low=max(self.best,high-min(768,high-self.best))
                saved=None
                while low<high and monotonic()<end_balance:
                    mid=(low+high)//2
                    ans=check_box(g,[q,q,h,h],mid,deadline=end_balance)
                    if ans['status']=='proved':high=mid;saved=ans
                    else:low=mid+1
                if saved:self.field.patch(saved)
        upper,q,h,alive=self.field.grid.peak()
        if not alive or monotonic()-start>=remaining:return
        self.field.last=(q,h)
        if self.contact is not None:
            budget=min(max(.05,remaining-(monotonic()-start)),.95+min(5.0,epoch*.065))
            extra=[p for p in self.pending[-250:] if p not in self.contact_seen]
            self.contact_seen.update(extra)
            row,physical=self.contact.quote(q,h,paths=extra,seconds=budget)
            if row:self.field.add(row)
            for p in physical:self.install(p,p)
        if monotonic()-start>=remaining:return
        # Route-sequence supports and dual station rents live on a single
        # resource field. The next support always challenges the current peak.
        best,q,h,nleft=self.field.grid.peak()
        if nleft and (epoch%3==0 or not self.contact):
            self.shape.add_paths(list(self.bank)[-150:])
            if len(self.shape.bank)>4500:
                old=list(self.shape.bank);self.shape.bank=dict.fromkeys(old[::3]+old[-1200:])
            before=len(self.shape.rows)
            self.shape._price_point(q,h,repeats,min(.65+min(1.5,.02*epoch),max(.05,remaining-(monotonic()-start))))
            for row in self.shape.rows[before:]:self.field.add(row)
        if epoch%2==1 and monotonic()-start<remaining:
            self.offer_paths(min(max(.1,remaining-(monotonic()-start)),1.45+min(8,.06*epoch)))
        if epoch%3==0 and epoch>=9 and monotonic()-start<remaining:
            self.refine(min(max(.05,remaining-(monotonic()-start)),2.0+.10*epoch))

    def refine(self,seconds):
        best,q,h,left=self.field.grid.peak()
        if left==0:return
        key=(q//14,h//92)
        tries=self.local_attempts.get(key,0)
        self.local_attempts[key]=tries+1
        frac=(.28,.10,.035,.012,.004)[min(4,tries//2)]
        target=max(self.best,best-max(1,min(int(frac*(best-self.best)),int(best*(.003 if tries%3 else .008)))))
        radius=(20,8,3,1,0)[min(4,tries//2)]
        q0,q1,h0,h1,npts=self.field.grid.hull(max(0,q-radius),min(self.field.s,q+radius),target)
        if not npts:return
        box=[q0,q1,h0,h1]
        # Crop around the maximizer if an active population interval is broad.
        dist=(115,64,35,12,0)[min(4,tries//2)]
        box[2]=max(box[2],h-dist);box[3]=min(box[3],h+dist)
        rows=self.field.lines
        status='open';basis='balance'
        finish=monotonic()+seconds
        if box[1]*box[3]-target<=max(160,box[1]//3):
            cert=check_box(self.g,box,target,deadline=min(finish,monotonic()+seconds*.14))
            if cert['status']=='proved':
                self.field.patch(cert)
                self.last_local=dict(box=box,target=target,kind='balance',status='proved')
                return
        directions=derive_envelope(box,rows,16)
        if directions['rays'] and tries%3==0:
            proof=certify_envelope_box(self.g,box,target,rows,seconds=seconds*.42,
                           seed_paths=list(self.bank)[-680:],rounds=3,max_routes=9000)
            status=proof['status'];basis='envelope'
            if 'oracle' in proof and proof['energy_bound']<best or status=='proved':
                self.field.patch(proof)
        if status!='proved' and monotonic()<finish:
            # All chosen supports constrain one and the same fleet. Including
            # fewer rows only weakens this local proof.
            scored=[(cap_at(line,q,h),j,doc) for j,(line,doc) in enumerate(rows.items()) if line[4]]
            use=[doc for _,_,doc in sorted(scored)[:min(72,32+tries*4)]]
            if use:
                ans=prove_box(self.g,box,target,use,max(.025,finish-monotonic()),
                              max_routes=min(200000,14000+1900*tries+12*self.epoch),
                              max_nodes=180000+4500*self.epoch)
                status=ans['status'];basis='pivot'
                if status=='proved':self.field.patch(ans['proof'])
        self.last_local=dict(box=box,target=target,points=npts,kind=basis,status=status)

    def upper(self):
        cap,q,h,alive=self.field.grid.peak()
        self.field.last=(q,h)
        return cap,(q,h),alive

    def proof(self,value):
        return self.field.proof(value)
