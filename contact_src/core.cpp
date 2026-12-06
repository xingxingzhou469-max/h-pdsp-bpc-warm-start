// Contact quote and beam proposals adapted from fleet-profile-pricing-20261202/pricing.cpp.
// Elementary route pricing with a non-backtracking time relaxation of every suffix.
// Numeric work is single-threaded. The independently implemented checker uses integers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
#include <numeric>

using std::vector;
using I = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr I bad = -(I(1)<<61);
struct Move { int to,dt; };
struct Label { I first=bad, second=bad; int next=-1; };
struct Entry {I weight; int len; int seq[128];};
static int n,limit,capacity;
static vector<int> s,h,service,travel,outbound,inbound;
static vector<vector<Move>> arcs;
struct TripleFee {int a,b,cost;};
static vector<vector<TripleFee>> fees;
static bool charge_triples=false;
extern "C" void set_triples(int m,const int* rows){
    fees.assign(n,{});charge_triples=m>0;
    for(int j=0;j<m;j++){
        const int* r=rows+4*j;
        for(int k=0;k<3;k++)fees[r[k]].push_back({r[(k+1)%3],r[(k+2)%3],r[3]});
    }
}
static int at(int i,int j){return i*n+j;}
extern "C" void setup(int size,int time,int cap,const int* stock,const int* pop,const int* serv,const int* road){
    n=size;limit=time;capacity=cap;
    s.assign(stock,stock+n);h.assign(pop,pop+n);service.assign(serv,serv+n);
    travel.assign(road,road+n*n);outbound.resize(n);inbound.resize(n); arcs.assign(n,{});
    for(int i=0;i<n;++i){outbound[i]=travel[at(0,i)]+service[i];inbound[i]=travel[at(i,0)];}
    // Successive shortest-path relaxations cover any number of zero-action
    // stations before the first pickup or after the last delivery.
    for(int pass=1;pass<n;++pass){
        bool changed=false;
        for(int k=1;k<n;++k)for(int i=1;i<n;++i){
            int forward=outbound[k]+travel[at(k,i)]+service[i];
            int backward=travel[at(i,k)]+service[k]+inbound[k];
            if(forward<outbound[i]){outbound[i]=forward;changed=true;}
            if(backward<inbound[i]){inbound[i]=backward;changed=true;}
        }
        if(!changed)break;
    }
    for(int i=1;i<n;++i)for(int j=1;j<n;++j)if(i!=j && outbound[i]+travel[at(i,j)]+service[j]+inbound[j]<=limit)
        arcs[i].push_back({j,travel[at(i,j)]+service[j]});
}
struct Block {I q,h;};
static I rootover(I a){
    I b=std::sqrt((long double)a);
    while(b*b<a)++b;
    while(b>0 && (b-1)*(b-1)>=a)--b;
    return b;
}
struct Search {
    const int *rent, *tangents;
    int kdir,scale,mode,tn,td;
    // In linear mode the price is aa*s + bb*h + cc*D(t)*td.
    I aa,bb,cc;
    I threshold,best=0,visited=0,work,untested=0;
    int keep,count=0, seq[129]{}, len=0;
    bool marked[129]{};
    vector<vector<I>> gain;
    vector<vector<Label>> suffix;
    vector<Entry> pool;
    Clock::time_point deadline = Clock::time_point::max();
    bool stopped=false;
    struct State { I q,h,stock,delivered,load,paid; };
    I value(const State &z) {
        if(mode==2) return aa*z.q+bb*z.h+cc*std::min(z.q*td,z.h*tn);
        if(mode==1) return aa*z.q+bb*z.h+cc*z.delivered;
        Block b[128];
        int m=0; I pending=0;
        for(int k=0;k<len;k++){
            int x=seq[k];pending+=s[x];
            if(h[x]){
                b[m++]={pending,h[x]};pending=0;
                while(m>=2 && b[m-2].q*b[m-1].h>b[m-1].q*b[m-2].h){
                    b[m-2].q+=b[m-1].q;b[m-2].h+=b[m-1].h;--m;
                }
            }
        }
        I N=0,H=0;
        for(int i=m-1;i>=0;i--){N+=b[i].q*(b[i].h+2*H);H+=b[i].h;}
        return rootover(I(scale)*scale*N);
    }
    void prepare(){
        gain.assign(kdir, vector<I>(n));suffix.resize(kdir);
        for(int k=0;k<kdir;k++){
            int p=tangents[k];
            for(int j=1;j<n;j++){
                if(mode) {
                    // Relax the future clip via a convex combination of the
                    // remaining available goods and outlet capacity.
                    I mix=I(p)*s[j]*td+I(256-p)*h[j]*tn;
                    gain[k][j]=aa*s[j]+bb*h[j]+(cc*mix+255)/256-rent[j];
                } else {
                    I num=I(scale)*(65536LL*s[j]+I(p)*p*h[j]),den=512LL*p;
                    gain[k][j]=(num+den-1)/den-rent[j];
                }
            }
            auto &d=suffix[k];d.assign((limit+1)*n,{});
            for(int t=0;t<=limit;t++)for(int i=1;i<n;i++){
                Label a;
                if(h[i] && inbound[i]<=t){a.first=0;a.next=0;}
                for(auto e:arcs[i])if(e.dt<=t){
                    auto &f=d[(t-e.dt)*n+e.to];I y=(f.next==i ? f.second:f.first);
                    if(y==bad)continue;
                    y+=gain[k][e.to];
                    if(y>a.first){a.second=a.first;a.first=y;a.next=e.to;}
                    else if(y>a.second)a.second=y;
                }
                d[t*n+i]=a;
            }
        }
    }
    I upper(int i,int prev,int remaining,const State&z) const {
        I ub=std::numeric_limits<I>::max();
        for(int k=0;k<kdir;k++){
            auto &f=suffix[k][remaining*n+i];
            I rest=f.next==prev && prev>0?f.second:f.first;
            if(rest==bad)return bad;
            I p=tangents[k], prefix;
            if(mode){
                // Future clipped deliveries <= both future outlet capacity
                // and carried load + future supply; its priced carrying term
                // is capped by the actual present load.
                if(mode==2)prefix=aa*z.q+bb*z.h+(cc*(p*z.q*td+(256-p)*z.h*tn)+255)/256;
                else prefix=aa*z.q+bb*z.h+cc*z.delivered+(cc*p*z.load+255)/256;
            } else {
                I num=I(scale)*(65536LL*z.q+p*p*z.h),den=512*p;
                prefix=(num+den-1)/den;
            }
            ub=std::min(ub,prefix-z.paid+rest);
        }
        return ub;
    }
    State append(State z,int i){
        z.q+=s[i];z.h+=h[i];z.paid+=rent[i];
        if(charge_triples)for(auto fee:fees[i])
            if(marked[fee.a]!=marked[fee.b])z.paid+=fee.cost;
        if(mode){
            if(s[i]) z.load=std::min(I(capacity)*td,z.load+I(s[i])*td);
            if(h[i]){I x=std::min(z.load,I(h[i])*tn); z.delivered+=x;z.load-=x;}
        }
        return z;
    }
    void record(I value){
        if(value>best)best=value;
        if(keep==0 || value<threshold)return;
        // Distinct orderings are useful, but a huge tie at one value is not.
        Entry e{value,len,{}};std::copy(seq,seq+len,e.seq);
        auto cmp=[](const Entry &a,const Entry &b){return a.weight>b.weight;};
        if(int(pool.size())<keep){pool.push_back(e);std::push_heap(pool.begin(),pool.end(),cmp);}
        else if(value>pool[0].weight){std::pop_heap(pool.begin(),pool.end(),cmp);pool.back()=e;std::push_heap(pool.begin(),pool.end(),cmp);}
    }
    void visit(int i,int remaining,const State&z,I ub){
        if(ub<=threshold)return;
        ++visited;
        if(stopped || visited>work || ((visited & 127) == 1 && Clock::now() >= deadline)){
            stopped=true;untested=std::max(untested,ub);return;
        }
        seq[len++]=i;marked[i]=true;
        if(h[i] && inbound[i]<=remaining)record(value(z)-z.paid);
        struct Child {I upper;int node,time;State val;};
        Child children[128];int cnt=0;
        I cut=threshold;
        if(keep==0)cut=std::max(cut,best);
        else if(keep && int(pool.size())==keep)cut=std::max(cut,pool[0].weight);
        for(auto e:arcs[i])if(!marked[e.to] && remaining>=e.dt+inbound[e.to]){
            State child=append(z,e.to);
            I b=upper(e.to,i,remaining-e.dt,child);
            if(b>cut) children[cnt++]={b,e.to,remaining-e.dt,child};
        }
        std::sort(children,children+cnt,[](const Child &a,const Child &b){return a.upper>b.upper;});
        for(int j=0;j<cnt;j++){
            auto &v=children[j];
            if(keep==0 && v.upper<=best)break;
            if(keep && int(pool.size())==keep && v.upper<=pool[0].weight)break;
            visit(v.node,v.time,v.val,v.upper);
        }
        marked[i]=false;--len;
    }
    void run(){
        prepare();
        struct First{I upper;int i;State z;};vector<First> starts;
        for(int i=1;i<n;++i)if(s[i] && outbound[i]+inbound[i]<=limit){
            State z=append({},i);starts.push_back({upper(i,0,limit-outbound[i],z),i,z});
        }
        std::sort(starts.begin(),starts.end(),[](auto &a,auto &b){return a.upper>b.upper;});
        for(auto &f:starts)visit(f.i,limit-outbound[f.i],f.z,f.upper);
    }
};
extern "C" int quote(const int* prices,int scale,int mode,int tn,int td,int aa,int bb,int cc,
                     const int* dirs,int kdir,std::int64_t cut,std::int64_t work,int milliseconds,int keep,
                     std::int64_t* info,int* routes){
    Search g{};g.rent=prices;g.scale=scale;g.mode=mode;g.tn=tn;g.td=td;g.aa=aa;g.bb=bb;g.cc=cc;
    g.tangents=dirs;g.kdir=kdir;g.threshold=cut;g.work=work;g.keep=keep;
    g.deadline=Clock::now()+std::chrono::milliseconds(milliseconds);
    g.run();
    info[0]=g.visited;info[1]=g.best;
    info[2]=std::max({g.best,cut,g.untested});
    info[3]=!g.stopped;
    int row=0;
    for(const auto &e:g.pool){
        routes[row*129]=e.len;
        std::copy(e.seq,e.seq+e.len,routes+row*129+1);++row;
    }
    return row;
}

struct BeamCell {
    I q=0,h=0,flow=0,load=0,paid=0;
    std::uint64_t mask[2]{};
    int prev=-1;
    double heuristic=-1.e90;
};
extern "C" int columns(const int* rent,int scale,int mode,int tn,int td,int aa,int bb,int cc,
                       double mid,int variant,int* routes,int keep){
    int phases=variant%2+1, stride=n*phases;
    vector<BeamCell> table((limit+1)*stride);
    auto step=[&](const BeamCell& st,int pos,int j,int time){
        BeamCell z=st;z.q+=s[j];z.h+=h[j];z.paid+=rent[j];z.prev=pos;
        if(charge_triples)for(auto fee:fees[j]){
            auto was=[&](int i){return (st.mask[i/64]>>(i%64))&1;};
            if(was(fee.a)!=was(fee.b))z.paid+=fee.cost;
        }
        z.mask[j/64]|=std::uint64_t(1)<<(j%64);
        if(s[j])z.load=std::min(I(capacity)*td,z.load+I(s[j])*td);
        else if(h[j]){I delta=std::min(z.load,I(h[j])*tn);z.flow+=delta;z.load-=delta;}
        int phase=phases==1?0:int(z.q>mid*z.h);
        // Smooth the unbalanced early prefixes before the first delivery.
        double pad=std::max(1.,double(limit-time)*.16);
        double reward=mode ? aa*z.q+bb*z.h+cc*(z.flow+(.25+.125*(variant%5))*z.load)
                           : scale*(std::sqrt((z.q+pad)*(z.h+pad/mid))-pad/std::sqrt(mid));
        z.heuristic=reward-z.paid;
        auto &old=table[time*stride+j*phases+phase];
        if(z.heuristic>old.heuristic)old=z;
    };
    BeamCell start;
    for(int i=1;i<n;++i)if(s[i] && outbound[i]+inbound[i]<=limit)step(start,-1,i,outbound[i]);
    vector<std::pair<double,int>> terminal;
    for(int t=0;t<=limit;++t)for(int i=1;i<n;++i)for(int k=0;k<phases;k++){
        int ix=t*stride+i*phases+k;
        const auto &v=table[ix];if(v.heuristic< -1.e80)continue;
        if(h[i] && t+inbound[i]<=limit){
            double w=mode?aa*v.q+bb*v.h+cc*v.flow:scale*std::sqrt(double(v.q)*v.h);
            terminal.push_back({w-v.paid,ix});
        }
        for(auto e:arcs[i])if(t+e.dt+inbound[e.to]<=limit && !(v.mask[e.to/64]>>(e.to%64)&1))
            step(v,ix,e.to,t+e.dt);
    }
    std::sort(terminal.rbegin(),terminal.rend());
    int per=std::max(2,keep/40),out=0;vector<int> by(n);
    for(auto [price,ix]:terminal){
        int end=(ix%stride)/phases;if(by[end]>=per)continue;
        ++by[end];int* row=routes+129*out;
        int length=0;
        for(int cur=ix;cur>=0;cur=table[cur].prev)row[++length]=(cur%stride)/phases;
        row[0]=length;std::reverse(row+1,row+1+length);
        if(++out>=keep)break;
    }
    return out;
}

