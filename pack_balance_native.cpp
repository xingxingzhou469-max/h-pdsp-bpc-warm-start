// Quota assignment and cycle editing adapted from the prior publicly tested local
// construct.cpp. This file omits that project's solver and all stored solutions.
// Find one physical realization of specified (stock, population) totals.
// All feasibility checks use actual directed arcs and integer-scaled loads.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

using std::vector;
using i64 = std::int64_t;

struct Builder {
    int n, k, capacity;
    const int *arc, *service, *stock, *pop, *target_s, *target_h;
    std::mt19937 rng;
    vector<int> center;
    vector<vector<int>> groups;

    int dist(int i, int j) const { return arc[i*n+j]; }
    int sym(int i, int j) const { return dist(i,j)+dist(j,i); }
    int draw(int m) { return std::uniform_int_distribution<int>(0, m-1)(rng); }

    void centers() {
        center.push_back(1+draw(n-1));
        while (int(center.size()) < k) {
            vector<double> weights(n);
            for (int i=1; i<n; ++i) {
                int near = std::numeric_limits<int>::max();
                for (int c:center) near=std::min(near,sym(i,c));
                weights[i]=double(near)*near;
            }
            int j=std::discrete_distribution<int>(weights.begin()+1,weights.end())(rng)+1;
            if (std::find(center.begin(),center.end(),j)!=center.end()) {
                for (j=1; std::find(center.begin(),center.end(),j)!=center.end(); ++j) {}
            }
            center.push_back(j);
        }
    }

    // Exact subset-sum suffixes prune a bounded search for a geographically close
    // allocation. The visit limit affects finding witnesses only.
    bool partition(const int *weight, const int *quota) {
        vector<int> nodes;
        for (int i=1;i<n;++i) if (weight[i]>0) nodes.push_back(i);
        if (int(nodes.size())<k) return false;
        vector<vector<std::pair<int,int>>> choices(n);
        vector<int> priority(n);
        for (int i:nodes) {
            for (int j=0;j<k;++j)
                choices[i].emplace_back(10*sym(i,center[j])+draw(1+2*sym(i,0)),j);
            std::sort(choices[i].begin(), choices[i].end());
            priority[i] = (k==1 ? 0 : choices[i][1].first-choices[i][0].first)+draw(24);
        }
        std::stable_sort(nodes.begin(),nodes.end(),[&](int i,int j){return priority[i]>priority[j];});
        if (weight==stock && draw(2)==0)
            std::stable_sort(nodes.begin(),nodes.end(),[&](int i,int j){return weight[i]>weight[j];});
        int maxq=*std::max_element(quota,quota+k);
        int words=1+maxq/64, m=int(nodes.size());
        vector<vector<std::uint64_t>> suffix(m+1,vector<std::uint64_t>(words));
        suffix[m][0]=1;
        for (int i=m-1;i>=0;--i) {
            int a=weight[nodes[i]], whole=a/64, bits=a%64;
            suffix[i]=suffix[i+1];
            for (int j=whole;j<words;++j) {
                suffix[i][j] |= suffix[i+1][j-whole]<<bits;
                if (bits && j>whole) suffix[i][j] |= suffix[i+1][j-whole-1]>>(64-bits);
            }
        }
        vector<int> left(quota,quota+k), owner(m);
        int visits=0;
        auto dfs = [&](auto &&self,int i)->bool {
            if (++visits>5000) return false;
            if (i==m) return true;
            for (int x:left) if (((suffix[i][x/64]>>(x%64))&1)==0) return false;
            int value=weight[nodes[i]];
            for (auto entry:choices[nodes[i]]) {
                int j=entry.second;
                if (left[j]<value) continue;
                left[j]-=value;
                owner[i]=j;
                if (self(self,i+1)) return true;
                left[j]+=value;
                if (visits>5000) return false;
            }
            return false;
        };
        if (!dfs(dfs,0)) return false;
        for (int i=0;i<m;++i) groups[owner[i]].push_back(nodes[i]);
        return true;
    }

    int cycle_cut(const vector<int>& cycle, int s, int h, vector<int>& path) const {
        const int m=int(cycle.size());
        vector<i64> pref(m+1);
        int base=0;
        for (int i=0;i<m;++i) {
            int a=cycle[i], b=cycle[(i+1)%m];
            base+=service[a]+dist(a,b);
            pref[i+1]=pref[i]+i64(h)*stock[a]-i64(s)*pop[a];
        }
        auto bounds=std::minmax_element(pref.begin(),pref.end());
        if (pref.back()!=0 || *bounds.second-*bounds.first>i64(capacity)*h)
            return std::numeric_limits<int>::max()/4;
        int best=std::numeric_limits<int>::max(), at=0;
        for (int i=0;i<m;++i) if (pref[i]==*bounds.first) {
            int b=cycle[i], a=cycle[(i+m-1)%m];
            int value=base-dist(a,b)+dist(a,0)+dist(0,b);
            if (value<best) {best=value; at=i;}
        }
        path=cycle;
        std::rotate(path.begin(),path.begin()+at,path.end());
        return best;
    }

    bool feasible(const vector<int>& path,int s,int h) const {
        i64 load=0;
        for (int v:path) {
            load+=i64(h)*stock[v]-i64(s)*pop[v];
            if (load<0 || load>i64(capacity)*h) return false;
        }
        return load==0;
    }

    int shorten(vector<int>& path,int time,int s,int h) {
        // A directional Or-opt move preserves all the internal arcs of the block.
        // A reversal instead needs to price every reversed directed internal arc.
        int m=int(path.size());
        auto at=[&](int i){return i<0 || i>=m ? 0:path[i];};
        for (int pass=0;pass<18;++pass) {
            int gain=0;
            vector<int> replacement;
            for (int i=0;i<m;++i) {
                for (int j=i;j<std::min(i+3,m);++j) {
                    int a=at(i-1),f=at(i),l=at(j),b=at(j+1);
                    int removed=dist(a,f)+dist(l,b)-dist(a,b);
                    for (int c=-1;c<m;++c) {
                        if (c>=i-1 && c<=j) continue;
                        int v=at(c),w=at(c+1);
                        int saved=removed+dist(v,w)-dist(v,f)-dist(l,w);
                        if (saved<=gain) continue;
                        vector<int> cand=path;
                        if (c<i) std::rotate(cand.begin()+c+1,cand.begin()+i,cand.begin()+j+1);
                        else std::rotate(cand.begin()+i,cand.begin()+j+1,cand.begin()+c+1);
                        if (feasible(cand,s,h)) {gain=saved;replacement=std::move(cand);}
                    }
                }
                int reversed=0;
                for (int j=i+1;j<m;++j) {
                    reversed+=dist(at(j-1),at(j))-dist(at(j),at(j-1));
                    int saved=reversed+dist(at(i-1),at(i))+dist(at(j),at(j+1))
                              -dist(at(i-1),at(j))-dist(at(i),at(j+1));
                    if (saved<=gain) continue;
                    vector<int> cand=path;
                    std::reverse(cand.begin()+i,cand.begin()+j+1);
                    if (feasible(cand,s,h)) {gain=saved;replacement=std::move(cand);}
                }
            }
            if (!gain) break;
            path=std::move(replacement);
            time-=gain;
        }
        return time;
    }

    int route(vector<int>& nodes,int s,int h,int T) {
        std::shuffle(nodes.begin(),nodes.end(),rng);
        vector<int> cycle{nodes.back()};
        nodes.pop_back();
        for (int v:nodes) {
            int best=std::numeric_limits<int>::max(), at=0, m=int(cycle.size());
            for (int i=0;i<m;++i) {
                int a=cycle[i], b=cycle[(i+1)%m];
                int delta=sym(a,v)+sym(v,b)-sym(a,b);
                if (delta<best) {best=delta; at=i+1;}
            }
            cycle.insert(cycle.begin()+at,v);
        }
        int m=int(cycle.size());
        for (bool change=true; change;) {
            change=false;
            for (int i=0;i<m;++i) for (int j=i+2;j<m;++j) {
                int a=cycle[i],b=cycle[i+1],c=cycle[j],d=cycle[(j+1)%m];
                if (sym(a,c)+sym(b,d)<sym(a,b)+sym(c,d)) {
                    std::reverse(cycle.begin()+i+1,cycle.begin()+j+1);
                    change=true;
                }
            }
        }
        vector<int> path,other;
        int time=cycle_cut(cycle,s,h,path);
        std::reverse(cycle.begin(),cycle.end());
        int rev=cycle_cut(cycle,s,h,other);
        if (rev<time) {time=rev; path=other;}
        if (time>T) {
            // Retest the depot cut after a two-edge move. Both directed orientations
            // are evaluated in the first pass above.
            for (int pass=0;pass<2 && time>T;++pass) {
                if (!path.empty()) cycle=path;
                int old=time;
                for (int i=0;i<m && time>T;++i)
                    for (int j=i+1;j<m && time>T;++j) {
                        std::reverse(cycle.begin()+i,cycle.begin()+j+1);
                        int val=cycle_cut(cycle,s,h,other);
                        if (val<time) {time=val; path=other;}
                        std::reverse(cycle.begin()+i,cycle.begin()+j+1);
                    }
                if (old==time) break;
            }
        }
        if (!path.empty()) time=shorten(path,time,s,h);
        nodes=path.empty()?cycle:path;
        return time;
    }

    int proximity(int v,const vector<int>& group) const {
        int first=sym(v,0), second=first;
        for (int u:group) if (u!=v) {
            int d=sym(u,v);
            if (d<first) {second=first;first=d;}
            else if (d<second) second=d;
        }
        return first+second;
    }

    // Reassign two bins at a time at an exactly unchanged stock or population
    // subtotal. Thus every accepted spatial repair retains its certified score.
    void exchange(int a,int b,const int *weight,int quota,double wa,double wb) {
        vector<int> items,keep_a,keep_b;
        for (int u:groups[a]) (weight[u]?items:keep_a).push_back(u);
        for (int u:groups[b]) (weight[u]?items:keep_b).push_back(u);
        std::shuffle(items.begin(),items.end(),rng);
        int count=int(items.size());
        const double inf=1e50;
        vector<double> cost(quota+1,inf);
        cost[0]=0;
        vector<unsigned char> take((count+1)*(quota+1));
        double noise=(1+draw(15))/10.0;
        int total=0;
        for (int i=1;i<=count;++i) {
            int u=items[i-1], w=weight[u];
            double da=service[u]+0.30*proximity(u,groups[a]);
            double db=service[u]+0.30*proximity(u,groups[b]);
            double delta=wa*da-wb*db + noise*(draw(201)-100)*0.01*(da+db);
            total=std::min(quota,total+w);
            for (int v=total;v>=w;--v) if (cost[v-w]<inf/2 && cost[v-w]+delta<cost[v]) {
                cost[v]=cost[v-w]+delta;
                take[i*(quota+1)+v]=1;
            }
        }
        if (cost[quota]==inf) return;
        int v=quota;
        for (int i=count;i;--i) {
            int u=items[i-1];
            if (take[i*(quota+1)+v]) {keep_a.push_back(u);v-=weight[u];}
            else keep_b.push_back(u);
        }
        groups[a]=std::move(keep_a);
        groups[b]=std::move(keep_b);
    }

    int repair(vector<int> times,int T) {
        auto merit=[T](int t) {
            double v=std::min(t,4*T), over=std::max(0.0,v-T);
            return over*over+0.015*v*v;
        };
        auto best_groups=groups;
        int best=*std::max_element(times.begin(),times.end());
        double best_score=0;
        for (int t:times) best_score+=merit(t);
        for (int turn=0;turn<80;++turn) {
            int a=int(std::max_element(times.begin(),times.end())-times.begin());
            if (times[a]<=T) return times[a];
            int b=(a+1+draw(k-1))%k;
            auto olda=groups[a], oldb=groups[b];
            double strength=(1+draw(5))*3.0;
            double wa=std::max(0.3,1+strength*(double(std::min(times[a],2*T))/T-1));
            double wb=std::max(0.3,1+strength*(double(std::min(times[b],2*T))/T-1));
            int role=draw(4);
            if (role!=0) exchange(a,b,pop,target_h[a],wa,wb);
            if (role<=1) exchange(a,b,stock,target_s[a],wa,wb);
            int ta=route(groups[a],target_s[a],target_h[a],T);
            int tb=route(groups[b],target_s[b],target_h[b],T);
            double improvement=merit(times[a])+merit(times[b])-merit(ta)-merit(tb);
            if (improvement>=0 || (draw(12)==0 && improvement>-0.007*T*T)) {
                times[a]=ta;
                times[b]=tb;
                double score=0;
                for (int t:times) score+=merit(t);
                if (score<best_score) {
                    best_score=score;
                    best=*std::max_element(times.begin(),times.end());
                    best_groups=groups;
                }
            } else {groups[a]=std::move(olda);groups[b]=std::move(oldb);}
        }
        groups=std::move(best_groups);
        return best;
    }
};

extern "C" int construct(int n,int k,int capacity,int T,const int *arc,const int *svc,
                         const int *stock,const int *pop,const int *s,const int *h,
                         unsigned seed,int mode,int *order,int *lengths) {
    Builder b{n,k,capacity,arc,svc,stock,pop,s,h,std::mt19937(seed),{},vector<vector<int>>(k)};
    int off=0, worst=0;
    if (mode==2) {
        for (int j=0;j<k;++j) {
            b.groups[j].assign(order+off,order+off+lengths[j]);
            off+=lengths[j];
        }
        off=0;
    } else {
        b.centers();
        if (!b.partition(stock,s) || !b.partition(pop,h)) return -1;
    }
    bool refine=mode!=0 && k>=2;
    vector<int> times(k);
    for (int j=0;j<k;++j) {
        times[j]=b.route(b.groups[j],s[j],h[j],T);
        worst=std::max(worst,times[j]);
    }
    if (worst>T && refine) worst=b.repair(times,T);
    for (int j=0;j<k;++j) {
        lengths[j]=int(b.groups[j].size());
        for (int node:b.groups[j]) order[off++]=node;
    }
    return worst;
}

extern "C" int reorder_quota(int n, int count, int capacity, int limit, const int *arc,
                             const int *service, const int *stock, const int *pop,
                             int q, int h, int width, int *path) {
    if (count < 2 || count > 52) return -1;
    struct State {
        std::uint64_t mask = 0;
        int elapsed = 0, bound = 0, last = 0;
        i64 load = 0;
        std::array<unsigned char, 52> order{};
    };
    std::vector<int> nodes{0};
    nodes.insert(nodes.end(), path, path + count);
    std::vector<int> out(count + 1), in(count + 1);
    auto time = [&](int u, int v) { return arc[n * nodes[u] + nodes[v]]; };
    for (int u = 0; u <= count; ++u) {
        out[u] = std::numeric_limits<int>::max();
        in[u] = out[u];
        for (int v = 0; v <= count; ++v) if (u != v) {
            out[u] = std::min(out[u], time(u,v));
            in[u] = std::min(in[u], time(v,u));
        }
    }
    std::vector<State> beam(1);
    const std::uint64_t all = ((std::uint64_t(1) << (count + 1)) - 1) ^ 1;
    for (int d = 0; d < count; ++d) {
        std::vector<State> next;
        std::unordered_map<std::uint64_t, std::size_t> states;
        for (const auto &p : beam) {
            for (std::uint64_t avail = all & ~p.mask; avail; avail &= avail - 1) {
                const int v = __builtin_ctzll(avail);
                const int i = nodes[v];
                const i64 load = p.load + i64(h)*stock[i] - i64(q)*pop[i];
                if (load < 0 || load > i64(h)*capacity) continue;
                const int elapsed = p.elapsed + time(p.last,v) + service[i];
                if (elapsed > limit) continue;
                const std::uint64_t mask = p.mask | (std::uint64_t(1) << v);
                if (d + 1 == count) {
                    if (load || elapsed + time(v,0) > limit) continue;
                    for (int j = 0; j < d; ++j) path[j] = nodes[p.order[j]];
                    path[d] = i;
                    return elapsed + time(v,0);
                }
                int left = limit, so = 0, si = in[0], work = 0;
                for (std::uint64_t rest = all & ~mask; rest; rest &= rest - 1) {
                    const int u = __builtin_ctzll(rest);
                    left = std::min(left,time(v,u));
                    work += service[nodes[u]];
                    so += out[u];
                    si += in[u];
                }
                const int bound = elapsed + work + std::max(left + so, si);
                if (bound > limit) continue;
                const auto key = (mask << 6) | v;
                const auto slot = states.emplace(key, next.size());
                if (!slot.second && next[slot.first->second].elapsed <= elapsed) continue;
                State updated{mask,elapsed,bound,v,load,p.order};
                updated.order[d] = v;
                if (slot.second) next.push_back(updated);
                else next[slot.first->second] = updated;
            }
        }
        if (next.empty()) return -1;
        const auto better = [](const auto &a, const auto &b) {
            if (a.bound != b.bound) return a.bound < b.bound;
            if (a.elapsed != b.elapsed) return a.elapsed < b.elapsed;
            return a.mask < b.mask || (a.mask == b.mask && a.last < b.last);
        };
        if (int(next.size()) > width) {
            std::nth_element(next.begin(), next.begin()+width, next.end(), better);
            next.resize(width);
        }
        beam = std::move(next);
    }
    return -1;
}

