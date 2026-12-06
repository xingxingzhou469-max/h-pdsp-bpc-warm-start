// Complete inclusive threshold catalogue. Shares the contact kernel's
// original-arc clock and suffix relaxation but never uses its top-route heap.
#include "core.cpp"
#include <set>

namespace {
struct Catalogue : Search {
    int* output = nullptr;
    int written = 0;
    int maximum = 0;
    std::set<vector<std::uint64_t>> profiles;

    bool new_profile() {
        vector<std::uint64_t> key(2);
        vector<Block> atoms;
        I stock=0;
        for (int j=0;j<len;++j) {
            const int v=seq[j];
            key[v/64]|=std::uint64_t(1)<<(v%64);
            stock+=s[v];
            if (!h[v]) continue;
            Block level{stock,h[v]};
            stock=0;
            while (!atoms.empty() && atoms.back().q*level.h>=level.q*atoms.back().h) {
                level.q+=atoms.back().q;
                level.h+=atoms.back().h;
                atoms.pop_back();
            }
            atoms.push_back(level);
        }
        for (const auto block: atoms) {
            key.push_back(block.q);
            key.push_back(block.h);
        }
        return profiles.insert(std::move(key)).second;
    }

    void enumerate(int vertex, int remaining, const State& state, I ub) {
        if (stopped || ub < threshold) return;
        if (++visited > work || ((visited & 127) == 1 && Clock::now() >= deadline)) {
            stopped = true;
            return;
        }
        marked[vertex] = true;
        seq[len++] = vertex;
        if (h[vertex] && inbound[vertex] <= remaining && value(state)-state.paid >= threshold
            && new_profile()) {
            if (written == maximum) {
                stopped = true;
            } else {
                auto* row = output+129*written++;
                row[0]=len;
                std::copy(seq,seq+len,row+1);
            }
        }
        for (auto edge: arcs[vertex]) {
            if (stopped) break;
            if (marked[edge.to] || remaining < edge.dt+inbound[edge.to]) continue;
            const State child=append(state,edge.to);
            const int room=remaining-edge.dt;
            enumerate(edge.to,room,child,upper(edge.to,vertex,room,child));
        }
        --len;
        marked[vertex]=false;
    }

    void collect() {
        prepare();
        for (int vertex=1;vertex<n && !stopped;++vertex) {
            if (!s[vertex] || outbound[vertex]+inbound[vertex]>limit) continue;
            const int room=limit-outbound[vertex];
            const State state=append({},vertex);
            enumerate(vertex,room,state,upper(vertex,0,room,state));
        }
    }
};
}

extern "C" int pivot_catalog(const int* prices,int tn,int td,int aa,int bb,int cc,
                             const int* dirs,int kdir,I threshold,I work,int milliseconds,
                             int maximum,I* info,int* output) {
    Catalogue search;
    search.rent=prices;
    search.mode=1;
    search.tn=tn;search.td=td;search.aa=aa;search.bb=bb;search.cc=cc;
    search.tangents=dirs;search.kdir=kdir;search.threshold=threshold;search.work=work;
    search.maximum=maximum;search.output=output;
    search.deadline=Clock::now()+std::chrono::milliseconds(milliseconds);
    search.collect();
    info[0]=search.visited;
    info[1]=!search.stopped;
    return search.written;
}

#include "pivot_budget.cpp"
