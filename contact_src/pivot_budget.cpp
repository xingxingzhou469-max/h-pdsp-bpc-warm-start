// Exact repeated box-wage arithmetic for contact_pivot.
#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

namespace pivot {
using I=std::int64_t;
using U=std::uint64_t;
using W=__int128_t;

struct Site { int vertex; I amount, rent; };
struct Tax { U lo, hi; I rent; };
struct Line {
    I n,d,a,b,c,cap;
    std::array<std::vector<Site>,3> orders;
    std::vector<Tax> taxes;
};
using Book=std::vector<Line>;

bool free_site(int v,U lo,U hi) { return v<64 ? (lo>>v)&1 : (hi>>(v-64))&1; }

I room_rent(const Line& row,U lo,U hi,I q,I h) {
    I total=0;
    for (auto at:row.orders[2]) if(free_site(at.vertex,lo,hi)) total+=at.rent;
    const I capacity[]={q,h};
    W num[2]={0,0}, den[2]={1,1};
    for(int side=0;side<2;++side) {
        I room=capacity[side];
        for(auto at:row.orders[side]) {
            if(!room) break;
            if(!free_site(at.vertex,lo,hi)) continue;
            if(at.amount<=room) {
                total+=at.rent;
                room-=at.amount;
            } else {
                num[side]=W(room)*at.rent;
                den[side]=at.amount;
                break;
            }
        }
    }
    return total + I((num[0]*den[1]+num[1]*den[0])/(den[0]*den[1]));
}

I need(const Line& row,I ql,I qh,I hl,I hh,I q,I h,I wage,U lo,U hi,I target) {
    const W product=W(target+1)*row.n*row.d;
    const W divisor=std::max(W(row.n)*hh,W(row.d)*qh);
    const W required=(product+divisor-1)/divisor;
    I fees=0;
    for(auto fee: row.taxes)
        if(__builtin_popcountll(fee.lo&lo)+__builtin_popcountll(fee.hi&hi)>=2) fees+=fee.rent;
    return I(row.c*required+std::min(W(row.a)*ql,W(row.a)*qh)
             +std::min(W(row.b)*hl,W(row.b)*hh)-wage-room_rent(row,lo,hi,qh-q,hh-h)-fees);
}
}  // namespace pivot

extern "C" void* pivot_budget_new(int count,const std::int64_t* data) {
    using namespace pivot;
    auto* state=new Book;
    state->reserve(count);
    for(int j=0;j<count;++j) {
        Line row{};
        row.n=*data++;row.d=*data++;row.a=*data++;row.b=*data++;row.c=*data++;row.cap=*data++;
        for(auto& order: row.orders) {
            const I n=*data++;
            for(I k=0;k<n;++k) {
                auto vertex=int(*data++);
                auto amount=*data++;
                auto rent=*data++;
                order.push_back({vertex,amount,rent});
            }
        }
        const I len=*data++;
        for(I k=0;k<len;++k) {
            U lo=0,hi=0;
            for(int i=0;i<3;++i) {
                int v=int(*data++);
                if(v<64)lo|=U(1)<<v;else hi|=U(1)<<(v-64);
            }
            row.taxes.push_back({lo,hi,*data++});
        }
        state->push_back(std::move(row));
    }
    return state;
}

extern "C" void pivot_budget_free(void* ptr) { delete static_cast<pivot::Book*>(ptr); }

extern "C" int pivot_budget_need(void* ptr,const std::int64_t* box,std::int64_t q,std::int64_t h,
                                const std::int64_t* gross,std::uint64_t lo,std::uint64_t hi,
                                int slots,std::int64_t target,int pieces,const int* order,
                                int anchor,std::int64_t anchor_cap,std::int64_t* out) {
    using namespace pivot;
    const auto& book=*static_cast<Book*>(ptr);
    std::vector<I> delta(book.size());
    bool any=false;
    for(int x=0;x<pieces;++x) {
        const I qlo=box[0]+(box[1]-box[0]+1)*x/pieces;
        const I qhi=box[0]+(box[1]-box[0]+1)*(x+1)/pieces-1;
        if(qhi<qlo) continue;
        for(int y=0;y<pieces;++y) {
            const I hlo=box[2]+(box[3]-box[2]+1)*y/pieces;
            const I hhi=box[2]+(box[3]-box[2]+1)*(y+1)/pieces-1;
            if(hhi<hlo || W(qhi)*hhi<=target) continue;
            std::size_t j=0;
            for(;j<book.size();++j) {
                const int at=order[j];
                const auto& row=book[at];
                const I cap=(at==anchor ? std::min(slots*row.cap,anchor_cap) : slots*row.cap);
                const I needed=need(row,qlo,qhi,hlo,hhi,q,h,gross[at],lo,hi,target);
                if(needed>cap)break;
                delta[at]=needed;
            }
            if(j==book.size()) {
                for(std::size_t k=0;k<book.size();++k)out[k]=any?std::min(out[k],delta[k]):delta[k];
                any=true;
            }
        }
    }
    return any;
}
