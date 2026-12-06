#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

using Int = std::int64_t;
using Wide = __int128_t;
struct Point {int q,h; Int cap;};
struct Grid {
    std::vector<Point> points;
    Int floor;
    Grid(int s,int h,Int cutoff):floor(cutoff) {
        for (int i=1;i<=s;++i) {
            const Int first=cutoff/i+1;
            for (Int j=first;j<=h;++j) points.push_back({i,int(j),Int(i)*j});
        }
    }
    template<class Fn> void trim(Fn fn) {
        std::size_t out=0;
        for (auto p:points) {
            fn(p);
            if (p.cap>floor) points[out++]=p;
        }
        points.resize(out);
    }
};
extern "C" {
void* grid_new(int q,int h,Int target) {try{return new Grid(q,h,target);}catch(...){return nullptr;}}
void grid_free(void* v){delete static_cast<Grid*>(v);}
void grid_floor(void* v,Int f){auto& g=*static_cast<Grid*>(v);g.floor=std::max(g.floor,f);g.trim([](Point&){});}
void grid_row(void* v,Int n,Int d,Int a,Int b,Int w,Int total) {
    auto& g=*static_cast<Grid*>(v);
    g.trim([&](Point& p){
        Wide diff=Wide(total)-Wide(a)*p.q-Wide(b)*p.h;
        if(diff<0) p.cap=0;
        else if(w>0){
            Wide z=(diff/w)*std::max(Wide(n)*p.h,Wide(d)*p.q)/(Wide(n)*d);
            if(z<p.cap)p.cap=Int(z);
        }
    });
}
void grid_box(void* v,int lo,int hi,int low,int high,Int bound) {
    static_cast<Grid*>(v)->trim([&](Point& p){if(p.q>=lo && p.q<=hi && p.h>=low && p.h<=high)
        p.cap=std::min(p.cap,bound);});
}
void grid_peak(void* v,Int* out) {
    auto& g=*static_cast<Grid*>(v);
    Int best=g.floor; int q=0,h=0;
    for(const auto& p:g.points) if(p.cap>best){best=p.cap;q=p.q;h=p.h;}
    out[0]=best;out[1]=q;out[2]=h;out[3]=g.points.size();
}
void grid_hull(void* v,int lo,int hi,Int target,Int* out) {
    auto& g=*static_cast<Grid*>(v);
    int qmin=hi+1,qmax=-1,hmin=std::numeric_limits<int>::max(),hmax=-1;
    Int cnt=0;
    for(const auto& p:g.points)if(p.cap>target && p.q>=lo && p.q<=hi){
        qmin=std::min(qmin,p.q);qmax=std::max(qmax,p.q);
        hmin=std::min(hmin,p.h);hmax=std::max(hmax,p.h);++cnt;
    }
    out[0]=qmin;out[1]=qmax;out[2]=hmin;out[3]=hmax;out[4]=cnt;
}
}
