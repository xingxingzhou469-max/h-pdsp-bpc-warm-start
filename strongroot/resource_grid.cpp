#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

using Int = std::int64_t;
using Wide = __int128_t;
struct Point {int q,h; Int cap;};
static_assert(sizeof(Point) == 16);
constexpr Int point_limit = 25'000'000;
constexpr Int byte_limit = 400'000'000;
constexpr Int row_limit = Int{1} << 48;
struct Grid {
    std::vector<Point> points;
    Int floor;
    Grid(int s,int h,Int cutoff):floor(cutoff) {
        if (!s || !h || cutoff >= Int(s)*h) return;
        Int count = 0;
        const Int start = cutoff/h+1;
        for (Int i=start;i<=s;++i) count += h-cutoff/i;
        points.reserve(count);
        for (Int i=start;i<=s;++i) {
            for (Int j=cutoff/i+1;j<=h;++j) points.push_back({int(i),int(j),i*j});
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
void* grid_new(Int q,Int h,Int target) {
    if (q < 0 || h < 0 || q > std::numeric_limits<int>::max() ||
        h > std::numeric_limits<int>::max() || target < 0 ||
        q*h > point_limit || q*h > byte_limit/Int(sizeof(Point))) return nullptr;
    try { return new Grid(int(q),int(h),target); }
    catch (...) { return nullptr; }
}
void grid_free(void* v){delete static_cast<Grid*>(v);}
void grid_floor(void* v,Int f){auto& g=*static_cast<Grid*>(v);g.floor=std::max(g.floor,f);g.trim([](Point&){});}
int grid_row(void* v,Int n,Int d,Int a,Int b,Int w,Int total) {
    for (Int x : {n,d,a,b,w,total}) if (x <= -row_limit || x >= row_limit) return 0;
    if (n <= 0 || d <= 0 || w < 0) return 0;
    auto& g=*static_cast<Grid*>(v);
    g.trim([&](Point& p){
        Wide diff=Wide(total)-Wide(a)*p.q-Wide(b)*p.h;
        if(diff<0) p.cap=0;
        else if(w>0){
            const Wide multiplier = std::max(Wide(n)*p.h,Wide(d)*p.q);
            const Wide denominator = Wide(n)*d;
            const Wide slack = diff/w;
            // Compare before multiplying. A retained product fits below
            // point_limit * (row_limit-1)^2, which fits in signed Wide.
            if (slack <= (Wide(p.cap)*denominator-1)/multiplier)
                p.cap = Int(slack*multiplier/denominator);
        }
    });
    return 1;
}
void grid_peak(void* v,Int* out) {
    auto& g=*static_cast<Grid*>(v);
    Int best=g.floor; int q=0,h=0;
    for(const auto& p:g.points) if(p.cap>best){best=p.cap;q=p.q;h=p.h;}
    out[0]=best;out[1]=q;out[2]=h;out[3]=g.points.size();
}
}
