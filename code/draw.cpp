// Serial sampler for uniform loopless directed regular graphs.
// The Python caller checks n,k and passes exact deterministic bounds.
// All counts are bounded by choose(n*k,k) for 2<=k<=6, n<=750.
// Output layout: each consecutive row lists suppliers for that buyer.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {
using Word = std::uint64_t;
using Counts = std::array<Word,7>;
static_assert(std::mt19937_64::max() == std::numeric_limits<Word>::max());

inline Word draw_below(std::mt19937_64& rng, Word n) {
    // The retained interval has integer length divisible by n.
    const Word lower = (Word(0)-n)%n;
    for (;;) {
        const Word x = rng();
        if (x>=lower) return x%n;
    }
}

inline Word excluding(const Counts& e, int k, Word d) {
    // Coefficient of degree k after division by (1+dx).
    Word a=1;
    for (int j=1;j<=k;++j) a=e[j]-d*a;
    return a;
}

inline void decrement(Counts& e, int k, Word d) {
    // Multiplying the old product by (1+(d-1)x)/(1+dx)
    // subtracts x times the old product with that factor excluded.
    Word a=1;
    for (int j=1;j<=k;++j) {
        Word old=e[j];
        e[j]=old-a;
        a=old-d*a;
    }
}
}

extern "C" std::uint64_t draw_graph(int n, int k, std::uint64_t seed,
                                   const std::uint64_t* upper,
                                   int* rows, int* order, std::uint64_t* checked) {
    if(n<3 || n>750 || k<2 || k>6 || k>=n) return 0;
    std::mt19937_64 rng(seed);
    std::array<std::vector<int>,7> bucket;
    for (int d=0;d<=k;++d) bucket[d].reserve(n);
    std::vector<int> degree(n), position(n), free(n*k);
    std::vector<int> initial(n*k);
    Counts all{};
    all[0]=1;
    for(int i=0;i<n;++i) {
        for(int h=k;h>0;--h) all[h]+=k*all[h-1];
        for(int j=0;j<k;++j) initial[k*i+j]=i;
    }
    std::array<int,6> slots;
    for(Word trials=1;trials!=0;++trials) {
        for(int d=0;d<=k;++d) bucket[d].clear();
        int high=k;
        std::fill(degree.begin(),degree.end(),k);
        for (int i=0;i<n;++i) {
            bucket[k].push_back(i);
            position[i]=i;
        }
        Counts e=all;
        free=initial;
        int m=n;
        for(;m>=1;--m) {
            while (high>=0 && bucket[high].empty()) --high;
            if(high<0) return 0;
            const int i=bucket[high].back();
            bucket[high].pop_back();
            position[i]=-1;
            const Word choices=excluding(e,k,degree[i]);
            if(choices>upper[m] || upper[m]==0) return 0;
            if(draw_below(rng,upper[m])>=choices) break;
            int* js=rows+k*i;
            const Word end=m*k;
            // Rejection gives an ordered, distinct legal sample of stubs.
            for (;;) {
                int h=0;
                for(;h<k;++h) {
                    slots[h]=int(draw_below(rng,end));
                    int j=free[slots[h]];
                    if(j==i || std::find(js,js+h,j)!=js+h) break;
                    js[h]=j;
                }
                if(h==k) break;
            }
            order[n-m]=i;
            checked[n-m]=choices;
            for(int h=0;h<k;++h) {
                const int j=js[h];
                const int d=degree[j];
                if(d<1) return 0;
                decrement(e,k,d);
                degree[j]=d-1;
                if(position[j]>=0) {
                    const int last=bucket[d].back();
                    bucket[d][position[j]]=last;
                    position[last]=position[j];
                    bucket[d].pop_back();
                    position[j]=int(bucket[d-1].size());
                    bucket[d-1].push_back(j);
                }
            }
            // Sort only the k sampled stubs. k is at most six.
            for (int a=1; a<k; ++a) {
                int b=a;
                while (b>0 && slots[b]<slots[b-1]) {
                    std::swap(slots[b], slots[b-1]);
                    --b;
                }
            }
            for(int h=k-1;h>=0;--h)
                free[slots[h]]=free[end-k+h];
            std::sort(js,js+k);
        }
        if(m==0) {
            if(e[1]!=0) return 0;
            return trials;
        }
    }
    return 0;
}
