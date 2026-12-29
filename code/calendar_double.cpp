// Common calendar only. Same binary64 expression and summation order as the
// original 250-operation experiment. Source fingerprints in provenance/.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int n=750, k=6, T=250, arcs=n*k;
constexpr double normal=300./29., stock=39./29.;
using Nodes=std::array<double,n>;
using Links=std::array<double,arcs>;
struct State {
    Nodes plan, unsold{};
    Links raw;
    State() { plan.fill(normal); raw.fill(stock); }
};

bool advance(const int *graph, const double *z, double labour, double target,
             State& state, double *record, double *ledger) {
    Nodes used, prod, cap, demand, fill;
    Links orders;
    demand.fill(6.);
    double raw=0., finished=0., input=0., gross=0., peak=0.;
    for(int i=0;i<n;++i) {
        const double desired=target*state.plan[i]/z[i];
        double available=labour;
        for(int j=k*i;j<k*(i+1);++j) {
            raw+=state.raw[j];
            available=std::min(available,state.raw[j]);
            orders[j]=std::max(0.,desired-state.raw[j]);
            demand[graph[j]]+=orders[j];
        }
        used[i]=std::min(available,state.plan[i]/z[i]);
        prod[i]=z[i]*used[i];
        cap[i]=z[i]*available;
        input+=k*used[i];
        finished+=state.unsold[i];
        gross+=prod[i];
        peak=std::max(peak,prod[i]);
    }
    double service=0., carry=0., materials=0.;
    for(int i=0;i<n;++i) {
        const double supply=state.unsold[i]+prod[i];
        fill[i]=std::min(1.,supply/demand[i]);
        service+=fill[i];
        const double forecast=std::min(cap[i],std::max(0.,demand[i]-state.unsold[i]));
        state.plan[i]=.9*state.plan[i]+.1*forecast;
        state.unsold[i]=.9*std::max(0.,supply-demand[i]);
        carry+=state.unsold[i];
    }
    for (int j=0;j<arcs;++j) {
        const double x=orders[j]*fill[graph[j]];
        state.raw[j]=.9*(state.raw[j]-used[j/k]+x);
        materials+=state.raw[j];
    }
    record[0]=service/n;
    record[1]=gross/(n*normal);
    record[2]=peak;
    if(ledger) {
        ledger[0]+=raw/(T*n);
        ledger[1]+=finished/(T*n);
        ledger[2]+=input/(T*n);
        ledger[3]=materials/n;
        ledger[4]=carry/n;
    }
    const double error=raw+finished+gross-input-6*service-(materials+carry)/.9;
    return std::abs(error)/n<1.e-9;
}
}

// out[policy, date, {fill,gross,maximum}], finances[policy, 5].
// The first call for a unit has six policies, subsequent calls two.
extern "C" int calendar64(const int *graph,const double *z,double labour,
                          int cases,double *out,int *starts,double *finances) {
    if(cases!=2 && cases!=6)return 1;
    State delayed[3];
    std::fill_n(starts,3,T);
    std::fill_n(finances,15,0.);
    for(int a=0;a<cases;++a) {
        const int t0=a<3?0:starts[a-3];
        double *const row=out+3*T*a;
        if(a>=3)std::copy_n(out,3*t0,row);
        if(t0==T)continue;
        State s;
        if(a>=3)s=delayed[a-3];
        double b=(a==0?3.6:(a==2?4.8:4.));
        for(int t=t0;t<T;++t) {
            if(!advance(graph,z+t*n,labour,b,s,row+3*t,a<3?finances+5*a:nullptr))return 2;
            if(a==0 && cases==6 && t+1<T) {
                const bool signals[]={
                   *std::min_element(s.plan.begin(),s.plan.end())/normal<.5,
                   *std::min_element(s.raw.begin(),s.raw.end())<.01,
                   row[3*t+1]<.5};
                for(int h=0;h<3;++h)if(starts[h]==T && signals[h]) {
                    starts[h]=t+1;
                    delayed[h]=s;
                }
            }
        }
    }
    return 0;
}
