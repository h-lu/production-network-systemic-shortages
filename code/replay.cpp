// Independent replay of the common calendar, in physical units.
// Dates 0,...,249 are always completed. Neither a threshold nor a signal stops the dynamics.
#include <algorithm>
#include <array>
#include <cmath>
#include <cfloat>
#include <vector>

namespace {
using Real = long double;
static_assert(LDBL_MANT_DIG >= 64 && LDBL_MIN_10_EXP <= -2000);
constexpr int N=750, D=6, M=N*D, H=250;
constexpr Real initial=300.L/29, s0=39.L/29, r=.9L, household=6.L;
using Row=std::array<Real,N>;
using Materials=std::array<Real,M>;

struct Graph {
    int orders[N][D];
    bool build(const int *ids) {
        int count[N]{};
        for(int a=0;a<M;++a) {
            const int seller=ids[a];
            if(seller<0 || seller>=N || seller==a/D || count[seller]>=D) return false;
            if(a%D && seller<=ids[a-1]) return false;
            orders[seller][count[seller]++]=a;
        }
        return true;
    }
};

struct Economy {
    Row u,g{};
    Materials s;
    Economy() { u.fill(initial); s.fill(s0); }
    Real stocks() const {
        Real sum=0;
        for(Real v:s) sum+=v;
        for(Real v:g) sum+=v;
        return sum;
    }
};

struct Totals {
    Real deliveries=0, production=0, consumed=0, balances=0;
    std::array<Real,H> daily{};
    std::array<int,3> first{H,H,H};
};

struct Checks {
    Real smallest=initial, industry=1, service=1, gross=1;
    Real plan=1, input=1, identity=0;
    void store(double *x) const {
        const Real v[]={std::log10(smallest),industry,service,gross,plan,input,identity};
        std::copy_n(v,7,x);
    }
};

void operation(const Graph& net, Economy &e, const Real *z, Real B, Real labour,
               Totals &sum, int t, Checks &checks, bool statistics) {
    Row capacity,production,consumption,desired;
    if(statistics) sum.balances+=e.stocks(); // Opening stocks enter with (1-r)/r.
    Real volume=0, largest=0, materials=0;
    for(int i=N-1;i>=0;--i) {
        Real available=labour;
        for(int j=D*i;j<D*(i+1);++j) available=std::min(available,e.s[j]);
        capacity[i]=available*z[i];
        production[i]=std::min(e.u[i],capacity[i]);
        consumption[i]=std::min(available,e.u[i]/z[i]);
        desired[i]=B*(e.u[i]/z[i]);
        volume+=production[i];
        largest=std::max(largest,production[i]);
        checks.smallest=std::min(checks.smallest,production[i]);
        materials+=D*consumption[i];
    }
    Real fill_sum=0;
    for(int j=N-1;j>=0;--j) {
        Real orders[D], total=0;
        for(int k=D-1;k>=0;--k) {
            const int a=net.orders[j][k];
            orders[k]=std::max(0.L,desired[a/D]-e.s[a]);
            total+=orders[k];
        }
        const Real demand=household+total;
        const Real supply=e.g[j]+production[j];
        const Real served=std::min(1.L,supply/demand);
        const Real revision=std::clamp(demand-e.g[j],0.L,capacity[j]);
        fill_sum+=served;
        e.u[j]+=(revision-e.u[j])/10;
        e.g[j]=r*std::max(0.L,supply-demand);
        for(int k=0;k<D;++k) {
            const int a=net.orders[j][k];
            e.s[a]=r*((e.s[a]-consumption[a/D])+orders[k]*served);
        }
    }
    sum.daily[t]=fill_sum/N;
    sum.deliveries+=sum.daily[t];
    if(!statistics) return;
    sum.production+=volume;
    sum.consumed+=materials;
    const Real ratio=volume/(N*initial);
    checks.industry=std::min(checks.industry,std::abs(largest/1.e-10L-1));
    checks.gross=std::min(checks.gross,std::abs(ratio-.5L));
    if(sum.first[0]==H && largest<1.e-10L) sum.first[0]=t;
    if(sum.first[2]==H && ratio<.5L) sum.first[2]=t;
    if(t>=9) {
        Real trailing=0;
        for(int h=0;h<10;++h) trailing+=sum.daily[t-h];
        checks.service=std::min(checks.service,std::abs(trailing/10-.17L));
        if(sum.first[1]==H && trailing<1.7L) sum.first[1]=t;
    }
}

void calendar(const Graph &net, const Real *z, double *dailyDiff, double *policy,
              int *dates, int *signals, double *amounts, Checks &check) {
    // Cases 3 to 5 receive a deep copy of the original balances and completed dates.
    Economy normal;
    std::array<Economy,3> delayed;
    std::array<Totals,6> each;
    std::fill_n(signals,3,H);
    for(int t=0;t<H;++t) {
        if(t) {
            const Real plan=*std::min_element(normal.u.begin(),normal.u.end())/initial;
            const Real material=*std::min_element(normal.s.begin(),normal.s.end());
            check.plan=std::min(check.plan,std::abs(plan-.5L));
            check.input=std::min(check.input,std::abs(material-.01L));
            const bool trigger[]={plan<.5L, material<.01L, each[0].first[2]<t};
            for(int a=0;a<3;++a) if(signals[a]==H && trigger[a]) {
                signals[a]=t;
                delayed[a]=normal;
                each[3+a]=each[0];
            }
        }
        operation(net,normal,z+t*N,3.6L,1,each[0],t,check,true);
    }
    for(int a=1;a<6;++a) {
        const int start=a<=2 ? 0 : signals[a-3];
        if(start==H) { each[a]=each[0]; continue; }
        Economy e;
        if(start) e=delayed[a-3];
        const Real rate=a==2 ? 4.8L : 4.L;
        for(int t=start;t<H;++t) operation(net,e,z+t*N,rate,1,each[a],t,check,true);
        if(a<=2) {
            amounts[4*a+3]=(e.stocks()/N-D*s0)/(r*H);
        }
    }
    amounts[3]=(normal.stocks()/N-D*s0)/(r*H);
    for(int a=0;a<6;++a) {
        policy[a]=each[a].deliveries/H;
        std::copy_n(each[a].first.begin(),3,dates+3*a);
        if(a>2) continue;
        double *m=amounts+4*a;
        m[0]=each[a].production/(H*N);
        m[1]=each[a].consumed/(H*N);
        m[2]=each[a].balances/(9*H*N);
        check.identity=std::max(check.identity,std::abs(m[0]-m[1]-m[2]-m[3]-6.L*policy[a]));
    }
    for(int t=0;t<H;++t) dailyDiff[t]=each[1].daily[t]-each[0].daily[t];
}
}

extern "C" int repeat_unit(const int *graph,const double *normal,double *diff,double *means,
                           double *other,int *times,int *signal,double *amounts,double *status) {
    Graph net;
    if(!net.build(graph))return 1;
    Checks check;
    const int stress[]={7833,2000,4000,7600,8000,7833};
    std::vector<Real> z(N*H);
    for(int s=0;s<6;++s) {
        const Real sigma=stress[s]/10000.L;
        for(int p=0;p<N*H;++p)
            z[p]=18*std::exp(sigma*(Real(normal[p])-sigma/2));
        if(s==0) {
            calendar(net,z.data(),diff,means,times,signal,amounts,check);
        } else {
            for(int a=0;a<2;++a) {
                Economy e;
                Totals totals;
                for(int t=0;t<H;++t)
                    operation(net,e,&z[N*t],a?4:3.6L,s==5?6:1,totals,t,check,false);
                other[2*(s-1)+a]=totals.deliveries/H;
            }
        }
    }
    if(!(check.smallest>0))return 2;
    check.store(status);
    return 0;
}
