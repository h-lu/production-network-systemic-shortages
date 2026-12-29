"""Report the paired comparisons from the common 250-date calendar.

The stored bounds are rounded outward with a margin. exact_bounds.py checks
each reported endpoint by integer products after independent reconstruction.
"""
from pathlib import Path
import sys
import csv
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
N,H=8192,250
Q=22_400_000
POLICY=['stay','start','high','plan','input','output']
EXTRA=['sigma02','sigma04','sigma076','sigma08','labour6']
EXT=np.longdouble


def product_bound(x):
    """For each side find a member of the preassigned finite family."""
    x=np.asarray(x,dtype=EXT)
    assert x.shape==(N,) and -1 <= x.min() <= x.max() <= 1
    def bound(y):
        candidates=[]
        for j in range(8):
            lam=EXT(1)/2**j
            with np.errstate(divide='ignore'):
                a=(np.log1p(lam*y).sum()-np.log(EXT(Q)))/N
            candidates.append(np.expm1(a)/lam)
        j=int(np.argmax(candidates))
        # Endpoints have eight decimal places, including a 2e-7 outward allowance.
        lo=int(np.floor(candidates[j]*100_000_000))-20
        return lo,j
    lo,j=bound(x)
    neg,k=bound(-x)
    return f'{x.mean():.10f}',f'{lo/1e8:.8f}',f'{-neg/1e8:.8f}',j,k


def graph(rows,where):
    # All 250 integer observations, no interpolating curve or fit.
    # 0.05 cm per period, 0.265 cm per percentage point.
    out=['% Generated from data/contrasts.csv by code/report.py']
    for h,(_,idx,mean,lo,hi,_,_) in enumerate(rows[:H],1):
        assert idx==h
        x=h/20
        out.append(r'\draw[band,line width=1.42pt] '
                   f'({x:.2f},{float(lo)*26.5:.7f})--({x:.2f},{float(hi)*26.5:.7f});')
    for h,(_,idx,mean,lo,hi,_,_) in enumerate(rows[:H],1):
        out.append(r'\fill[fillmean] '+f'({h/20:.2f},{float(mean)*26.5:.7f}) circle[radius=.63pt];')
    (where/'horizons.tex').write_text('\n'.join(out)+'\n')


def read():
    with np.load(ROOT/'data/panel.npz',allow_pickle=False) as ds:
        d={key:ds[key] for key in ds.files}
    assert {k:v.shape for k,v in d.items()}==dict(
        daily=(N,H),policy=(N,6),other=(N,5,2),amounts=(N,3,4),passage=(N,6,3),trigger=(N,3))
    for a in d.values():
        assert np.isfinite(a).all()
    for key in ['policy','other']:
        assert 0<=d[key].min() and d[key].max()<=1
    for key in ['passage','trigger']:
        assert d[key].dtype.kind=='i' and d[key].min()>=0 and d[key].max()<=H
    return d


def generate(where):
    assert __debug__
    where=Path(where)
    where.mkdir(parents=True,exist_ok=True)
    d=read()
    y,events,triggers,flows=(d[k] for k in ['policy','passage','trigger','amounts'])
    assert (triggers>0).all()
    assert np.array_equal(triggers[:,2],np.minimum(events[:,0,2]+1,H))
    for i in range(3):
        missing=triggers[:,i]==H
        assert np.array_equal(y[missing,3+i],y[missing,0])
        assert np.array_equal(events[missing,3+i],events[missing,0])
        before=events[:,0,:]<triggers[:,i,None]
        assert np.array_equal(events[:,3+i][before],events[:,0][before])
    assert np.array_equal(events[:,0,2],events[:,5,2])
    assert np.max(np.abs(d['daily'].mean(axis=1)-(y[:,1]-y[:,0])))<1.e-12
    balance=flows[:,:,0]-flows[:,:,1:].sum(axis=2)-6*y[:,:3]
    assert abs(balance).max()<1.e-10
    print('units',N,'calendar',H,'maximum absolute ledger residual',format(abs(balance).max(),'.8g'))
    print('gate  triggered  median')
    for j in range(3):
        a=triggers[:,j]
        print(POLICY[j+3],sum(a<H),int(np.median(a[a<H])))
    print('policy  mean fill  first hits by maximum / ten-date fill / gross')
    with (where/'policies.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['policy','fill','maximum','ten_date_service','gross'])
        for j,name in enumerate(POLICY):
            row=[name,f'{y[:,j].mean(dtype=EXT):.10f}',*(events[:,j]<H).sum(axis=0).tolist()]
            w.writerow(row)
            print(*row)
    print('per firm per period  gross  material  depreciation  terminal  final')
    for name,z in zip(['stay','start','high','high_minus_start'],
                       [flows[:,0],flows[:,1],flows[:,2],flows[:,2]-flows[:,1]]):
        avg=z.mean(axis=0,dtype=EXT)
        print(name,*(f'{v:.10f}' for v in list(avg)+[avg[0]-sum(avg[1:])]))
    avoided=(events[:,1,0]<H) & (events[:,2,0]==H)
    change=y[:,2].astype(EXT)-y[:,1]
    assert (events[:,2,0]==H).all()
    assert (change[avoided]>0).all() and (change[~avoided]<0).all()
    print('maximum hits at 3 absent at 3.8 / count / change / contribution / range')
    for group in (avoided,~avoided):
        z=change[group]
        print('yes' if group is avoided else 'no',len(z),
              *(f'{x:.10f}' for x in [z.mean(),z.sum()/N,z.min(),z.max()]))
    vals=[]
    def add(name,h,x):
        vals.append((name,h,*product_bound(x)))
    total=np.zeros(N,dtype=EXT)
    for j in range(H):
        total+=d['daily'][:,j]
        add('start-stay',j+1,total/(j+1))
    for a,b in [(2,1),(3,0),(4,0),(5,0),(4,3),(3,1),(4,1),(5,1)]:
        add(POLICY[a]+'-'+POLICY[b],H,y[:,a].astype(EXT)-y[:,b])
    for j,name in enumerate(EXTRA):
        add(name,H,d['other'][:,j,1].astype(EXT)-d['other'][:,j,0])
    print('name H mean lower upper j_lower j_upper')
    for row in vals:
        if row[1] in (1,2,40,41,45,49,50,100,150,200,H):
            print(*row)
    assert all(float(row[4])<0 for row in vals[:40])
    assert all(float(row[3])<0<float(row[4]) for row in vals[40:49])
    assert all(float(row[3])>0 for row in vals[49:H])
    assert (y[:,1,None]>y[:,3:]).all()
    with (where/'contrasts.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['contrast','horizon','mean','lower','upper','j_lower','j_upper'])
        w.writerows(vals)
    graph(vals,where)


if __name__=='__main__':
    generate(sys.argv[1])
