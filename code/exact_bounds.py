"""Integer verification of the sampling inequalities for the retained comparisons.

This file does not call the floating-point inversion routine in report.py.
The recorded paired observations are read as exact dyadic rationals. For each
reported side use a downward grid bound, also allowing a perturbation of 5e-8
per unit (and the model range [-1,1]). Check the resulting product exactly.
"""
from csv import DictReader
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from flint import fmpz

BASE=Path(__file__).resolve().parents[1]
DEN=10**12
SLACK=50_000
N=8192
T=250
CHARGE=22_400_000


def floor_grid(values):
    result=np.empty(N,dtype=np.int64)
    for i,x in enumerate(values):
        n,d=float(x).as_integer_ratio()
        assert -d<=n<=d
        result[i]=n*DEN//d
    return result


def observations(bank):
    summed=np.zeros(N,dtype=np.int64)
    for h in range(1,T+1):
        summed+=floor_grid(bank['daily'][:,h-1])
        # For each date the true difference, multiplied by DEN, lies in [k,k+1].
        yield ('start-stay',h),summed,summed+h,h
    columns=['stay','start','high','plan','input','output']
    for label in ['high-start','plan-stay','input-stay','output-stay',
                  'input-plan','plan-start','input-start','output-start']:
        a,b=label.split('-')
        temp=floor_grid(bank['policy'][:,columns.index(a)])-floor_grid(bank['policy'][:,columns.index(b)])
        yield (label,T),temp-1,temp+1,1
    for j,label in enumerate(['sigma02','sigma04','sigma076','sigma08','labour6']):
        temp=floor_grid(bank['other'][:,j,1])-floor_grid(bank['other'][:,j,0])
        yield (label,T),temp-1,temp+1,1


def product(a):
    assert len(a)==N and (a>0).all()
    x=[fmpz(i) for i in a.tolist()]
    while len(x)>1:
        x=[u*v for u,v in zip(x[::2],x[1::2])]
    return x[0]


def certify(rows,bank):
    m=0
    for key,lo,hi,h in observations(bank):
        row=rows.pop(key)
        scale=h*DEN
        assert int(lo.sum())*1<=int(hi.sum())
        assert int(lo.sum())-N*scale//10**10 <= Fraction(row['mean'])*N*scale <= int(hi.sum())+N*scale//10**10
        for side,direction,worst in [('lower',1,lo),('upper',-1,-hi)]:
            j=int(row['j_'+side])
            assert j in range(8)
            end=direction*Fraction(row[side])*scale
            assert end.denominator==1
            offset=(1<<j)*scale
            # Multiply both sides of the inverted confidence inequality by
            # ((2**j) * scale)**N. Use exact signed bounds on each observation.
            factors=offset+np.maximum(-scale,worst-SLACK*h)
            rhs=offset+int(end)
            assert 0<rhs and product(factors)>CHARGE*fmpz(rhs)**N,(key,side)
            m+=1
    assert m==526 and not rows
    print('integer products checked',m)
    print('independent rounding to denominator',DEN,'per date')
    print('absolute allowance per paired unit 0.00000005')
    print('all outward sides checked against the reported power of two')
    print('no distributional or dynamical approximation tested by this calculation')


if __name__=='__main__':
    assert __debug__
    with np.load(BASE/'data/panel.npz',allow_pickle=False) as f:
        bank={k:f[k] for k in ('daily','policy','other')}
    csv=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'data/contrasts.csv'
    with csv.open() as f:
        rows={(r['contrast'],int(r['horizon'])):r for r in DictReader(f)}
    certify(rows,bank)
