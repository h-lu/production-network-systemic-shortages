"""Compare printed experimental results to the panel without parsing a PDF.

Regenerated TeX drawing commands and CSV files are also compared by verify.sh.
This check covers the displayed table, sign switches, numerical units, subgroup
arithmetic, and rounding of the confidence intervals printed in the text.
"""
import csv
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read_csv(name):
    with (ROOT/'data'/name).open(newline='') as src:
        return list(csv.DictReader(src))


def grouped(d):
    return f'{d:,}'.replace(',','{,}')


def main():
    assert __debug__
    src=' '.join((ROOT/'paper'/'evidence.tex').read_text().split())
    table=src.split(r'\midrule')[1].split(r'\bottomrule')[0]
    cells=[line.split('&') for line in table.split(r'\\') if line.strip()]
    numbers=[[s.strip() for s in line[1:]] for line in cells]
    policy=read_csv('policies.csv')
    assert len(numbers)==len(policy)==6
    assert [r['policy'] for r in policy]==['stay','start','high','plan','input','output']
    for row,entry in zip(numbers,policy,strict=True):
        assert row==[f"{D(entry['fill']):.5f}"]+[f"{int(entry[k]):,}" for k in
            ['maximum','ten_date_service','gross']]
    print('table 1 values matched',sum(map(len,numbers)))
    with np.load(ROOT/'data/panel.npz',allow_pickle=False) as f:
        y=f['policy']
        events=f['passage']
        inputs=f['trigger']
        physical=f['amounts']
    for i in range(6):
        assert f'{np.mean(y[:,i]):.5f}'==numbers[i][0]
        assert [f'{n:,}' for n in (events[:,i]<250).sum(0)]==numbers[i][1:]
    n=[]
    med=[]
    for x in inputs.T:
        obs=x[x<250]
        n.append('$'+grouped(len(obs))+'$')
        med.append(str(int(np.median(obs))))
    assert f'{n[0]}, {n[1]} and {n[2]}' in src
    assert '$'+','.join(med)+'$' in src
    print('trigger counts and medians matched')
    contrasts=read_csv('contrasts.csv')
    by_name={(r['contrast'],int(r['horizon'])):r for r in contrasts}
    assert len(contrasts)==len(by_name)==263
    for h in range(1,251):
        r=by_name['start-stay',h]
        assert (D(r['upper'])<0)==(h<=40)
        assert (D(r['lower'])>0)==(h>=50)
    assert ('horizon $40$, include zero for $41$ through $49$, '
            'and are strictly positive for $50$ through $250$') in src
    print('all 250 interval signs matched')
    def rounded(key,h=250,places=2,interval=True):
        row=by_name[key,h]
        a,b,c=[100*D(row[field]) for field in ('mean','lower','upper')]
        if key.startswith('sigma'):
            point=f'{a:.{places}f}'
        else:
            point='$'+f'{abs(a):.{places}f}'+'$'
        assert point in src,(key,point)
        if interval:
            step=D(1).scaleb(-places)
            left=b.quantize(step,rounding=ROUND_FLOOR)
            right=c.quantize(step,rounding=ROUND_CEILING)
            assert left<=b<c<=right and f'[{left},{right}]' in src
    rounded('start-stay',1,interval=False)
    for item in ['start-stay','high-start','input-start',
                 'sigma02','sigma04','sigma076','sigma08','labour6']:
        rounded(item)
    for item in ['plan-stay','input-stay']:
        rounded(item,interval=False)
    rounded('output-stay',places=3)
    print('12 quoted percentage changes and 9 outward intervals matched')
    difference=y[:,2]-y[:,1]
    saved=events[:,1,0]<250
    assert saved.sum()==5 and (events[:,2,0]==250).all()
    assert (difference[saved]>0).all() and (difference[~saved]<0).all()
    assert grouped(len(y)-saved.sum()) in src
    for selected in (saved,~saved):
        x=100*difference[selected]
        assert f'{abs(x.mean()):.2f}' in src
        assert f'{x.sum()/len(y):+.2f}' in src
    change=(physical[:,2]-physical[:,1]).mean(0)
    final=6*difference.mean()
    assert abs(change[0]-sum(change[1:])-final)<1.e-11
    for quantity in [*change,final]:
        assert f'{quantity:.5f}' in src
    print('paired subgroups and five material-account entries matched')
    for k,expected in [(2.6,'10.34'),(3,'10.59'),(3.8,'11.11')]:
        assert f'{18/(2-.1*k):.2f}'==expected and expected in src
    assert f'{np.sqrt(np.expm1(.7833**2)):.2f}'=='0.92' and '0.92' in src
    print('equilibrium scales and dispersion matched')
    print('verified')


if __name__=='__main__':
    main()
