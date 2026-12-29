"""Equation-level checks separate from the two full calendar engines.

The reciprocal graph and its comparison use exact fractions. The array test
runs each policy from the opening, with no copies at a signal. It uses the
first two sampled economies, which exercise no trigger and all three triggers.
"""
from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np

from graphs import N, K, T, ROOT, SHOCK_SEED, array_hash, records, validate


def rational_step(opening, marks, targets):
    """One step on a rational six-in, six-out ledger indexed by (buyer, seller)."""
    u, g, s = opening
    nodes = range(len(u))
    r = F(9, 10)
    p = [marks[i] * min(1, *(s[i, j] for j in nodes if (i,j) in s)) for i in nodes]
    y = [min(u[i], p[i]) for i in nodes]
    o = {(i, j): max(0, targets[i] * u[i] / marks[i] - s[i, j]) for i, j in s}
    d = [F(6) + sum(o[i, j] for i in nodes if (i,j) in s) for j in nodes]
    a = [min(F(1), (y[j] + g[j])/d[j]) for j in nodes]
    x = {(i, j): a[j] * o[i, j] for i, j in s}
    un = [r*u[i] + min(p[i], max(0, d[i] - g[i]))/F(10) for i in nodes]
    gn = [r*(g[j] + y[j] - 6*a[j] - sum(x[i,j] for i in nodes if (i,j) in s))
          for j in nodes]
    sn = {(i, j): r*(s[i, j] - y[i]/marks[i] + x[i, j]) for i, j in s}
    assert min(gn) >= 0 and min(sn.values()) >= 0
    for j in nodes:
        current = g[j] + sum(s[i, j] for i in nodes if (i,j) in s)
        nxt = gn[j] + sum(sn[i, j] for i in nodes if (i,j) in s)
        use = sum(y[i]/marks[i] for i in nodes if (i,j) in s)
        assert y[j] == 6*a[j] + use + nxt/r - current
    return (un, gn, sn), y, a, x


def opening_tests():
    u, s, b = F(300, 29), F(39, 29), F(18, 5)
    first = ([u]*7, [F(0)]*7, {(i,j): s for i in range(7) for j in range(7) if i != j})
    nxt, y, a, x = rational_step(first, [F(18)]*7, [b]*7)
    assert nxt == first and a == [1]*7 and y == [u]*7
    assert set(x.values()) == {F(21, 29)}
    z = [b*u/(18+s), F(1,2)] + [b*u/s]*5
    for delta in [F(1,20), F(2,5), F(6,5)]:
        outcomes = []
        for target in [[b]*7, [b+delta] + [b]*6, [b+delta]*7]:
            state, y, a, x = rational_step(first, z, target)
            y1 = rational_step(state, [F(10)]*7, target)[1]
            assert y[0] == z[0]
            outcomes.append((x[0,1], y1[0], a[1]))
        ref, private, common = outcomes
        assert ref[0] == F(3,8) and ref[1] == F(9)*(s-1+F(3,8))
        assert private[0] > ref[0] > common[0]
        assert private[1] > ref[1] > common[1]
        assert common[2] < private[2] < ref[2]
        print('exact opening, increase',delta,'next output of buyer, old / unilateral / common',
              ref[1],private[1],common[1])
    print('equilibrium, firm balances and displacement checked on complete reciprocal graph')


def check_quantity():
    """Compare the exact maximum loss with fully recomputed output on two graphs.

    Buyer 6 on the 13-cycle has supplier 0 who buys from 7 through 12.
    This tests both open ends of the strict inequality, as well as a full plan.
    The complete graph supplies a case with overlapping neighbourhoods.
    """
    u, s, b, r, v = F(300,29), F(39,29), F(18,5), F(9,10), F(10)
    trials = positive = 0
    for n in [7, 13]:
        nodes = range(n)
        inputs = {i: [(i-k) % n for k in range(1,7)] for i in nodes}
        oldstocks = {(i,j): s for i in nodes for j in inputs[i]}
        opening = ([u]*n, [F(0)]*n, oldstocks)
        buyer = 6
        assert 0 in inputs[buyer]
        isolated = not set(inputs[0]).intersection(inputs[buyer]+[buyer])
        assert isolated == (n == 13)
        revised_plan = r*u+(1-r)*b*u/(18+s)
        hcap = min(1, revised_plan/v)/r-(s-1)
        beta = F(18,24)
        for delta in [F(1,20),F(2,5),F(6,5)]:
            new_order = (b+delta)*(18+s)/b-s
            new_share = new_order/(6+new_order+5*s*delta/b)
            assert beta > new_share > 0
            peak = hcap/beta
            right = hcap/new_share
            half = r*v*(beta-new_share)*peak/2
            lower = half/(r*v*(beta-new_share))
            upper = (hcap-half/(r*v))/new_share
            assert 0 < lower < peak < upper < right < u
            cases = [lower/2, lower, F(1,2), peak, (peak+upper)/2,
                     upper, (upper+right)/2, right, u, 2*u]
            for mark in cases:
                z = [b*u/s]*n
                z[buyer], z[0] = b*u/(18+s), mark
                def operation(size):
                    state,y,_,receipts = rational_step(opening,z,[size]*n)
                    orders = {(i,j): max(F(0),size*u/z[i]-s) for i,j in oldstocks}
                    demand = [6+sum(orders[i,k] for i in nodes if (i,k) in oldstocks)
                              for k in nodes]
                    output = rational_step(state,[v]*n,[size]*n)[1]
                    return state[0],y,orders,demand,receipts,output
                plans,y,orders,demand,receipts,actual = operation(b)
                _,y2,orders2,demand2,_,raised = operation(b+delta)
                assert y == y2
                for i in nodes:
                    charged = []
                    for j in inputs[i]:
                        p = orders[i,j]
                        d = s-y[i]/z[i]
                        e = min(p, 1/r-d, plans[i]/(r*v)-d,
                                min(receipts[i,k] for k in inputs[i] if k!=j))
                        beta_j = p/demand[j]
                        gamma_j = orders2[i,j]/demand2[j]
                        loss = r*v*max(0, min(e,beta_j*y[j])-gamma_j*y[j])
                        charged.append(loss)
                        if isolated and i==buyer and j==0:
                            assert (e,beta_j,gamma_j)==(hcap,beta,new_share)
                            assert (loss>0)==(0<y[0]<right)
                            assert (loss>half)==(lower<y[0]<upper)
                    assert max(0,actual[i]-raised[i])==max(charged)
                    trials += 1
                    positive += max(charged)>0
    assert positive>0
    print('quantity identity, exact buyer comparisons',trials,'positive',positive)
    print('strict capacity endpoints and capped supply checked')


def calendar(graph, marks, rule, labour=1):
    num = np.longdouble
    u = np.full(N, num(300)/29, dtype=num)
    g = np.zeros_like(u)
    s = np.full(graph.shape, num(39)/29, dtype=num)
    r = num(9)/10
    records = []
    switch = 0 if rule in ('start','high') else T
    # Group links by the seller while keeping buyer order within each row.
    by_seller = np.argsort(graph.ravel(),kind='stable').reshape(N, K)

    def collect(x):
        return x.ravel()[by_seller].sum(axis=1)

    for t, z in enumerate(marks):
        if t and switch == T and rule != 'stay':
            observed = {'plan': u.min() < num(150)/29,
                        'input': s.min() < num(1)/100,
                        'output': records[-1][1] < num(150)/29}
            if observed[rule]:
                switch = t
        b = num(18)/5 if t < switch else (num(24)/5 if rule == 'high' else 4)
        cap = z*np.minimum(labour, s.min(axis=1))
        y = np.minimum(u, cap)
        o = np.maximum(b*u[:,None]/z[:,None] - s, 0)
        d = 6 + collect(o)
        fill = np.minimum(1, (y+g)/d)
        records.append((fill.mean(), y.mean(), y.max()))
        x = o*fill[graph]
        use = y/z
        # Compute unsold goods by subtracting actual deliveries.
        gn = r*(g+y-collect(x)-6*fill)
        sn = r*(s-use[:,None]+x)
        un = r*u + np.minimum(cap, np.maximum(d-g, 0))/10
        error = y - 6*fill - collect(np.broadcast_to(use[:,None],s.shape)) \
            - (gn+collect(sn))/r + g + collect(s)
        assert np.max(abs(error)) < 1.e-12 and min(gn.min(),sn.min()) > -1.e-12
        u, g, s = un, np.maximum(gn,0), np.maximum(sn,0)
    fill,gross,peak = np.asarray(records).T
    rolling = np.convolve(fill, np.ones(10,dtype=num)/10, mode='valid')
    def hit(mask, offset=0):
        return int(np.flatnonzero(mask)[0])+offset if mask.any() else T
    events = (hit(peak < num('1e-10')), hit(rolling < num('0.17'),9),
              hit(gross < num(150)/29))
    return fill, switch, events


def run_examples(folder):
    targets = ['stay','start','high','plan','input','output']
    seeds = records()
    with np.load(ROOT/'data/panel.npz',allow_pickle=False) as f:
        for i in [0,1]:
            g = np.load(folder/f'{i:04d}.npy',allow_pickle=False)
            validate(g)
            assert array_hash(g) == seeds[i]['network_sha256']
            normal = np.random.Generator(np.random.PCG64DXSM(SHOCK_SEED+i)).standard_normal((500,N))
            assert array_hash(normal) == seeds[i]['normals_sha256']
            sig = np.longdouble(7833)/10000
            z = 18*np.exp(sig*normal[:T].astype(np.longdouble)-sig**2/2)
            result = [calendar(g, z, rule) for rule in targets]
            fill, switches, dates = map(np.array,zip(*result))
            assert np.array_equal(dates, f['passage'][i])
            assert np.array_equal(switches[3:], f['trigger'][i])
            if i == 0:
                assert (switches[3:] == T).all()
            else:
                assert (switches[3:] < T).all()
            assert max(abs(fill.mean(axis=1)-f['policy'][i])) < 1.e-9
            assert max(abs(fill[1]-fill[0]-f['daily'][i])) < 1.e-8
            print('equation replay from date zero',i,'signal dates',*switches[3:],
                  'all six policies matched')


if __name__=='__main__':
    assert __debug__
    opening_tests()
    check_quantity()
    run_examples(Path(sys.argv[1]))
    print('verified')
