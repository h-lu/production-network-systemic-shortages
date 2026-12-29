"""Optional historical import. A complete fresh replication uses graphs.py and replay.py.

The source data are the private original 250-date experiment with an additional
250-date continuation beyond each recorded opening. Only its common calendar is used.
"""
from graphs import *
BASE = ROOT.parent/'research/2026-12-29-onset/results'
BLOCK = 32


def hits(paths):
    h = paths.shape[:-2]
    r = np.empty(h+(3,), dtype='<i2')
    fill, gross, peak = (paths[...,j] for j in range(3))
    windows = np.lib.stride_tricks.sliding_window_view(fill,10,axis=-1).mean(axis=-1)
    for j, crossing in enumerate((peak<1.e-10,windows<.17,gross<.5)):
        r[...,j] = np.where(crossing.any(axis=-1),crossing.argmax(axis=-1)+(j==1)*9,T)
    return r


def extract():
    assert __debug__
    rows = []
    daily = np.empty((RUNS,T))
    policy = np.empty((RUNS,6))
    other = np.empty((RUNS,5,2))
    amounts = np.empty((RUNS,3,4))
    passage = np.empty((RUNS,6,3),dtype='<i2')
    trigger = np.empty((RUNS,3),dtype='<i2')
    for a in range(0,RUNS,BLOCK):
        f = BASE/f'inherited/inherited-{a:04d}.npz'
        p = BASE/f'inherited-graphs/graph-{a:04d}.npz'
        with np.load(f,allow_pickle=False) as bank, np.load(p,allow_pickle=False) as net:
            assert bank['graph']==sha256(p.read_bytes()).hexdigest()
            assert bank['first']==net['first']==a
            for j,(g,trials,s,h) in enumerate(zip(net['g'],net['trials'],net['seed'],bank['hashes'])):
                i = a+j
                validate(g)
                assert s==GRAPH_SEED+i and bank['seed']+j==SHOCK_SEED+i
                rows.append((i,int(s),SHOCK_SEED+i,int(trials),array_hash(g),str(h)))
            d, o, acc = bank['daily'], bank['opening'], bank['flows']
            sl = slice(a,a+BLOCK)
            trigger[sl] = o[:,1:4,0]
            path = d[:,0,[1,3,4,1,1,1],:,:].copy()
            for j in range(BLOCK):
                for gate in range(3):
                    start = int(trigger[a+j,gate])
                    if start < T:
                        assert np.array_equal(path[j,0,start:],d[j,gate+1,1,:T-start])
                        path[j,3+gate,start:] = d[j,gate+1,3,:T-start]
            daily[sl] = path[:,1,:,0]-path[:,0,:,0]
            policy[sl] = path[...,0].mean(axis=2)
            other[sl] = d[:,4:9,:,:,0][:,:,[1,3]].mean(axis=3)
            passage[sl] = hits(path)
            amounts[sl,:,0] = path[:,:3,:,1].mean(axis=2)*(300/29)
            direct = acc[:,0,[1,3,4],:]
            amounts[sl,:,1] = direct[...,4]
            amounts[sl,:,2] = (direct[...,0]+direct[...,1])/9
            amounts[sl,:,3] = (direct[...,5]+direct[...,6]-6*39/29)/(.9*T)
    assert len(set(r[4] for r in rows))==len(set(r[5] for r in rows))==RUNS
    assert np.max(abs(amounts[:,:,0]-amounts[:,:,1:].sum(axis=2)-6*policy[:,:3]))<1.e-10
    with (ROOT/'data/inputs.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['index','network_seed','normal_seed','attempts','network_sha256','normals_sha256'])
        w.writerows(rows)
    with (ROOT/'data/panel.npz').open('xb') as f:
        np.savez_compressed(f, daily=daily,policy=policy,other=other,
                            passage=passage,trigger=trigger,amounts=amounts)
    print('validated reference',len(rows),'draws')
    print('service',policy.mean(axis=0))
    print('counts',(passage<T).sum(axis=0))
    print('other changes',(other[:,:,1]-other[:,:,0]).mean(axis=0))
    print('components',amounts.mean(axis=0))


if __name__=='__main__':
    extract()
