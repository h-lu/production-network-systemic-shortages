"""Full independent replay of all reported paths or a small deterministic prefix."""
from graphs import *
from time import monotonic

FIELDS = ['daily','policy','other','passage','trigger','amounts']


def engine(module):
    fn = module.repeat_unit
    mat = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    integers = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    fn.argtypes = [integers,mat,mat,mat,mat,integers,integers,mat,mat]
    fn.restype = ct.c_int
    return fn


def replay(folder,stop,out):
    assert __debug__ and 0<stop<=RUNS
    folder = Path(folder)
    with np.load(ROOT/'data/panel.npz',allow_pickle=False) as archive:
        reference = {k:archive[k][:stop] for k in FIELDS}
    rows = records()
    summary = np.empty((stop,7))
    p = {k:np.empty(x.shape,dtype=np.int32 if x.dtype.kind=='i' else np.float64)
         for k,x in reference.items()}
    t0 = monotonic()
    with library('replay.cpp') as module:
        fn = engine(module)
        for i in range(stop):
            g = np.load(folder/f'{i:04d}.npy',allow_pickle=False)
            validate(g)
            assert array_hash(g)==rows[i]['network_sha256']
            x = np.random.Generator(np.random.PCG64DXSM(SHOCK_SEED+i)).standard_normal((500,N))
            assert array_hash(x)==rows[i]['normals_sha256']
            ret = fn(g.astype(np.int32),x,*(p[k][i] for k in FIELDS),summary[i])
            assert not ret, (i,ret)
            for field in ('passage','trigger'):
                assert np.array_equal(p[field][i],reference[field][i]),(i,field)
            if (i+1)%64==0 or i+1==stop:
                print(i+1,'units in',round(monotonic()-t0,1),'seconds',flush=True)
    assert np.isfinite(summary).all() and (summary[:,1:6]>0).all()
    lines = ['verified networks and normal fields '+str(stop),
             'matched signal dates '+str(3*stop),'matched passage dates (includes censoring) '+str(18*stop)]
    for field in FIELDS:
        err = abs(reference[field]-p[field]).max()
        assert err < (1.e-8 if field=='daily' else 5.e-9), (field,err)
        lines.append(f'max absolute difference {field} {err:.12g}')
    for j, name in enumerate(['log10 production','relative to maximum cutoff',
                             'ten-date mean fill vs .17','gross vs half',
                             'plan vs half','material vs .01']):
        lines.append(f'minimum {name} {summary[:,j].min():.12g}')
    lines.append(f'maximum physical balance residual {summary[:,6].max():.12g}')
    assert summary[:,6].max()<1.e-12
    body = '\n'.join(lines)+'\n'
    print(body,end='')
    Path(out).write_text(body)


if __name__=='__main__':
    replay(sys.argv[1],int(sys.argv[2]),sys.argv[3])
