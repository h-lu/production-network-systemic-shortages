"""Generate every retained binary64 observation using the seed record alone.

Usage: python3 -B code/regenerate.py GRAPHS DESTINATION.npz [COUNT]
The optional prefix must be in 1..8192. Never overwrite a panel.
"""
from pathlib import Path
from time import monotonic
import sys
import ctypes as ct
import numpy as np
from graphs import N,K,T,RUNS,SHOCK_SEED,ROOT,records,library,array_hash,validate

CONDITIONS=[(.7833,1),(.2,1),(.4,1),(.76,1),(.8,1),(.7833,6)]


def hit_dates(data):
    row=np.full((6,3),T,dtype='<i2')
    for j,x in enumerate(data):
        window=np.lib.stride_tricks.sliding_window_view(x[:,0],10).mean(axis=1)
        for k,mask in enumerate([x[:,2]<1.e-10,window<.17,x[:,1]<.5]):
            if np.any(mask):
                row[j,k]=int(np.argmax(mask))+(9 if k==1 else 0)
    return row


def generate(folder,dest,count):
    assert __debug__ and 1<=count<=RUNS and not dest.exists()
    daily=np.empty((count,T))
    policy=np.empty((count,6))
    other=np.empty((count,5,2))
    passage=np.empty((count,6,3),dtype='<i2')
    trigger=np.empty((count,3),dtype='<i2')
    amounts=np.empty((count,3,4))
    row=records()
    t0=monotonic()
    with library('calendar_double.cpp') as module:
        fn=module.calendar64
        dbl=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        ind=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        fn.argtypes=[ind,dbl,ct.c_double,ct.c_int,dbl,ind,dbl]
        fn.restype=ct.c_int
        results=np.empty((6,T,3))
        starts=np.empty(3,dtype=np.int32)
        ledger=np.empty((3,5))
        for i in range(count):
            g=np.load(folder/f'{i:04d}.npy',allow_pickle=False)
            validate(g)
            assert array_hash(g)==row[i]['network_sha256']
            g=g.astype(np.int32)
            normals=np.random.Generator(np.random.PCG64DXSM(SHOCK_SEED+i)).standard_normal((500,N))
            assert array_hash(normals)==row[i]['normals_sha256']
            for j,(sig,labour) in enumerate(CONDITIONS):
                z=np.exp(np.log(18.)-sig*sig/2+sig*normals[:T])
                cases=6 if j==0 else 2
                err=fn(g,z,labour,cases,results,starts,ledger)
                assert err==0,(i,j,err)
                if j:
                    other[i,j-1]=results[:2,:,0].mean(axis=1)
                    continue
                daily[i]=results[1,:,0]-results[0,:,0]
                policy[i]=results[:,:,0].mean(axis=1)
                passage[i]=hit_dates(results)
                trigger[i]=starts
                amounts[i,:,0]=results[:3,:,1].mean(axis=1)*(300/29)
                amounts[i,:,1]=ledger[:,2]
                amounts[i,:,2]=(ledger[:,0]+ledger[:,1])/9
                amounts[i,:,3]=(ledger[:,3]+ledger[:,4]-6*39/29)/(.9*T)
            if (i+1)%256==0 or i+1==count:
                print(i+1,'units in',round(monotonic()-t0,1),'seconds',flush=True)
    data=dict(daily=daily,policy=policy,other=other,passage=passage,trigger=trigger,amounts=amounts)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('xb') as f:
        np.savez_compressed(f,**data)
    print('regenerated',count,'binary64 draws')
    if (ROOT/'data/panel.npz').is_file():
        with np.load(ROOT/'data/panel.npz',allow_pickle=False) as ref:
            for key,x in data.items():
                a=ref[key][:count]
                print(key,'maximum absolute discrepancy',float(np.max(np.abs(x-a))))
                assert np.array_equal(x,a),key


if __name__=='__main__':
    generate(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else RUNS)
