"""Generate the directed regular graph bank used by the paired comparisons.

With independent uniform integers every accepted matrix has the same mass.
See the replication appendix for the continuation probability at a row.
"""
from contextlib import contextmanager
import ctypes as ct
import csv
from hashlib import sha256
from math import comb
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N, K, T, RUNS = 750, 6, 250, 8192
GRAPH_SEED, SHOCK_SEED = 2612294720000, 2612294730000


def array_hash(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def records():
    with (ROOT / 'data/inputs.csv').open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == RUNS
    for j, r in enumerate(rows):
        assert int(r['index']) == j
        assert int(r['network_seed']) == GRAPH_SEED + j
        assert int(r['normal_seed']) == SHOCK_SEED + j
    return rows


def validate(g):
    assert g.shape == (N, K)
    assert (g[:, 0] >= 0).all() and (g[:, -1] < N).all()
    assert (g[:, 1:] > g[:, :-1]).all()
    assert (g != np.arange(N)[:, None]).all()
    assert (np.bincount(g.ravel(), minlength=N) == K).all()


def bound(m):
    unavoidable = (K * max(0, 2*m-N) + m-1) // m
    a, h = divmod(m*K-unavoidable, N-1)
    return sum(comb(h,j)*comb(N-1-h,K-j)*(a+1)**j*a**(K-j) for j in range(K+1))


def audit_row(g, order, counts):
    # Verify each coefficient by the power sums, not polynomial division.
    d = [K]*N
    waiting = set(range(N))
    hist = [0]*K + [N]
    for n, i in enumerate(order.tolist()):
        assert i in waiting and d[i] == max(d[j] for j in waiting)
        waiting.remove(i)
        ps = [sum(k**p*f for k, f in enumerate(hist)) - d[i]**p for p in range(1,K+1)]
        e = [1]
        for p in range(1,K+1):
            value = sum((-1)**j*e[p-1-j]*ps[j] for j in range(p))
            assert value % p == 0
            e.append(value//p)
        assert 0 < int(counts[n]) == e[K] <= bound(N-n)
        for j in g[i].tolist():
            assert d[j] > 0
            hist[d[j]] -= 1
            d[j] -= 1
            hist[d[j]] += 1
    assert not any(d)


@contextmanager
def library(filename):
    with tempfile.TemporaryDirectory(prefix='regular-') as tmp:
        dest = Path(tmp)/'panel.so'
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off',
                        '-Wall','-Wextra','-fPIC','-shared',str(ROOT/'code'/filename),
                        '-o',str(dest)], check=True)
        yield ct.CDLL(str(dest))


def generate(dest, number):
    assert __debug__ and 0 < number <= RUNS
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    rows = records()[:number]
    assert comb(N*K,K) < 2**64
    env = np.array([0] + [bound(m) for m in range(1,N+1)], dtype=np.uint64)
    x = np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    y = np.ctypeslib.ndpointer(np.uint64,flags='C_CONTIGUOUS')
    with library('draw.cpp') as module:
        draw = module.draw_graph
        draw.restype = ct.c_uint64
        draw.argtypes = [ct.c_int,ct.c_int,ct.c_uint64,y,x,x,y]
        for index, row in enumerate(rows):
            path = dest / f'{index:04d}.npy'
            if not path.exists():
                g = np.empty((N,K),np.int32)
                order = np.empty(N,np.int32)
                counts = np.empty(N,np.uint64)
                attempts = draw(N,K,GRAPH_SEED+index,env,g,order,counts)
                assert attempts == int(row['attempts']) > 0
                validate(g)
                if index%32 == 0:
                    audit_row(g,order,counts)
                with path.open('xb') as f:
                    np.save(f,g.astype('<u2'))
            g = np.load(path,allow_pickle=False)
            validate(g)
            assert g.dtype == '<u2' and array_hash(g) == row['network_sha256']
            if index%512 == 511 or index+1 == number:
                print('networks', index+1, 'hash match',flush=True)


if __name__ == '__main__':
    generate(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else RUNS)
