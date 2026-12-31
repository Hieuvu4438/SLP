"""joints of an output: a name of kin.py, a run folder, or an npz of poses {index: poses} in /dev/shm"""
import numpy as np
from blend import get
from joblib import Parallel, delayed
from kin import points


def joints_of(c, n, ids):
    if not n.endswith(".npz"):
        p, x, y, own = get(c, n)
        assert (np.asarray(own) == np.asarray(ids)).all()
        return p, x, y
    z = np.load(n)
    X = [z[str(int(i))] for i in ids]
    R = sum(Parallel(8)(delayed(points)(X[k:k + 40]) for k in range(0, len(X), 40)), [])
    return np.cumsum([0] + [len(q[0]) for q in R]), np.concatenate([q[0] for q in R]), np.concatenate([q[1] for q in R])
