"""The third published pose source (SignSparK release: NLF + WiLoR, re-optimised) in the same tests. Object arrays inside the files are never unpickled.
usage: signspark.py depth   against the two-camera skeleton of How2Sign validation"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import OUT  # noqa: E402


class Clips:
    def __init__(self, folder):
        import lmdb

        self.t = lmdb.open(str(OUT / "signspark" / folder), readonly=True, lock=False).begin()

    def names(self):
        return [k.decode() for k, _ in self.t.cursor() if k != b"__meta__"]

    def get(self, name):
        v = self.t.get(name.encode())
        if v is None:
            return None
        z = np.load(io.BytesIO(v), allow_pickle=False)
        return {k: z[k].astype(np.float64) for k in ("left_features", "right_features", "body_features")}


def matrix(x, rows):
    a, b = x[..., :3], x[..., 3:6]
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (a * b).sum(-1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([a, b, np.cross(a, b)], -2 if rows else -1)


def released(d, rows=True):
    """-> dict in the format of the SOKE files (no root, SOKE body shape)"""
    from scipy.spatial.transform import Rotation

    from slp.evaluation.smplx_fk import SOKE_SHAPE

    n = len(d["body_features"])
    v = lambda x, j: Rotation.from_matrix(matrix(x[:, : 6 * j].reshape(n, j, 6), rows).reshape(-1, 3, 3)).as_rotvec().reshape(n, 3 * j).astype(np.float32)  # noqa: E731
    return dict(smplx_root_pose=np.zeros((n, 3), np.float32), smplx_body_pose=v(d["body_features"], 21), smplx_lhand_pose=v(d["left_features"], 15), smplx_rhand_pose=v(d["right_features"], 15),
                smplx_jaw_pose=np.zeros((n, 3), np.float32), smplx_expr=np.zeros((n, 10), np.float32), smplx_shape=np.repeat(np.float32([SOKE_SHAPE]), n, 0))


if __name__ == "__main__":
    import torch
    from against_two_cameras import SMPLX, names, reference, score, tracks
    from place_in_image import body

    from slp.evaluation.smplx_fk import SMPLXJoints

    torch.set_num_threads(8)
    import pickle

    from two_fitters import lag

    C, fk, rows, tried = Clips("how2sign_dev"), SMPLXJoints("cpu", load_stats=False), {}, 0
    rel = lambda v: (v[:, 4:6] - v[:, :2].mean(1, keepdims=True)).reshape(len(v), -1)  # noqa: E731
    for c in names():
        d = C.get(c["name"])
        if d is None or not c["fit"].exists():
            continue
        X = body(fk, released(d))[0][:, SMPLX]
        A = body(fk, pickle.load(open(c["fit"], "rb")))[0][:, SMPLX]
        if np.median(A[:, 6, 1] - A[:, 0, 1]) < 0:  # the released fits have height pointing down
            A = A * [1, -1, -1]
        t = np.arange(len(X))
        tried += 1
        r, sh = lag(rel(A), rel(X), t, np.ones(len(X), bool))  # they cut the clips elsewhere
        if r > 0.9:
            rows.setdefault("SignSparK release (NLF + WiLoR, re-optimised)", []).extend(tracks(c["name"], X, t + sh))
            rows.setdefault("NSA fits, the same clips", []).extend(tracks(c["name"], A, np.arange(len(A))))
    print(tried, "clips in both")
    for k, v in rows.items():
        score(v, k)
