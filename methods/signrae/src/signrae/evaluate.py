"""The four SOKE DTW scores reported in the SignRAE benchmark rows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data import load_stats


# Fixed shape used to decode SOKE features (shape is not part of the 133-D feature).
SOKE_SHAPE = [-0.07284723, 0.1795129, -0.27608207, 0.135155, 0.10748172,
              0.16037364, -0.01616933, -0.03450319, 0.01369138, 0.01108842]

# SOKE human_models.SMPLX.joint_idx restricted to its 'upper_body' part:
# joints_name[Neck..R_Wrist] + joints_name[L_Ear..Nose] mapped into output.joints.
UPPER_BODY_IDX = [12, 16, 17, 18, 19, 20, 21, 59, 58, 57, 56, 55]
_LHAND = ([20, 37, 38, 39], 5361, [25, 26, 27], 4933, [28, 29, 30], 5058,
          [34, 35, 36], 5169, [31, 32, 33], 5286)
_RHAND = ([21, 52, 53, 54], 8079, [40, 41, 42], 7669, [43, 44, 45], 7794,
          [49, 50, 51], 7905, [46, 47, 48], 8022)


def _hand_regressor(J: np.ndarray, spec, n_verts: int) -> np.ndarray:
    rows = []
    for item in spec:
        if isinstance(item, list):
            rows.append(J[item])
        else:
            e = np.zeros((1, n_verts), dtype=J.dtype)
            e[0, item] = 1.0
            rows.append(e)
    return np.concatenate(rows, 0)


class SMPLXJoints:
    """Batched FK: normalised [T,133] -> (joints [T,144,3], lhand [T,21,3], rhand [T,21,3])."""

    def __init__(self, model_dir: str | Path, stats_dir: str | Path, device: str):
        import smplx

        self.device = device
        args = {k: False for k in ("create_global_orient", "create_body_pose",
                                   "create_left_hand_pose", "create_right_hand_pose",
                                   "create_jaw_pose", "create_leye_pose", "create_reye_pose",
                                   "create_betas", "create_expression", "create_transl")}
        path = Path(model_dir).expanduser()
        ext = path.suffix[1:] if path.is_file() else "npz"
        if path.is_dir() and not (path / "smplx/SMPLX_NEUTRAL.npz").is_file():
            ext = "pkl"
        self.layer = smplx.create(str(path), "smplx", gender="NEUTRAL",
                                  use_pca=False, use_face_contour=True, num_betas=10,
                                  num_expression_coeffs=10, ext=ext, **args).to(self.device)
        self.layer.eval()
        J = self.layer.J_regressor.detach().cpu().numpy()
        nv = J.shape[1]
        self.lreg = torch.from_numpy(_hand_regressor(J, _LHAND, nv)).float().to(self.device)
        self.rreg = torch.from_numpy(_hand_regressor(J, _RHAND, nv)).float().to(self.device)
        mean, std = load_stats(stats_dir)
        self.mean = torch.from_numpy(mean).to(self.device)
        self.std = torch.from_numpy(std).to(self.device)
        self.shape = torch.tensor(SOKE_SHAPE, device=self.device)

    @torch.no_grad()
    def __call__(self, feats_norm, chunk: int = 512):
        f = torch.as_tensor(np.asarray(feats_norm), dtype=torch.float32, device=self.device)
        f = f * self.std + self.mean
        outs = ([], [], [])
        for s in range(0, f.shape[0], chunk):
            x = f[s:s + chunk]
            T = x.shape[0]
            full = torch.cat([torch.zeros(T, 36, device=self.device), x], -1)
            z3 = torch.zeros(T, 3, device=self.device)
            o = self.layer(betas=self.shape.expand(T, -1), global_orient=full[:, :3],
                           body_pose=full[:, 3:66], left_hand_pose=full[:, 66:111],
                           right_hand_pose=full[:, 111:156], jaw_pose=full[:, 156:159],
                           leye_pose=z3, reye_pose=z3, expression=full[:, 159:169])
            outs[0].append(o.joints)
            outs[1].append(torch.einsum("jv,tvc->tjc", self.lreg, o.vertices))
            outs[2].append(torch.einsum("jv,tvc->tjc", self.rreg, o.vertices))
        return tuple(torch.cat(o, 0) for o in outs)


def dtw_cost(cost: np.ndarray) -> float:
    """Accumulated frame-pair cost on the minimum-cost DTW path."""
    r, c = cost.shape
    acc = np.full((r + 1, c + 1), np.inf)
    acc[0, 0] = 0.0
    for d in range(2, r + c + 1):
        i = np.arange(max(1, d - c), min(r, d - 1) + 1)
        j = d - i
        best = np.minimum(np.minimum(acc[i - 1, j - 1], acc[i - 1, j]), acc[i, j - 1])
        acc[i, j] = cost[i - 1, j - 1] + best
    return float(acc[r, c])


def _procrustes_pairwise(gen, ref):
    """Align every generated frame to every reference frame (SOKE rigid_align).

    gen [Tg,N,3], ref [Tr,N,3] torch tensors -> aligned generated points [Tg,Tr,N,3]."""
    n = gen.shape[1]
    mg, mr = gen.mean(1, keepdim=True), ref.mean(1, keepdim=True)
    a, b = gen - mg, ref - mr
    H = torch.einsum("inc,jnd->ijcd", a, b) / n
    U, S, Vh = torch.linalg.svd(H)
    R = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    neg = torch.linalg.det(R) < 0
    if neg.any():
        S = S.clone()
        Vh = Vh.clone()
        S[..., -1] = torch.where(neg, -S[..., -1], S[..., -1])
        Vh[..., 2, :] = torch.where(neg[..., None], -Vh[..., 2, :], Vh[..., 2, :])
        R = Vh.transpose(-1, -2) @ U.transpose(-1, -2)
    var = a.var(1, unbiased=False).sum(-1)  # [Tg]
    c = S.sum(-1) / var[:, None]  # [Tg,Tr]
    cR = c[..., None, None] * R
    t = mr[None, :, 0, :] - torch.einsum("ijcd,id->ijc", cR, mg[:, 0, :])
    return torch.einsum("ijcd,ind->ijnc", cR, a + mg) + t[:, :, None, :]


def pairwise_part_cost(gen, ref, wanted=None, align: str = "root", chunk: int = 32):
    """[Tg,Tr] SOKE frame-pair cost. align='root' (joint 0) or 'procrustes' (all joints)."""
    gen = torch.as_tensor(gen, dtype=torch.float64)
    ref = torch.as_tensor(ref, dtype=torch.float64, device=gen.device)
    rows = []
    for s in range(0, gen.shape[0], chunk):
        g = gen[s:s + chunk]
        if align == "root":
            x = g[:, None] - g[:, None, :1] + ref[None, :, :1]
            x = x.expand(-1, ref.shape[0], -1, -1)
        elif align == "procrustes":
            x = _procrustes_pairwise(g, ref)
        else:
            raise ValueError(align)
        y = ref[None].expand_as(x)
        if wanted is not None:
            x, y = x[:, :, wanted], y[:, :, wanted]
        rows.append(torch.sqrt(((x - y) ** 2).sum(-1)).mean(-1))
    return torch.cat(rows, 0).cpu().numpy()


def evaluate(predictions, targets, fk: SMPLXJoints) -> dict[str, float]:
    """Body JPE and upper-body PA, plus the mean of the left and right hand scores."""
    body, left, right, pa_body, pa_left, pa_right = [], [], [], [], [], []

    for pred, target in zip(predictions, targets, strict=True):
        pred = np.asarray(pred)
        if pred.ndim != 2 or pred.shape[1] != 133 or len(pred) == 0 or not np.isfinite(pred).all():
            raise ValueError(f"Expected finite, nonempty [T,133] predictions, got {pred.shape}")
        gj, gl, gr = fk(pred)
        rj, rl, rr = fk(target)
        body.append(dtw_cost(pairwise_part_cost(gj, rj, UPPER_BODY_IDX, "root")))
        left.append(dtw_cost(pairwise_part_cost(gl, rl)))
        right.append(dtw_cost(pairwise_part_cost(gr, rr)))
        pa_body.append(dtw_cost(pairwise_part_cost(gj[:, UPPER_BODY_IDX], rj[:, UPPER_BODY_IDX],
                                                  align="procrustes")))
        pa_left.append(dtw_cost(pairwise_part_cost(gl, rl, align="procrustes")))
        pa_right.append(dtw_cost(pairwise_part_cost(gr, rr, align="procrustes")))
    return {"soke_dtw_jpe_body": float(np.mean(body)),
            "soke_dtw_jpe_hand": float(np.mean((np.asarray(left) + np.asarray(right)) / 2)),
            "soke_dtw_pa_jpe_body_ua": float(np.mean(pa_body)),
            "soke_dtw_pa_jpe_hand": float(np.mean((np.asarray(pa_left) + np.asarray(pa_right)) / 2))}
