"""Independent parity against the immutable upstream SOKE routines."""

import ast
from functools import partial

import numpy as np
import torch

from slp.evaluation.smplx_fk import SMPLXJoints, UPPER_BODY_IDX

from ..pose import export_soke
from ..scoring import score_pair, sequence_joints
from .data import cohort


def selected_functions(path, names, scope):
    """Load exact pure function bodies without SOKE's import-time SMPL+CUDA initialization."""
    source = ast.parse(path.read_text())
    subset = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in subset} != set(names):
        raise ValueError(f"Pinned SOKE function missing in {path}")
    exec(compile(ast.Module(body=subset, type_ignores=[]), str(path), "exec"), scope)
    return scope


def upstream_cost_fns(root):
    folder = root / "mGPT"
    scope = {"np": np}
    selected_functions(folder / "utils/human_models.py", ("rigid_transform_3D", "rigid_align"), scope)
    from math import isinf

    scope.update({k: getattr(np, k) for k in ("array", "zeros", "full", "argmin", "inf", "ndim")})
    scope["isinf"] = isinf
    return selected_functions(folder / "metrics/dtw.py", ("dtw", "_traceback", "l2_dist_align"), scope)


def compare_pair(p, q, scope):
    """Check summed DTW for body, both hands and both PA conventions."""
    def call(i, wanted, index):
        function = partial(scope["l2_dist_align"], wanted=wanted, align_idx=index)
        return scope["dtw"](p[i].astype(np.float64), q[i].astype(np.float64), function)[0]

    upstream = {
        "soke_dtw_jpe_body": call(0, UPPER_BODY_IDX, 0),
        "soke_dtw_jpe_hand": (call(1, None, 0) + call(2, None, 0)) / 2,
        "soke_dtw_pa_jpe_body": call(0, UPPER_BODY_IDX, None),
        "soke_dtw_pa_jpe_hand": (call(1, None, None) + call(2, None, None)) / 2,
    }
    body, ref = p[0][:, UPPER_BODY_IDX], q[0][:, UPPER_BODY_IDX]
    upstream["soke_dtw_pa_jpe_body_ua"] = scope["dtw"](body, ref, scope["l2_dist_align"])[0]
    ours = score_pair(p, q)
    differences = {k: float(abs(ours[k] - value)) for k, value in upstream.items()}
    for i in (1, 2):
        from slp.evaluation.metrics import dtw_cost, pairwise_part_cost

        for mode, align in (("root", 0), ("procrustes", None)):
            actual, _ = dtw_cost(pairwise_part_cost(p[i], q[i], align=mode))
            differences[f"hand_{i}_{mode}"] = abs(actual - call(i, None, align))
    maximum = max(differences.values())
    if not maximum <= 1e-5:
        raise ValueError(f"SOKE DTW parity failed: {differences}")
    return differences


@torch.no_grad()
def verify(trainer, source, train, dev, soke_root):
    """Verify native frame round-trip and physical FK on train/dev only."""
    scope = upstream_cost_fns(soke_root)
    rng = np.random.default_rng(17)
    part_sizes = (144, 21, 21)
    synthetic = tuple(rng.normal(size=(7, p, 3)) for p in part_sizes)
    rigid = tuple(np.repeat((x @ [[1, 0, 0], [0, 0, -1], [0, 1, 0]]) * 1.4 + 3,
                            2, axis=0) for x in synthetic)
    checks = {"synthetic_rigid_scale_duplicate_time": compare_pair(synthetic, rigid, scope),
              "synthetic_identity": compare_pair(synthetic, synthetic, scope)}
    real = []
    fk = SMPLXJoints(str(trainer.device), model_dir=trainer.hp["smplx_dir"], stats=trainer.hp["soke_stats"])
    assets = [x.cpu() for x in trainer.export_buffers]
    for c in [*cohort(train, 1, 17, "parity"), *cohort(dev, 1, 17, "parity")]:
        x, available, item = source.sample(c, "parity")
        frame = np.linspace(0, len(x) - 1, 7, dtype=int)
        x = x[frame]
        assert available[frame].all()
        raw = source.raw(c)[2][item["indices"][frame]].copy()
        raw[:, 120:] = 0
        exported = export_soke(x, *assets)
        baked = (torch.from_numpy(raw) - assets[1]) / (assets[2] + 1e-10)
        reference_track, prediction_track = sequence_joints([baked.numpy(), exported.numpy()], fk)
        points = trainer.geometry.points(trainer.geometry.matrices(x.to(trainer.device)))
        for y, t in zip((points["body"], points["lhand"], points["rhand"]),
                        (reference_track[0][:, UPPER_BODY_IDX], *reference_track[1:]), strict=True):
            torch.testing.assert_close(y.cpu(), torch.from_numpy(t), atol=1e-5, rtol=1e-5)
        max_fk = max(float(np.max(np.abs(a - b))) for a, b in
                     zip(reference_track, prediction_track, strict=True))
        if max_fk > 1e-5:
            raise ValueError(f"SOKE rot6d/hand_mean round-trip failed: {c.key}: {max_fk}")
        compare = [r[::-1].copy() for r in reference_track]
        checks[c.key] = {"split": c.split, "frame_indices": item["indices"][frame].tolist(),
                         "dtw_max_abs": max(compare_pair(reference_track, compare, scope).values()),
                         "round_trip_fk_max_m": max_fk}
        real.append(reference_track)
    checks["native_cross_clip"] = compare_pair(*real[:2], scope)
    return checks
