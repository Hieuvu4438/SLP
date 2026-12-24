"""Same noise diagnostic on a fixed random validation cohort. Predicted duration held except oracle."""

import numpy as np
from unittest.mock import patch
import torch
import json
from prepare import load, split, ROOT, HERE, BiDiFlowSigner
from diagnose import score, decompose, groups, ci, norm, deg, tr
from slp.evaluation.smplx_fk import UPPER_BODY_IDX
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK


@torch.no_grad()
def fk_all(fk, poses):
    out = []
    for start in range(0, len(poses), 12):
        x = poses[start : start + 12]
        J, L, R = fk.forward_sparse(torch.tensor(np.concatenate(x), device="cuda"), chunk=512)
        pts = torch.cat([J[:, UPPER_BODY_IDX], L, R], 1) - J[:, :1]
        out.extend(np.split(pts.cpu().numpy(), np.cumsum(list(map(len, x)))[:-1]))
    return out


def swap(texts, lengths):
    # Sample a different prompt near the predicted frame count, without using GT
    rng = np.random.default_rng(713)
    return [
        int(
            rng.choice(
                [j for j in np.argsort(abs(lengths - frame_count))[:48] if texts[i] != texts[j]]
            )
        )
        for i, frame_count in enumerate(lengths)
    ]


def generate(model, items, n, seed, cfg=1.0):
    def fixed(tids, tm, lang):
        return dict(total_dur=torch.tensor(next(it), device=tids.device) / 2.0)

    it = iter(n[i : i + 16] for i in range(0, len(n), 16))
    with patch.object(model.model, "predict_duration", fixed):
        pred = model.generate(items, batch_size=16, draw=seed, cfg_scale=cfg)
    assert np.array_equal(list(map(len, pred)), n)
    return pred


def run(ds, fk):
    s = split(ds)
    ids = np.sort(np.random.default_rng(1313).choice(len(s.inputs), 192, replace=False))
    labels = np.asarray(groups(ds, s))[ids]
    items = [s.inputs[i] for i in ids]
    gt = [s.targets[i] for i in ids]
    data = load(ds, "pose")
    n = np.array(list(map(len, data)))
    others = swap([it["text"] for it in s.inputs], n)
    changed = [dict(s.inputs[i], text=s.inputs[others[i]]["text"]) for i in ids]
    bundle = ROOT / f"{ds}.pt" if ds != "csl" else ROOT.parent / "csl/bind_600_0/inference.pt"
    model = BiDiFlowSigner(bundle)
    ref = [decompose(x, y) for x, y in zip(fk_all(fk, gt), gt)]
    report = {"ids": ids.tolist(), "decoy": [others[i] for i in ids]}
    for arm, inputs, length, seed, cfg in [
        ("normal", items, n[ids], 0, 1.0),
        ("swap", changed, n[ids], 0, 1.0),
        ("seed", items, n[ids], 1, 1.0),
        ("oracle", items, np.array(list(map(len, gt))), 0, 1.0),
        ("cfg", items, n[ids], 0, 1.6),
    ]:
        pred = generate(model, inputs, length, seed, cfg)
        features = [decompose(x, y) for x, y in zip(fk_all(fk, pred), pred)]
        if arm == "normal":
            report["max_batch_diff"] = float(max(abs(x - data[i]).max() for x, i in zip(pred, ids)))
            orig = features
        rows = [score(p, g) for p, g in zip(features, ref)]
        if arm in ("swap", "seed"):
            for row, p, q in zip(rows, features, orig):
                for k, h in enumerate("LR"):
                    row[h + "motion_delta"] = 100 * norm(p[2][:, k] - q[2][:, k]).mean()
                    row[h + "orientation_delta"] = deg(tr(p[3][:, k]) @ q[3][:, k]).mean()
                    row[h + "finger_delta"] = 100 * norm(p[4][:, k, 4::4] - q[4][:, k, 4::4]).mean()
        keys = list(rows[0])
        mat = np.array([list(row.values()) for row in rows])
        if arm == "normal":
            base = mat
        report[arm] = dict(
            means=dict(zip(keys, mat.mean(0).tolist())),
            diff=dict(zip(keys, ci(mat[:, : base.shape[1]] - base, labels))),
        )
        print(ds, arm, mat.mean(0)[:6], flush=True)
        (HERE / f"{ds}_controls.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    fk = DifferentiableSMPLXFK().cuda().eval()
    for ds in ["how2sign", "phoenix", "csl"]:
        run(ds, fk)
