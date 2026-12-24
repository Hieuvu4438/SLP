"""Full validation with predicted durations. No test interface."""

import sys
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from ..bidiflow_llm import BiDiFlowSigner, pack_bidiflow_checkpoint
from ..core.geometry import DifferentiableSMPLXFK
from configs.experiments.motion_alignment.bidiflow_study import CORPORA
from scipy.ndimage import gaussian_filter1d


def measure(fk, x):
    j, _, _ = fk.forward_sparse(torch.as_tensor(x, device="cuda"), chunk=400)
    w = (j[:, 20:22] - j[:, 12:13]).cpu().numpy()
    speed = np.linalg.norm(np.diff(gaussian_filter1d(w, 2, axis=0), axis=0), axis=-1).mean(0)
    amp = np.sqrt(w.var(0).sum(-1))
    return [
        *amp,
        *speed,
        speed[0] > speed[1],
        (np.linalg.norm(w[:, 0] - w[:, 1], axis=-1) < 0.15).mean(),
    ]


@torch.no_grad()
def run(ds, out):
    sp = load_sign_smplx_split(yaml.safe_load(Path(CORPORA[ds]).read_text()), "val")
    ids = [it["name"] for it in sp.inputs]
    assert len(set(ids)) == len(ids) == dict(csl=1077, phoenix=519, how2sign=1722)[ds]
    bundle = pack_bidiflow_checkpoint(
        "outputs/motion_alignment/unipropflow/uni_codec_cget.pt",
        out / "model.pt",
        out / "bundle.pt",
    )
    model = BiDiFlowSigner(bundle)
    pred = model.generate(sp.inputs, draw=0, batch_size=16)
    del model
    bundle.unlink()
    assert all(np.isfinite(p).all() for p in pred)
    np.savez(out / "val.npz", **dict(zip(ids, pred, strict=True)))
    gt = list(sp.targets)
    fk = DifferentiableSMPLXFK().cuda().eval()
    scores = {"n": len(ids)}
    for name, seq in [("gt", gt), ("pred", pred)]:
        scores[name] = dict(
            zip(
                ["ampL", "ampR", "speedL", "speedR", "left_faster", "close"],
                np.mean([measure(fk, x) for x in seq], 0).tolist(),
            )
        )
    (out / "roles.json").write_text(json.dumps(scores, indent=2))
    scores.update(
        evaluate(
            pred,
            gt,
            [
                "soke_dtw_jpe_body",
                "soke_dtw_jpe_hand",
                "soke_dtw_jpe_all",
                "soke_speed_ratio_hand",
                "soke_speed_ratio_body",
            ],
        )
    )
    print(scores)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
