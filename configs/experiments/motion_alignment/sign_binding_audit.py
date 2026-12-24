"""Post-training CSL pilot. Run from repo root with PYTHONPATH=.:src:methods/motion_alignment/sign_binding/proposal12_sign_binding."""

from pathlib import Path
import json
import sys
import numpy as np
from binding import ci, cover, cov, features, make_pairs, matches, split
from geometry import extract
from slp.evaluation.smplx_fk import SMPLXJoints
from methods.motion_alignment.bidiflow_llm import BiDiFlowSigner, pack_bidiflow_checkpoint


def main(folder):
    sp = split("csl")
    pairs = make_pairs(split("csl", "train"), sp)
    fk = SMPLXJoints(device="cuda")
    gt = [features(x.numpy()) for x in extract(fk, list(sp.targets))]
    decoy = matches(sp, {i: len(x[0]) for i, x in enumerate(gt)}, pairs)
    groups = [sp.inputs[i]["text"] for i, j in pairs]
    rows = {}
    values = {}
    for arm in ("base", "bind", "shift", "self"):
        root = folder / f"{arm}_600_0"
        bundle = root / "inference.pt"
        pack_bidiflow_checkpoint(
            Path("outputs/motion_alignment/unipropflow/uni_codec_cget.pt"),
            root / "model.pt",
            bundle,
        )
        preds = BiDiFlowSigner(bundle).generate(sp.inputs, draw=0, batch_size=32)
        np.savez(
            root / "val_predictions.npz",
            **dict(zip([r["name"] for r in sp.inputs], preds, strict=True)),
        )
        f = [features(x.numpy()) for x in extract(fk, preds)]
        values[arm] = np.asarray(
            [cov(f[j], gt[i])[0] - cov(f[decoy[j]], gt[i])[0] for i, j in pairs]
        )
        rows[arm] = dict(
            delta=ci(values[arm], groups)[0],
            vs_base=ci(values[arm] - values["base"], groups)[0],
            coverage=np.mean([cover(x, y) for x, y in zip(f, gt, strict=True)], 0).tolist(),
        )
        print(arm, rows[arm], flush=True)
    rows["bind_vs_shift"] = ci(values["bind"] - values["shift"], groups)[0]
    (folder / "pilot_binding.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
