"""Reproduce validation predictions. No test loader."""

import torch
import numpy as np
from pathlib import Path
from generate_val import split, DATA, BASE
from geometry import extract, SMPLXJoints
from methods.motion_alignment.bidiflow_llm import BiDiFlowSigner, pack_bidiflow_checkpoint

HERE = Path(__file__).resolve().parent
ROOT = BASE / "bind" / "audit13"


def load(ds, arm):
    with np.load(ROOT / f"{ds}_{arm}.npz") as z:
        return np.split(z["x"], np.cumsum(z["sizes"])[:-1])


def save(ds, arm, x):
    np.savez(ROOT / f"{ds}_{arm}.npz", x=np.concatenate(x), sizes=list(map(len, x)))


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    fk = SMPLXJoints(device="cuda")
    for ds in ("csl", "phoenix", "how2sign"):
        sp = split(ds)
        assert len(sp.inputs) == DATA[ds][1]
        gt = list(sp.targets)
        src = BASE / "bind" / ds / "bind_600_0"
        if ds == "csl":
            with np.load(src / "val_predictions.npz") as z:
                pred = [z[x["name"]] for x in sp.inputs]
        else:
            model = BiDiFlowSigner(
                pack_bidiflow_checkpoint(
                    BASE / "unipropflow/uni_codec_cget.pt", src / "model.pt", ROOT / f"{ds}.pt"
                )
            )
            pred = model.generate(sp.inputs, draw=0, batch_size=32)
            del model
            torch.cuda.empty_cache()
        for i in range(1, 4):
            with np.load(BASE / f"bind/render_val/{ds}_{i}.npz") as z:
                assert np.allclose(z["pred"], pred[int(z["idx"])], atol=1e-4)
        save(ds, "pose", pred)
        for label, arr in [("gt", gt), ("pred", pred)]:
            save(ds, label, [x.numpy() for x in extract(fk, arr)])
        print(ds, "ready", flush=True)
