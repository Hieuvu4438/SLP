"""Run with MaDiS interpreter. Audit ranking axes, duplicates and ordering, val only."""

from pathlib import Path
import json
import numpy as np
import torch
from configs.experiments.morae_slp import score_ssl_siclip as scorer
from slp.data.sign_smplx import load_stats

out = Path(__file__).resolve().with_name("mask_audit.json")
cache = Path("outputs/motion_alignment/proposal12_val").resolve()
source = load_stats(Path("third_party/SOKE/deps/stats"))
torch.set_num_threads(2)
results = {}
for ds in ["csl", "how2sign", "phoenix"]:
    root = cache / f"control_{ds}"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["split"] == "val"
    model, batch, stats, crop = scorer.load_scorer(ds)
    # One-line change in a private, in-memory copy of the already imported trusted local release.
    import inspect
    import textwrap

    fn = type(model).get_clip_logits
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count("valid_motion = motion_mask.squeeze(0)") == 1
    ns = dict(fn.__globals__)
    exec(
        src.replace(
            "valid_motion = motion_mask.squeeze(0)", "valid_motion = motion_mask.squeeze(2)"
        ),
        ns,
    )

    def corrected(data):
        return ns["get_clip_logits"](model, data)[1] / model.logit_scale.exp()

    txt = manifest["texts"]
    res = {}

    class Probe:
        def val_clip_forward(self, data):
            x = corrected(data)
            if not mats and arm == "B":
                p = torch.arange(len(x) - 1, -1, -1, device=x.device)
                y = corrected(dict(data, motion=data["motion"][p], length=data["length"][::-1]))
                z = model.val_clip_forward(data)
                res["diagonal_maxdiff"] = float((z.diag() - x.diag()).abs().max())
                assert res["diagonal_maxdiff"] < 1e-5
                assert (y - x[:, p]).abs().max().item() < 1e-4
                res["reverse_motion_maxdiff"] = [
                    float((y - x[:, p]).abs().max()),
                    float((y - x[p]).abs().max()),
                ]
            mats.append(x.clone())
            return x

    for arm in ["B", "B_freeze", "GT", "GT_delay"]:
        with np.load(root / arm / "predictions.npz") as z:
            rows = [z[k] for k in manifest["ids"]]
        mats = []
        result = scorer.evaluate(Probe(), batch, txt, rows, source, stats, crop)

        counts = []
        for j, mat in enumerate(mats):
            captions = np.array(txt[j * batch : j * batch + len(mat)])
            ranked = [
                x.argsort(dim=1, descending=True)[:, 0].cpu().numpy()
                for x in (mat, mat.T.contiguous())
            ]
            counts.extend(
                np.stack(
                    [z for r in ranked for z in [r == np.arange(len(r)), captions[r] == captions]],
                    1,
                )
            )
        res[arm] = (np.mean(counts, 0) * 100).tolist()
        np.save(cache / f"{ds}_{arm}_mask_audit.npy", counts)
    results[ds] = res
    print(ds, res, flush=True)
    out.write_text(json.dumps(results, indent=2))
    model = None
