"""Regenerate draw 0, val only. Run in SLP root with PYTHONPATH=.:src."""

from pathlib import Path
import numpy as np
import yaml
from slp.data.sign_smplx import load_sign_smplx_split

BASE = Path("outputs/motion_alignment")
CACHE = BASE / "proposal12_val"
DATA = {
    "phoenix": ("phoenix_smplx", 519, "phoenix_s2"),
    "csl": ("csl_smplx", 1077, "csl_s2_v2"),
    "how2sign": ("how2sign_smplx_soke", 1722, "h2s_s2"),
}


def split(ds, tag="val"):
    assert tag in ("train", "val")
    return load_sign_smplx_split(
        yaml.safe_load(Path(f"configs/data/{DATA[ds][0]}.yaml").read_text()), tag
    )


if __name__ == "__main__":
    import torch
    from methods.motion_alignment.bidiflow_llm import BiDiFlowSigner, pack_bidiflow_checkpoint
    from slp.utils.seed import set_seed

    set_seed(0)
    CACHE.mkdir(exist_ok=True)
    for ds, (_, n, key) in DATA.items():
        items = split(ds).inputs
        assert len(set(x["name"] for x in items)) == len(items) == n
        path = BASE / f"bidiflow_llm/{ds}/bidiflow_qwen_{key}.pt"
        print(ds, path, flush=True)
        pack_bidiflow_checkpoint(BASE / "unipropflow/uni_codec_cget.pt", path, CACHE / "bundle.pt")
        signer = BiDiFlowSigner(CACHE / "bundle.pt")
        seqs = signer.generate(items, draw=0, batch_size=32, steps=4, cfg_scale=1.0)
        assert all(np.isfinite(m).all() and m.shape[1] == 133 for m in seqs)
        np.savez(CACHE / f"{ds}.npz", **dict(zip([x["name"] for x in items], seqs, strict=True)))
        print(ds, len(seqs), np.mean(list(map(len, seqs))), flush=True)
        del signer
        torch.cuda.empty_cache()
