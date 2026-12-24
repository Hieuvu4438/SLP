"""Compare against S2b using the same input batches and noise at the S4 length."""

import argparse
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from infer import CAFSignInferenceBundle, cmd_pack_bundle
from probes import measure, split, state
from methods.chereme_anchor_flow.geometry import KinemaSMPLX


@torch.no_grad()
def run(dest):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.2)
    root = Path("outputs/chereme_anchor_flow")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        file = Path(tmp) / "bundle.pt"
        cmd_pack_bundle(
            argparse.Namespace(
                codec_pt=root / "v20/caget/chereme_codec_caget.pt",
                ckpt=root / "v22/stage2/caf_v22_s2b_full.pt",
                steps_ode=6,
                cfg_scale=1.0,
                out_pt=file,
            )
        )
        b = CAFSignInferenceBundle(file)
    fk = KinemaSMPLX().eval()
    for corpus in ("phoenix", "csl", "how2sign"):
        sp = split(corpus)
        seq = np.load(dest / f"{corpus}_matched.npz")
        ix = list(map(int, seq.files))
        lengths = iter([len(seq[str(i)]) for i in ix])
        original = b.llm.predict_duration

        def duration(*args):
            d = original(*args)
            d["total_units"] = torch.tensor([next(lengths) / 4 for _ in args[0]], device=b.device)
            return d

        with patch.object(b.llm, "predict_duration", duration):
            out = b.generate([sp.inputs[i] for i in ix])
        rows = []
        for i, x in zip(ix, out, strict=True):
            assert len(x) == len(seq[str(i)])
            rows.append(dict(idx=i, mode="s2", **measure(state(fk, x), state(fk, sp.targets[i]))))
        df = pd.DataFrame(rows)
        df.to_csv(dest / f"{corpus}_s2.csv", index=False)
        print(
            corpus,
            df[["body", "hand", "amp", "wrist", "tip", "so3"]].mean(),
            (df.near_p < 15).sum(),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
