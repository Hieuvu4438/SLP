"""Read-only validation probes. Run at repo root with PYTHONPATH=.:src."""

import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence

from methods.chereme_anchor_flow.method import CAFSignInferenceBundle
from methods.chereme_anchor_flow.train import CORPORA, cmd_pack_bundle
from slp.data.sign_smplx import load_sign_smplx_split


@torch.no_grad()
def run(corpus, dest):
    root = Path("outputs/chereme_anchor_flow")
    ckpt = root / f"v23/stage4/{corpus}/caf_v23_s4_{corpus}.pt"
    cfg = yaml.safe_load(Path(CORPORA[corpus][0]).read_text())
    sp = load_sign_smplx_split(cfg, "val")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        bundle = Path(tmp) / "bundle.pt"
        cmd_pack_bundle(
            argparse.Namespace(
                codec_pt=root / "v20/caget/chereme_codec_caget.pt",
                ckpt=ckpt,
                steps_ode=6,
                cfg_scale=1.0,
                out_pt=bundle,
            )
        )
        b = CAFSignInferenceBundle(bundle)
    print(corpus, len(sp.inputs), b.uniform)
    assert all(x["src"] == corpus for x in sp.inputs)

    def save(mode, indices, seq):
        assert all(np.isfinite(p).all() for p in seq)
        np.savez(
            dest / f"{corpus}_{mode}.npz", **{str(i): p for i, p in zip(indices, seq, strict=True)}
        )
        print(corpus, mode, len(seq), np.mean(list(map(len, seq))))

    pred = b.generate(sp.inputs)
    save("free", range(len(pred)), pred)
    sub = np.linspace(0, len(pred) - 1, 150, dtype=int)
    items = [sp.inputs[i] for i in sub]
    gt = [sp.targets[i] for i in sub]
    lengths = np.array(list(map(len, gt)))
    print("gt", lengths.min(), lengths.max(), (lengths % 4 != 0).sum())

    # Force just the total, leaving predicted relative token durations unchanged.
    def force(items, lengths):
        original = b.llm.predict_duration
        stream = iter(lengths)

        def duration(*args):
            d = original(*args)
            d["total_units"] = torch.tensor([next(stream) / 4 for _ in args[0]], device=b.device)
            return d

        with patch.object(b.llm, "predict_duration", duration):
            return b.generate(items)

    save("matched", sub, b.generate(items))
    save("oracle", sub, force(items, lengths))
    scrambled = [dict(x, text=y["text"]) for x, y in zip(items, items[1:] + items[:1])]
    save("swap", sub, force(scrambled, [len(pred[i]) for i in sub]))
    recon = []
    for start in range(0, len(gt), 8):
        clips = [torch.tensor(x, device=b.device).float() for x in gt[start : start + 8]]
        data = pad_sequence(clips, batch_first=True)
        mask = (
            torch.arange(data.shape[1], device=b.device)[None]
            < torch.tensor(list(map(len, clips)), device=b.device)[:, None]
        )
        z, tm, _ = b.codec.encode(data, mask, b.fk)
        poses = b.codec.decode(z, tm, b.fk).pose_133.cpu().numpy()
        recon.extend(p[: len(x)].copy() for p, x in zip(poses, clips, strict=True))
    save("codec", sub, recon)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("corpora", nargs="+", choices=list(CORPORA))
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(0.20)
    for corpus in args.corpora:
        run(corpus, args.dest)
