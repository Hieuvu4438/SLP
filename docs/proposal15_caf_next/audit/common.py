"""Shared helpers for the read-only CAF-Sign audit (validation and train splits only)."""

import argparse
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from methods.chereme_anchor_flow.method import CAFSignInferenceBundle
from methods.chereme_anchor_flow.train import CORPORA, cmd_pack_bundle
from slp.data.sign_smplx import load_sign_smplx_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "proposal14_caf" / "audit"))
ROOT = Path("outputs/chereme_anchor_flow")
OUT = Path("outputs/caf_diag15")
NAMES = ("phoenix", "csl", "how2sign")
CKPT = {c: ROOT / f"v23/stage4/{c}/caf_v23_s4_{c}.pt" for c in NAMES}
S2B = ROOT / "v22/stage2/caf_v22_s2b_full.pt"


def split(corpus, name="val"):
    assert name in ("train", "val")
    cfg = yaml.safe_load(Path(CORPORA[corpus][0]).read_text())
    return load_sign_smplx_split(cfg, name)


def bundle(ckpt, steps=6, cfg_scale=1.0):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        f = Path(tmp) / "b.pt"
        cmd_pack_bundle(
            argparse.Namespace(
                codec_pt=ROOT / "v20/caget/chereme_codec_caget.pt",
                ckpt=ckpt,
                steps_ode=steps,
                cfg_scale=cfg_scale,
                out_pt=f,
            )
        )
        return CAFSignInferenceBundle(f)


@contextmanager
def forced_frames(b, frames):
    """Force only the total number of frames, keep the predicted relative word durations."""
    original, stream = b.llm.predict_duration, iter(frames)

    def duration(*args):
        d = original(*args)
        d["total_units"] = torch.tensor([next(stream) / 4 for _ in args[0]], device=b.device)
        return d

    with patch.object(b.llm, "predict_duration", duration):
        yield


def save(name, idx, seqs):
    f = OUT / "pred" / f"{name}.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    assert all(np.isfinite(s).all() for s in seqs)
    np.savez(f, **{str(i): s for i, s in zip(idx, seqs, strict=True)})
    print(name, len(seqs), float(np.mean([len(s) for s in seqs])), flush=True)


def load(name):
    z = np.load(OUT / "pred" / f"{name}.npz")
    return {int(k): z[k] for k in z.files}
