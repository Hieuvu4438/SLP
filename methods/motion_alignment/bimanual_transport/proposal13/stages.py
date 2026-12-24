"""Localization of articulation failures. Equal-probability validation clips. Spectra in nominal loader time."""

import numpy as np
import json
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import periodogram
from prepare import load, split, ROOT, HERE, BASE, BiDiFlowSigner, pack_bidiflow_checkpoint
from geometry import load as old
from intervene import fk_all
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.core.codec import build_codec
from torch.nn.utils.rnn import pad_sequence
from diagnose import norm


def stat(x, fs):
    w = x[:, 5:7] - x[:, :1]
    vel = norm(np.diff(gaussian_filter1d(w, 2, axis=0), axis=0))
    jerk = norm(np.diff(w, n=3, axis=0))
    amp = w.var(0).sum(-1) ** 0.5
    f, s = periodogram(w, fs=fs, window="hann", axis=0)
    power = s.sum(-1) * (fs / len(x))
    result = {}
    for j, side in enumerate("LR"):
        for k, y in dict(
            amp=100 * amp[j],
            speed=100 * vel[:, j].mean(),
            jerk=100 * jerk[:, j].mean(),
            low=(w[:, j, 1] < -0.35).mean(),
            high=(w[:, j, 1] > 0).mean(),
            lf=100 * power[(f > 0) & (f <= 3), j].sum() ** 0.5,
            hf=100 * power[f > 4, j].sum() ** 0.5,
        ).items():
            result[side + k] = float(y)
    result["Lfast"] = float(vel[:, 0].mean() > vel[:, 1].mean())
    result["close"] = float((norm(w[:, 0] - w[:, 1]) < 0.15).mean())
    result["head"] = float(100 * x[:, 11].var(0).sum() ** 0.5)
    result["head_delta"] = float(100 * norm(np.diff(x[:, 11], axis=0)).mean())
    return result


def reduce(arr, ds):
    vals = [stat(x, 24 if ds == "how2sign" else 25) for x in arr]
    return {k: [float(f([a[k] for a in vals])) for f in (np.mean, np.median)] for k in vals[0]}


@torch.no_grad()
def decode(codec, gt):
    preds = []
    for i in range(0, len(gt), 8):
        lens = [len(x) for x in gt[i : i + 8]]
        x = pad_sequence([torch.tensor(t) for t in gt[i : i + 8]], batch_first=True).cuda()
        m = (
            torch.arange(x.shape[1], device=x.device)[None]
            < torch.tensor(lens, device=x.device)[:, None]
        )
        y = codec.encode(x, m, sample_posterior=False)
        p = codec.decode(y.mu, y.token_mask).cpu().numpy()
        preds.extend([z[:n] for z, n in zip(p, lens)])
    return preds


def main():
    ck = BASE / "unipropflow/uni_codec_cget.pt"
    uc = torch.load(ck, map_location="cpu", weights_only=True)
    codec = build_codec(uc["codec_cfg"]).cuda().eval()
    codec.load_state_dict(uc["codec"])
    fk = DifferentiableSMPLXFK().cuda().eval()
    result = {}
    for ds in ("how2sign", "phoenix", "csl"):
        x = {}
        sp = split(ds)
        ids = np.sort(np.random.default_rng(1313).choice(len(sp.inputs), 192, replace=False))
        for arm in ("gt", "A4", "P5", "B", "pred"):
            seq = load(ds, arm) if arm in ("gt", "pred") else old(ds, arm)
            x[arm] = reduce([seq[i] for i in ids], ds)
        x["codec"] = reduce(fk_all(fk, decode(codec, [sp.targets[i] for i in ids])), ds)
        for name, path in [
            ("multi", BASE / "bidiflow_llm/multi/bidiflow_qwen_multi_s1.pt"),
            ("base", BASE / "bind" / ds / "base_600_0/model.pt"),
        ]:
            model = BiDiFlowSigner(pack_bidiflow_checkpoint(ck, path, ROOT / "temp.pt"))
            y = model.generate([sp.inputs[i] for i in ids], draw=0, batch_size=16)
            x[name] = reduce(fk_all(fk, y), ds)
            del model
        result[ds] = x
        (HERE / "stages.json").write_text(json.dumps(result, indent=2))
        print(ds, "done", flush=True)


if __name__ == "__main__":
    main()
