"""Representation probes for the guided-VAE study (analysis only; reads train and DEV).

Three questions, each with a matched control (docs/RESEARCH_GUIDED_VAE.md):

* gloss   H1. Does a frozen encoder carry sign meaning beyond the pose? Linear multi-label
          probe of the top-K glosses from clip-mean features; macro AP on dev. Every encoder is
          also reduced to the same width with a train-fitted PCA, and the probe is refitted on
          5 %, 20 % and 100 % of the train clips (three draws below 100 %). Paired clip
          bootstrap of the mAP difference against the best random encoder and the raw pose.
* r2      H1. How much of the frame features is a linear function of the local pose?
          Ridge readout of the 768-D features from a +-2-frame window of pose and velocity;
          R^2 on dev frames (variance-weighted over feature channels).
* detail  H2. Where does a codec lose geometric detail? decode(posterior mean) of dev clips
          through the exact SMPL-X rig: per-frame hand (wrist-relative) and upper-body
          (pelvis-relative) joint error in cm, binned by the ground-truth hand speed quartiles.

Encoders: ``--jepa`` (a Sign-JEPA teacher), ``--random-seeds`` (same architecture, randomly
initialised and frozen), and the encoders and 64-D latents of ``--codec name=ae.pt`` arms.

    python -m methods.morae_slp.representation_probe --data phoenix_smplx \
        --jepa outputs/morae_slp/pretrain/jepa_union/jepa.pt --random-seeds 0,1,2 \
        --codec jepa_codec=outputs/morae_slp/pretrain/ae_union_jepa_d64/ae.pt \
        --codec ae=.../codecs/seed0/ae/ae.pt --gloss --r2 --detail --out probes.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from slp import config as config_lib
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import multilabel_average_precision

from .alignment import build_guide
from ..core.autoencoder import PoseFKLoss
from ..core.data import load_pose, valid_frames, with_velocity
from ..v3.diagnostics import _labels, _linear_probe, ridge_fit, ridge_predict
from ..core.stages import load_jepa, load_space, resolve

FRACTIONS = (0.05, 0.2, 1.0)
_START = time.perf_counter()


def log(message: str) -> None:
    print(f"[{time.perf_counter() - _START:8.1f}s] {message}", file=sys.stderr, flush=True)

DRAWS = 3
MIN_SUBSET = 100  # smallest label subset (clips) worth a probe
WINDOW = 2


# ----------------------------------------------------------------------------- feature extraction
class Extractor:
    """Frame features [T, C] of one clip for a named source."""

    def __init__(self, name: str, kind: str, module, device: torch.device):
        self.name, self.kind, self.module, self.device = name, kind, module, device

    @torch.no_grad()
    def batch(self, poses: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if self.kind == "raw":
            return poses.float() * valid_frames(lengths, poses.shape[1]).unsqueeze(-1)
        if self.kind == "guide":
            return self.module(poses, lengths)
        if self.kind == "codec_features":
            return self.module.features(poses, lengths).float()
        if self.kind == "codec_latent":
            mean, _ = self.module.posterior(poses, lengths)
            return mean.float()
        raise ValueError(self.kind)


def _batches(split, indices: list[int], size: int):
    """Length-sorted batches of (indices, padded poses, lengths) to limit padding."""
    order = sorted(indices, key=lambda i: len(split.targets[i]))
    for start in range(0, len(order), size):
        chunk = order[start:start + size]
        poses = [torch.from_numpy(load_pose(split, i)) for i in chunk]
        lengths = torch.tensor([len(p) for p in poses])
        yield chunk, torch.nn.utils.rnn.pad_sequence(poses, batch_first=True), lengths


@torch.no_grad()
def extract(split, indices: list[int], extractors: list[Extractor], frames: dict[int, np.ndarray],
            device: torch.device, batch_size: int = 32) -> tuple[dict, dict]:
    """Clip means {name: [N, C]} in ``indices`` order and frame rows {name: [F, C]} at the
    frames listed in ``frames`` (clip index -> frame ids), in ``frames`` key order."""
    pooled = {e.name: {} for e in extractors}
    picked = {e.name: {} for e in extractors}
    for chunk, poses, lengths in _batches(split, indices, batch_size):
        poses, lengths = poses.to(device), lengths.to(device)
        valid = valid_frames(lengths, poses.shape[1])
        for e in extractors:
            feats = e.batch(poses, lengths)
            means = ((feats * valid.unsqueeze(-1)).sum(1) / lengths[:, None]).cpu().numpy()
            for row, i in enumerate(chunk):
                pooled[e.name][i] = means[row]
                if i in frames:
                    picked[e.name][i] = feats[row, torch.as_tensor(frames[i], device=device)
                                              ].float().cpu().numpy()
    clip = {n: np.stack([v[i] for i in indices]) for n, v in pooled.items()}
    rows = {n: (np.concatenate([v[i] for i in frames]) if frames else None)
            for n, v in picked.items()}
    return clip, rows


def interior_frames(split, indices: list[int], count: int, rng: np.random.Generator
                    ) -> dict[int, np.ndarray]:
    out = {}
    for i in indices:
        n = len(split.targets[i])
        lo, hi = n // 8, n - n // 8
        pool = np.arange(lo, max(hi, lo + 1))
        out[i] = np.sort(rng.choice(pool, min(count, len(pool)), replace=False))
    return out


def pose_windows(split, frames: dict[int, np.ndarray]) -> np.ndarray:
    """[F, (2W+1) * 266] pose + velocity in a +-WINDOW frame window (edges clamped)."""
    rows = []
    for i, pick in frames.items():
        pose = torch.from_numpy(load_pose(split, i))[None]
        u = with_velocity(pose, torch.tensor([pose.shape[1]]))[0].numpy()
        n = len(u)
        offsets = np.arange(-WINDOW, WINDOW + 1)
        idx = np.clip(pick[:, None] + offsets[None], 0, n - 1)
        rows.append(u[idx].reshape(len(pick), -1))
    return np.concatenate(rows)


# ----------------------------------------------------------------------------- gloss probe
def pca_fit(x: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    return mu, vt[:dim].T


def _probe_scores(xtr, ytr, xva, yva, device) -> tuple[float, np.ndarray]:
    """dev mAP and the dev scores of the selected probe (for the paired bootstrap)."""
    result = _linear_probe(xtr, ytr, xva, yva, device)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    # Refit once more with the chosen decay to keep the scores (the helper returns only mAP).
    xt = torch.tensor((xtr - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.tensor(ytr, dtype=torch.float32, device=device)
    layer = torch.nn.Linear(xt.shape[1], yt.shape[1]).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=1e-2, weight_decay=result["weight_decay"])
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(layer(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        scores = layer(torch.tensor((xva - mu) / sd, dtype=torch.float32, device=device)
                       ).cpu().numpy()
    return multilabel_average_precision(scores, yva), scores


def paired_bootstrap(a: np.ndarray, b: np.ndarray, labels: np.ndarray, rng: np.random.Generator,
                     resamples: int = 300) -> dict:
    """mAP(a) - mAP(b) over dev clips resampled with replacement (labels kept with clips)."""
    base = multilabel_average_precision(a, labels) - multilabel_average_precision(b, labels)
    deltas = []
    n = len(labels)
    for _ in range(resamples):
        pick = rng.integers(0, n, n)
        y = labels[pick]
        if not y.any(0).any():
            continue
        deltas.append(multilabel_average_precision(a[pick], y)
                      - multilabel_average_precision(b[pick], y))
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": float(base), "ci95": [float(low), float(high)], "resamples": len(deltas)}


def gloss_study(train, val, clip_train: dict, clip_val: dict, train_idx: list[int],
                dev_idx: list[int], device, rng: np.random.Generator, top: int, pca_dim: int
                ) -> dict:
    counts: dict[str, int] = {}
    for i in train_idx:
        for g in set((train.inputs[i].get("gloss") or "").split()):
            counts[g] = counts.get(g, 0) + 1
    vocab = {g: j for j, g in enumerate(sorted(counts, key=lambda g: (-counts[g], g))[:top])}
    ytr = _labels(train, train_idx, vocab)
    yva = _labels(val, dev_idx, vocab)
    if not yva.any() or not ytr.any():
        return {"skipped": "no positive gloss label among the probed clips"}
    out: dict = {"labels": len(vocab), "train_clips": len(train_idx), "dev_clips": len(dev_idx),
                 "pca_dim": pca_dim, "features": {}}
    full_scores = {}
    for name in clip_train:
        variants = {"native": (clip_train[name], clip_val[name])}
        if clip_train[name].shape[1] > pca_dim:
            mu, basis = pca_fit(clip_train[name], pca_dim)
            variants[f"pca{pca_dim}"] = ((clip_train[name] - mu) @ basis,
                                         (clip_val[name] - mu) @ basis)
        entry = {"dim": int(clip_train[name].shape[1])}
        log(f"  probe {name} ({', '.join(variants)})")
        for variant, (xtr, xva) in variants.items():
            per_fraction = {}
            for fraction in FRACTIONS:
                if fraction >= 1.0:
                    m, scores = _probe_scores(xtr, ytr, xva, yva, device)
                    full_scores[(name, variant)] = scores
                    per_fraction["1.0"] = {"map": m}
                    continue
                size = round(fraction * len(xtr))
                if size < MIN_SUBSET:
                    per_fraction[str(fraction)] = {"skipped": f"{size} clips < {MIN_SUBSET}"}
                    continue
                maps = []
                for draw in range(DRAWS):
                    pick = np.random.default_rng(1000 * draw + int(fraction * 100)).permutation(
                        len(xtr))[:size]
                    maps.append(_linear_probe(xtr[pick], ytr[pick], xva, yva, device)["dev_map"])
                per_fraction[str(fraction)] = {"map": float(np.mean(maps)),
                                               "std": float(np.std(maps, ddof=1)), "draws": maps}
            entry[variant] = per_fraction
        pca = f"pca{pca_dim}"
        if pca not in variants:  # already at most pca_dim wide: the native probe is the PCA one
            entry[pca] = entry["native"]
            full_scores[(name, pca)] = full_scores[(name, "native")]
        out["features"][name] = entry
    # Paired comparisons at 100 % of the labels.
    randoms = [n for n in clip_train if n.startswith("random")]
    comparisons = {}
    for variant in ("native", f"pca{pca_dim}"):
        best_random = None
        if randoms:
            best_random = max((r for r in randoms if (r, variant) in full_scores),
                              key=lambda r: out["features"][r][variant]["1.0"]["map"],
                              default=None)
        for name in clip_train:
            if (name, variant) not in full_scores or name.startswith("random") or name == "raw":
                continue
            refs = {"raw": ("raw", variant if ("raw", variant) in full_scores else "native")}
            if best_random is not None:
                refs["best_random"] = (best_random, variant)
            for label, ref in refs.items():
                if ref not in full_scores:
                    continue
                comparisons[f"{name}/{variant}-{label}"] = {
                    "reference": f"{ref[0]}/{ref[1]}",
                    **paired_bootstrap(full_scores[(name, variant)], full_scores[ref], yva, rng)}
    out["comparisons"] = comparisons
    return out


# ----------------------------------------------------------------------------- frame R^2
def r2_score(target: np.ndarray, predicted: np.ndarray) -> float:
    resid = ((target - predicted) ** 2).sum()
    total = ((target - target.mean(0)) ** 2).sum()
    return float(1 - resid / max(total, 1e-12))


def r2_study(x_train: np.ndarray, x_dev: np.ndarray, rows_train: dict, rows_dev: dict) -> dict:
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
    xtr, xdv = (x_train - mu) / sd, (x_dev - mu) / sd
    hold = np.arange(len(xtr)) % 10 == 0
    out = {"inputs": int(xtr.shape[1]), "train_frames": len(xtr), "dev_frames": len(xdv),
           "features": {}}
    for name, ytr in rows_train.items():
        if name == "raw":
            continue
        ydv = rows_dev[name]
        scores = {a: r2_score(ytr[hold], ridge_predict(xtr[hold], ridge_fit(xtr[~hold], ytr[~hold], a)))
                  for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)}
        alpha = max(scores, key=scores.get)
        w = ridge_fit(xtr, ytr, alpha)
        out["features"][name] = {"alpha": alpha, "dev_r2": r2_score(ydv, ridge_predict(xdv, w)),
                                 "dim": int(ytr.shape[1])}
    return out


# ----------------------------------------------------------------------------- detail by speed
@torch.no_grad()
def detail_study(codecs: dict, val, indices: list[int], fk: PoseFKLoss, device) -> dict:
    """Per-frame joint error (cm) of decode(mean) binned by ground-truth hand-speed quartiles."""
    errors = {name: {"hand": [], "body": []} for name in codecs}
    speeds = []
    for chunk, poses, lengths in _batches(val, indices, 16):
        poses, lengths = poses.to(device), lengths.to(device)
        valid = valid_frames(lengths, poses.shape[1])
        tb, th = fk.points(poses)
        speed = torch.zeros(th.shape[:2], device=device)
        speed[:, 1:] = (th[:, 1:] - th[:, :-1]).norm(dim=-1).mean(-1)
        speed[:, 0] = speed[:, 1] if speed.shape[1] > 1 else 0
        inner = valid.clone()
        inner[:, 0] = False  # the first frame has no velocity
        speeds.append(speed[inner].cpu().numpy())
        for name, space in codecs.items():
            mean, _ = space.posterior(poses, lengths)
            recon = space.decode(mean, lengths)
            pb, ph = fk.points(recon)
            errors[name]["hand"].append((ph - th).norm(dim=-1).mean(-1)[inner].cpu().numpy())
            errors[name]["body"].append((pb - tb).norm(dim=-1).mean(-1)[inner].cpu().numpy())
    speed = np.concatenate(speeds)
    edges = np.quantile(speed, [0.25, 0.5, 0.75])
    bins = np.digitize(speed, edges)
    out = {"frames": int(len(speed)), "hand_speed_quartile_edges_cm_per_frame": edges.tolist(),
           "codecs": {}}
    for name, parts in errors.items():
        entry = {}
        for part, values in parts.items():
            err = np.concatenate(values)
            per_q = [float(err[bins == q].mean()) for q in range(4)]
            entry[part] = {"mean_cm": float(err.mean()), "by_speed_quartile_cm": per_q,
                           "fast_over_slow": per_q[3] / max(per_q[0], 1e-9)}
        out["codecs"][name] = entry
    return out


# ----------------------------------------------------------------------------- CLI
def parse_codecs(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path or name in out or name == "raw" or name.startswith("random"):
            raise ValueError(f"--codec must be a unique name=path (not raw/random*), got {item!r}")
        out[name] = path
    return out


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--jepa", default=None, help="Sign-JEPA checkpoint whose teacher is probed")
    p.add_argument("--random-seeds", default="0,1,2")
    p.add_argument("--codec", action="append", default=[], help="name=ae.pt (repeatable)")
    p.add_argument("--gloss", action="store_true")
    p.add_argument("--r2", action="store_true")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--top-glosses", type=int, default=300)
    p.add_argument("--pca-dim", type=int, default=64)
    p.add_argument("--r2-clips", type=int, default=800)
    p.add_argument("--r2-frames", type=int, default=24)
    p.add_argument("--detail-clips", type=int, default=519)
    p.add_argument("--limit", type=int, default=None, help="debug: limit train and dev clips")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    codecs_paths = parse_codecs(args.codec)
    if not (args.gloss or args.r2 or args.detail):
        sys.exit("choose at least one of --gloss/--r2/--detail")
    if args.detail and not codecs_paths:
        sys.exit("--detail needs at least one --codec")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    rng = np.random.default_rng(args.seed)
    cfg = config_lib.compose("morae_slp", args.data, [])
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    train_idx = list(range(len(train)))[:args.limit]
    dev_idx = list(range(len(val)))[:args.limit]
    result: dict = {"data": args.data, "seed": args.seed, "jepa": args.jepa,
                    "codecs": codecs_paths, "train_clips": len(train_idx), "dev_clips": len(dev_idx)}

    spaces = {name: load_space(path, device)[0] for name, path in codecs_paths.items()}
    if args.gloss or args.r2:
        extractors = [Extractor("raw", "raw", None, device)]
        if args.jepa:
            jepa, arch = load_jepa(args.jepa, torch.device("cpu"))
            from .alignment import GuideEncoder

            guide = GuideEncoder(jepa.teacher, arch["input_velocity"], arch["feature_layers"])
            extractors.append(Extractor("jepa_teacher", "guide", guide.to(device), device))
            del jepa
        jepa_cfg = cfg["method"]["jepa"]
        seeds = [int(s) for s in args.random_seeds.split(",") if s.strip()]
        for seed in seeds:
            guide, _ = build_guide({"target": "random", "random_seed": seed}, jepa_cfg, device)
            extractors.append(Extractor(f"random{seed}", "guide", guide, device))
        for name, space in spaces.items():
            if space.kind != "raw":
                extractors.append(Extractor(f"{name}/encoder", "codec_features", space, device))
                extractors.append(Extractor(f"{name}/latent", "codec_latent", space, device))
        result["sources"] = [e.name for e in extractors]
        r2_train = sorted(rng.permutation(train_idx)[:args.r2_clips].tolist()) if args.r2 else []
        r2_dev = sorted(rng.permutation(dev_idx)[:max(1, args.r2_clips // 2)].tolist()) if args.r2 else []
        f_train = interior_frames(train, r2_train, args.r2_frames, rng)
        f_dev = interior_frames(val, r2_dev, args.r2_frames, rng)
        gloss = args.gloss and bool(train.inputs[0].get("gloss"))
        # Clip means are needed for every clip only by the gloss probe.
        ext_train = train_idx if gloss else r2_train
        ext_dev = dev_idx if gloss else r2_dev
        log(f"extracting {len(extractors)} sources on {len(ext_train)} train clips")
        clip_train, rows_train = extract(train, ext_train, extractors, f_train, device)
        log(f"extracting on {len(ext_dev)} dev clips")
        clip_val, rows_dev = extract(val, ext_dev, extractors, f_dev, device)
        if args.gloss:
            if not train.inputs[0].get("gloss"):
                result["gloss"] = {"skipped": "dataset has no glosses"}
            else:
                log("gloss probes")
                result["gloss"] = gloss_study(train, val, clip_train, clip_val, train_idx, dev_idx, device,
                                              np.random.default_rng(args.seed + 1),
                                              args.top_glosses, args.pca_dim)
        if args.r2:
            log("frame R^2")
            result["r2"] = r2_study(pose_windows(train, f_train), pose_windows(val, f_dev),
                                    rows_train, rows_dev)
    if args.detail:
        log("codec detail by hand speed")
        fk = PoseFKLoss(resolve(cfg["data"]["stats"])).to(device)
        idx = np.linspace(0, len(dev_idx) - 1, min(args.detail_clips, len(dev_idx)),
                          dtype=int).tolist()
        result["detail"] = detail_study(spaces, val, [dev_idx[i] for i in idx], fk, device)
    log("done")
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(out)
    print(json.dumps({k: v for k, v in result.items() if k in ("data", "sources")}, indent=2))
    return result


if __name__ == "__main__":
    main()
