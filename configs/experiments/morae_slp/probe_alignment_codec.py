"""Fixed-rate descriptor codec with cross-fitted text/motion assignment supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.probe_conditional_subspace import DATA, split_fit
from configs.experiments.morae_slp.probe_motion_text_matching import (
    fit_matcher,
    match_pairs,
    pool_data,
    standardize,
)
from configs.experiments.morae_slp.diagnose_generation import group
from slp.config import load_yaml
from slp.evaluation.metrics import cluster_bootstrap_ci


class Codec(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(dim, 192), nn.GELU(), nn.Linear(192, 24))
        self.decode = nn.Sequential(nn.Linear(24, 192), nn.GELU(), nn.Linear(192, dim))

    def forward(self, x):
        return self.decode(self.encode(x))


def train_codec(motion, text, teacher, dc, pairs, weight, device, seed, updates):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    codec = Codec(motion.shape[1]).to(device)
    opt = torch.optim.AdamW(codec.parameters(), lr=5e-4, weight_decay=1e-4)
    point = torch.tensor(1., device=device)
    with torch.no_grad():
        assignments = torch.sigmoid(teacher(motion[pairs][..., dc], text[pairs], point))
    for _ in range(updates):
        idx = rng.choice(len(pairs), 64, replace=False)
        chosen = pairs[idx]
        pose = motion[chosen]
        recon = codec(pose)
        loss = F.mse_loss(recon, pose)
        if weight:
            pred = teacher(recon[..., dc], text[chosen], point)
            loss = loss + weight*F.binary_cross_entropy_with_logits(pred, assignments[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return codec.eval()


@torch.inference_mode()
def evaluate(raw, reconstructed, text, pairs, scorer, dc, device):
    logits = scorer(reconstructed[pairs][..., dc], text[pairs], torch.tensor(1., device=device))
    accuracy = (logits.gt(0).float()+.5*logits.eq(0).float()).mean()
    return {"distortion": float(F.mse_loss(reconstructed, raw)),
            "assignment_accuracy_percent": float(accuracy*100),
            "pair_logloss_uncalibrated": float(F.softplus(-logits).mean())}


def direction_transfer(motion, text, pairs, teacher, scorer, rows, dc, source, device, seed):
    g = torch.Generator(device=device).manual_seed(seed+40)
    categories = [tuple(group(source, rows["names"][i]) for i in row) for row in pairs]
    mm = motion[pairs][..., dc]
    reference_noise = torch.randn((6, *mm.shape), device=device, generator=g)
    canvas = []
    for t in (.5, .8, 1.):
        time = torch.tensor(t, device=device)
        slopes = []
        for noise in reference_noise[:1 if t == 1. else len(reference_noise)]:
            state = (t*mm + (1-t)*noise).requires_grad_(True)
            gradient, = torch.autograd.grad(teacher(state, text[pairs], time).sum(), state)
            direction = F.normalize(gradient.flatten(1), dim=1).reshape_as(gradient)
            sign = 2*torch.randint(0, 2, gradient.shape, device=device, generator=g)-1
            control = direction*sign
            h = .07*np.sqrt(direction[0].numel())
            with torch.no_grad():
                changes = [
                    (scorer(state+h*u, text[pairs], time)-scorer(state-h*u, text[pairs], time))/2
                    for u in (direction, control)
                ]
            slopes.append(torch.stack(changes).cpu().numpy())
        directed, shuffled = np.stack(slopes).mean(0)
        ci = [cluster_bootstrap_ci(directed-shuffled, [fn(k) for k in categories], 4000)
              for fn in (min, max)]
        canvas.append({"time": t, "perturbation_rms": .07,
                       "independent_effect": float(directed.mean()),
                       "independent_signflip_effect": float(shuffled.mean()),
                       "difference_exploratory_ci95": [float((directed-shuffled).mean()),
                                                        min(x[1] for x in ci),
                                                        max(x[2] for x in ci)]})
    return canvas


def run(cfg, args, device):
    train, dev = pool_data(args.features, cfg)
    source = cfg["data"]["source"]
    fit, cal, groups = split_fit(source, train, args.seed)
    x, y = standardize(train["target"], dev["target"], fit)
    e, v = standardize(train["embedding"], dev["embedding"], fit)
    _, _, axes = randomized_svd(e[fit], n_components=192, random_state=args.seed)
    lang = [torch.as_tensor(z, dtype=torch.float32, device=device)
            for z in standardize(e @ axes.T, v @ axes.T, fit)]
    motion = [torch.as_tensor(z, dtype=torch.float32, device=device) for z in (x, y)]
    widths = train["widths"].tolist()
    cuts = np.cumsum([0]+[w*5 for w in widths])
    dc = np.concatenate([np.arange(a, a+w) for a,w in zip(cuts[:-1], widths, strict=True)])
    rng = np.random.default_rng(args.seed)
    unique = sorted({groups[i] for i in fit})
    chosen = set(rng.permutation(unique)[:len(unique)//2])
    lead = [i for i in fit if groups[i] in chosen]
    other = [i for i in fit if groups[i] not in chosen]
    teacher, independent = [
        fit_matcher(motion[0][:, dc], lang[0], train, indices, args.updates, device, args.seed+k)
        for k, indices in enumerate((lead, other), 1)
    ]
    teacher.requires_grad_(False)
    independent.requires_grad_(False)
    train_pairs = match_pairs(train, fit, rng)
    dev_pairs = match_pairs(dev, np.arange(len(y)), rng)
    controls = {"raw": {"teacher": evaluate(motion[1], motion[1], lang[1], dev_pairs,
                                             teacher, dc, device),
                        "independent": evaluate(motion[1], motion[1], lang[1], dev_pairs,
                                                independent, dc, device)}}
    for w in (0., .1, .3):
        codec = train_codec(motion[0], lang[0], teacher, dc, train_pairs, w, device,
                            args.seed, args.updates)
        with torch.inference_mode():
            decoded = codec(motion[1])
        controls[str(w)] = {
            name: evaluate(motion[1], decoded, lang[1], dev_pairs, scorer, dc, device)
            for name, scorer in (("teacher", teacher), ("independent", independent))
        }
    report = {"split": "train+val", "train_fit": len(fit), "train_cal_unused": len(cal),
              "teacher_a_fit": len(lead), "teacher_b_fit": len(other),
              "dev_pairs": len(dev_pairs), "codec_rank": 24, "results": controls,
              "dev_pair_ids": dev["names"][dev_pairs].tolist(),
              "direction_transfer": direction_transfer(
                  motion[1], lang[1], dev_pairs, teacher, independent, dev, dc,
                  source, device, args.seed)}
    print(source, report["results"], flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--updates", type=int, default=1800)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (args.output/"plan.json").write_text(json.dumps({
        "features": str(args.features), "seed": args.seed, "updates": args.updates,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2)+"\n")
    for key in DATA:
        cfg = load_yaml(Path("configs/data")/f"{key}.yaml")
        report = run(cfg, args, device)
        (args.output/f"{cfg['data']['source']}.json").write_text(
            json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
