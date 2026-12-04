"""Exact-content-disjoint text/motion assignment with duration-matched authentic pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.utils.extmath import randomized_svd

from configs.experiments.morae_slp.diagnose_generation import group, normalized
from configs.experiments.morae_slp.probe_conditional_subspace import DATA, split_fit
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci

TIMES = (0., .20, .50, .80, 1.)


def pool_data(folder, cfg):
    output = []
    source = cfg["data"]["source"]
    for split, label in (("train", "train"), ("val", "dev")):
        with np.load(folder/f"{source}_{label}_features.npz", allow_pickle=False) as data:
            values = dict(data)
        metadata = load_sign_smplx_split(cfg, split).inputs
        lookup = {row["name"]: normalized(row["text"]) for row in metadata}
        values["text"] = [lookup[name] for name in values["names"]]
        output.append(values)
    return output


def match_pairs(rows, indices, rng):
    """Greedy near-neighbor pairs with unique texts and two genuine assignments."""
    index = rng.permutation(indices).tolist()
    count = len(rows["tokens"])
    length = np.log(rows["duration"])
    token = np.log(rows["tokens"])
    available = np.zeros(count, dtype=bool)
    available[index] = True
    texts = np.array(rows["text"])
    out = []
    for i in index:
        if not available[i]:
            continue
        available[i] = False
        eligible = np.flatnonzero(available & (texts != texts[i]))
        if not len(eligible):
            continue
        cost = abs(length[eligible]-length[i]) + abs(token[eligible]-token[i])
        j = int(eligible[np.argmin(cost)])
        available[j] = False
        out.append((i, j))
    return np.asarray(out)


def standardize(train, dev, fit):
    mean = train[fit].mean(0)
    std = train[fit].std(0)
    floor = max(1e-6, .1*np.median(std))
    return (train-mean)/std.clip(floor), (dev-mean)/std.clip(floor)


class Matcher(nn.Module):
    def __init__(self, motion_dim, text_dim):
        super().__init__()
        self.motion = nn.Sequential(nn.Linear(motion_dim+1, 256), nn.LayerNorm(256), nn.GELU(),
                                    nn.Linear(256, 64))
        self.text = nn.Sequential(nn.Linear(text_dim, 256), nn.LayerNorm(256), nn.GELU(),
                                  nn.Linear(256, 64))

    def forward(self, motion, text, time):
        shape = (*motion.shape[:-1], 1)
        pose = self.motion(torch.cat((motion, time.expand(shape)), -1))
        pose = F.normalize(pose, dim=-1)
        text = F.normalize(self.text(text), dim=-1)
        return 8*((pose[:, 0]-pose[:, 1])*(text[:, 0]-text[:, 1])).sum(-1)


def fit_matcher(motion, text, rows, eligible, updates, device, seed):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Matcher(motion.shape[1], text.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    pairs = match_pairs(rows, eligible, rng)
    for step in range(updates):
        if step and step % 60 == 0:
            pairs = match_pairs(rows, eligible, rng)
        ids = pairs[rng.choice(len(pairs), 64, replace=False)]
        t = torch.rand((len(ids), 1, 1), device=device, generator=g)
        chosen = motion[ids]
        noisy = t*chosen + (1-t)*torch.randn(chosen.shape, device=device, generator=g)
        loss = F.softplus(-model(noisy, text[ids], t)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def logits(mdl, pose, text, pairs, device, seed):
    pair_pose, pair_text = pose[pairs], text[pairs]
    g = torch.Generator(device=device).manual_seed(seed)
    draws = torch.randn((8, *pair_pose.shape), device=device, generator=g)
    return {str(value): torch.stack([
        mdl(value*pair_pose+(1-value)*noise, pair_text, torch.tensor(value, device=device))
        for noise in draws[:1 if value == 1. else len(draws)]
    ]) for value in TIMES}


def audit(pred, cal, rows, pairs, source):
    cluster_pairs = [(group(source, rows["names"][i]), group(source, rows["names"][j]))
                     for i, j in pairs]
    measures = {}
    for time, result in pred.items():
        val = cal[time]
        inverse_temperature = min((0., .125, .25, .5, .75, 1., 1.5),
                                  key=lambda b: float(F.softplus(-b*val).mean()))
        correct = (result > 0).float() + .5*(result == 0.).float()
        scores = 100*correct.mean(0).cpu().numpy()
        ci = [cluster_bootstrap_ci(scores, [fn(q) for q in cluster_pairs], n_boot=4000)
              for fn in (min, max)]
        measures[time] = {
            "assignment_accuracy_percent": [float(scores.mean()), min(q[1] for q in ci),
                                            max(q[2] for q in ci)],
            "inverse_temperature_fit_on_train_cal": inverse_temperature,
            "pair_logloss": float(F.softplus(-result).mean()),
            "calibrated_pair_logloss": float(F.softplus(-inverse_temperature*result).mean()),
        }
    return measures


def run(cfg, source_folder, args, device):
    train, dev = pool_data(source_folder, cfg)
    source = cfg["data"]["source"]
    fit, cal, _ = split_fit(source, train, 1729)
    data = [standardize(train[key], dev[key], fit) for key in ("target", "embedding")]
    targets, embeddings = data
    _, _, text_basis = randomized_svd(embeddings[0][fit], n_components=192,
                                      random_state=1729)
    embeddings = standardize(*(e @ text_basis.T for e in embeddings), fit)
    text = [torch.as_tensor(a, device=device, dtype=torch.float32) for a in embeddings]
    # Compress the five temporal modes down to DC only or to equal-rank PCA.
    widths = train["widths"].tolist()
    start = np.cumsum([0]+[w*5 for w in widths])
    dc = np.concatenate([np.arange(x, x+w) for x, w in zip(start[:-1], widths, strict=True)])
    rng = np.random.default_rng(1732)
    cal_pairs = match_pairs(train, cal, rng)
    pairs = match_pairs(dev, np.arange(len(dev["names"])), rng)
    modes = {"ordered_modes": targets, "temporal_mean_only": [x[:, dc] for x in targets]}
    _, _, axes = randomized_svd(targets[0][fit], n_components=24, random_state=1729)
    modes["pca24"] = standardize(*(x @ axes.T for x in targets), fit)
    modes["duration_and_tokens"] = standardize(
        *(np.log(np.column_stack((a["duration"], a["tokens"]))) for a in (train, dev)), fit)
    report = {"dev_pairs": len(pairs), "seed": args.seed, "train_fit": len(fit),
              "train_cal": len(cal), "cal_pairs": len(cal_pairs),
              "median_absolute_log_length_difference": float(
                  np.median(abs(np.diff(np.log(dev["duration"][pairs]), axis=1)))),
              "median_absolute_log_token_difference": float(
                  np.median(abs(np.diff(np.log(dev["tokens"][pairs]), axis=1)))),
              "metrics": {}, "dev_assignments": dev["names"][pairs].tolist()}
    for name, values in modes.items():
        x, y = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in values]
        model = fit_matcher(x, text[0], train, fit, args.updates, device, args.seed)
        cal_score = logits(model, x, text[0], cal_pairs, device, 1740)
        dev_score = logits(model, y, text[1], pairs, device, 1741)
        report["metrics"][name] = audit(dev_score, cal_score, dev, pairs, source)
        print(source, name, report["metrics"][name]["1.0"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--updates", type=int, default=1400)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = {"features": str(args.features), "seed": args.seed, "updates": args.updates,
                "noise_draws_per_pair": 8,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/"plan.json").write_text(json.dumps(manifest, indent=2)+"\n")
    for name in DATA:
        cfg = load_yaml(Path("configs/data")/f"{name}.yaml")
        summary = run(cfg, args.features, args, device)
        (args.output/f"{cfg['data']['source']}.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
