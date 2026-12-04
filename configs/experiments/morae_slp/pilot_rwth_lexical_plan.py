"""Test whether ranking motion hypotheses preserves more caption information than regression."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_rwth_masked_targets import (
    MODES,
    TextPoseContext,
    forward,
    lexical_trials,
    partitions,
    same_context_pairs,
    train_projection,
)

ARMS = {"categorical": 0, "single_prototype": 1, "four_prototypes": 4}


def prototypes(feat, size):
    """Spherical prototypes in a PCA chart fit without validation clips."""
    xf = F.normalize(feat, dim=-1, eps=1e-6)
    center = F.normalize(xf.mean(0), dim=0)
    if size == 1:
        return center[None]
    current = [xf[torch.argmax(xf @ center)]]
    while len(current) < size:
        closest = (xf @ torch.stack(current).T).amax(dim=-1)
        current.append(xf[torch.argmin(closest)])
    centers = torch.stack(current)
    for _ in range(6):
        assigned = F.one_hot((xf @ centers.T).argmax(-1), num_classes=size).float()
        candidate = F.normalize(assigned.T @ xf, dim=-1, eps=1e-6)
        centers = torch.where(assigned.sum(0)[:, None] > 0, candidate, centers)
    return centers


class Planner(nn.Module):
    def __init__(self, input_dim, width, classes, geometry):
        super().__init__()
        self.encoder = TextPoseContext(input_dim, width)
        self.register_buffer("geometry", geometry)
        self.classifier = nn.Linear(width, classes if geometry is None else geometry.shape[-1])

    def forward(self, *inputs):
        scores = self.classifier(self.encoder(*inputs)).float()
        if self.geometry is None:
            return scores
        unit = F.normalize(scores, dim=-1)
        similarity = 8 * (unit @ self.geometry.flatten(0, 1).T)
        n_modes = self.geometry.shape[1]
        return similarity.reshape(len(unit), -1, n_modes).logsumexp(-1) - np.log(n_modes)


def train(bank, fit, labels, classes, geom, updates):
    torch.manual_seed(428)
    device = bank["pose"].device
    net = Planner(bank["text"].shape[-1], 192, classes, geom).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=6e-4, weight_decay=.02)
    rng = torch.Generator(device=device).manual_seed(848)
    for k in range(updates):
        ids = fit[torch.randint(len(fit), (64,), device=device, generator=rng)]
        keep = torch.rand((2, len(ids)), device=device, generator=rng) > .18
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = forward(net, bank, ids, keep[0], keep[1])
        loss = F.cross_entropy(logits, labels[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if (k + 1) % 400 == 0 or k + 1 == updates:
            print(k + 1, round(float(loss.detach()), 5), flush=True)
    return net.eval()


@torch.no_grad()
def logits_of(net, bank, ids, mode, peers=None):
    output = []
    for start in range(0, len(ids), 96):
        query = ids[start:start + 96]
        other = None if peers is None else peers[start:start + 96]
        flags = [torch.full_like(query, mode in ("joint", f"{k}_only"), dtype=torch.bool)
                 for k in ("context", "text")]
        output.append(forward(net, bank, query, *flags, other))
    return torch.cat(output)


@torch.no_grad()
def evaluate(net, bank, rows, dev, trials, partners, labels):
    device = labels.device
    dev = [i for i in dev if labels[i] >= 0]
    all_dev = torch.tensor(dev, device=device)
    row_of = {j: i for i, j in enumerate(dev)}
    held_labels = labels[all_dev]
    results = {}
    for mode in MODES:
        pred = logits_of(net, bank, all_dev, mode)
        top5 = pred.topk(min(5, pred.shape[-1]), dim=-1).indices
        points = defaultdict(list)
        for i, v in trials.items():
            logits = pred[row_of[i], labels[v[:, 0]]]
            margin = (logits[0] - logits[1:].amax()).item()
            points[rows[i]["name"]].append([float(margin > 0), margin])
        results[mode] = {
            "restricted_top1": float(np.mean([v[0] for p in points.values() for v in p])),
            "full_top1": (top5[:, 0] == held_labels).float().mean().item(),
            "full_top5": (top5 == held_labels[:, None]).any(1).float().mean().item(),
            "full_trials": len(all_dev), "by_clip": points,
        }
    if partners:
        pair = torch.tensor(partners, device=device)
        own = logits_of(net, bank, pair[:, 0], "joint")
        wrong = logits_of(net, bank, pair[:, 0], "joint", pair[:, 1])
        desired = labels[pair]
        good, swapped = own.gather(1, desired), wrong.gather(1, desired)
        gap = (good - swapped)
        gaps = (gap[:, 0] - gap[:, 1]).tolist()
        results["caption_swap"] = {"mean": float(np.mean(gaps)), "gaps": gaps}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=(0, 1), required=True)
    p.add_argument("--updates", type=int, default=1600)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stored = torch.load(args.cache, map_location="cpu", weights_only=True)
    rows, texts, clip_ids = stored["rows"], stored["captions"], stored["clips"].tolist()
    fit, held, signers = partitions(rows, texts, clip_ids, args.fold)
    trials = lexical_trials(rows, fit, held)
    partners = same_context_pairs(rows, trials, clip_ids, texts)
    counts = Counter(rows[i]["word"] for i in fit)
    vocab = {g: i for i, g in enumerate(sorted(g for g, n in counts.items() if n >= 5))}
    labels = torch.tensor([vocab.get(r["word"], -1) for r in rows], device=device)
    fit = torch.tensor([i for i in fit if rows[i]["word"] in vocab], device=device)
    bank = {k: stored[k].to(device) for k in ("pose", "context", "clips", "text", "valid")}
    bank["ord"] = torch.tensor([r["ordinal"] for r in rows], device=device)
    del stored
    print(args.fold, signers, "train", len(fit), "classes", len(vocab),
          "restricted queries", len(trials), flush=True)
    if not trials:
        raise ValueError("No eligible hard lexical alternatives")
    torch.manual_seed(2048)
    chart = train_projection(bank["pose"], fit)
    points = [chart[fit[labels[fit] == i]] for i in range(len(vocab))]
    result = {"held_out_signers": signers, "train_spans": len(fit), "classes": len(vocab),
              "trials": len(trials), "steps": args.updates, "arms": {}}
    for arm, modes in ARMS.items():
        print("starting", arm, flush=True)
        geom = torch.stack([prototypes(x, modes) for x in points]) if modes else None
        net = train(bank, fit, labels, len(vocab), geom, args.updates)
        data = evaluate(net, bank, rows, held, trials, partners, labels)
        result["arms"][arm] = data
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(arm, {k: v.get("restricted_top1") for k, v in data.items()}, flush=True)


if __name__ == "__main__":
    main()
