"""Compare reconstruction, PCA and Sign-JEPA targets under a shared masked predictor."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.probe_rwth_masked_prediction import CONTEXT_FRAMES, TARGET_FRAMES
from methods.morae_slp.data import POSE_DIM

MODES = ("joint", "text_only", "context_only", "neither")
ARMS = ("reconstruct", "pca", "jepa")
METRICS = ("full_top1", "hand_top1", "full_margin", "hand_mse", "hand_motion_ratio")


def partitions(rows, captions, clip_index, fold):
    dev = [i for i, row in enumerate(rows) if row["split"] == "val"]
    totals = Counter(rows[i]["signer"] for i in dev)
    chosen = [set(), set()]
    loads = [0, 0]
    for signer, count in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0])):
        group = int(loads[1] < loads[0])
        chosen[group].add(signer)
        loads[group] += count
    held = [i for i in dev if rows[i]["signer"] in chosen[fold]]
    seen_text = {" ".join(captions[clip_index[i]].casefold().split()) for i in held}
    seen_gloss = {rows[i]["transcript"] for i in held}
    seen_context = {tuple(rows[i]["context"]) for i in held}
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    excluded = {
        rows[i]["name"] for i in train
        if rows[i]["signer"] in chosen[fold] or rows[i]["transcript"] in seen_gloss
        or tuple(rows[i]["context"]) in seen_context
        or " ".join(captions[clip_index[i]].casefold().split()) in seen_text
    }
    return [i for i in train if rows[i]["name"] not in excluded], held, sorted(chosen[fold])


def lexical_trials(rows, fit, dev):
    all_options, gallery = defaultdict(set), defaultdict(list)
    for r in rows:
        if r["split"] == "train":
            all_options[tuple(r["context"])].add(r["word"])
    for i in fit:
        gallery[rows[i]["word"]].append(i)
    rng = np.random.default_rng(741)
    for examples in gallery.values():
        rng.shuffle(examples)
    queries = {}
    for i in dev:
        row = rows[i]
        options = [row["word"], *sorted(all_options[tuple(row["context"])] - {row["word"]})]
        if len(gallery[row["word"]]) < 5:
            continue
        examples = [gallery[word] for word in options if len(gallery[word]) >= 5]
        if len(examples) < 2:
            continue
        samples = min(24, min(map(len, examples)))
        queries[i] = np.array([e[:samples] for e in examples])
    return queries


def same_context_pairs(rows, held, clips, captions):
    pools = defaultdict(list)
    for i in held:
        row = rows[i]
        pools[(row["signer"], tuple(row["context"]))].append(i)
    pairs = []
    used = set()
    for indices in pools.values():
        for i in indices:
            a = rows[i]
            if a["name"] in used:
                continue
            options = [j for j in indices if rows[j]["word"] != a["word"]
                       and rows[j]["name"] != a["name"] and rows[j]["name"] not in used
                       and captions[clips[i]] != captions[clips[j]]]
            if options:
                j = min(options, key=lambda k: abs(rows[k]["ordinal"] - a["ordinal"]))
                pairs.extend([(i, j), (j, i)])
                used.update((a["name"], rows[j]["name"]))
    return pairs


class TextPoseContext(nn.Module):
    def __init__(self, text_width, width):
        super().__init__()
        self.pose = nn.Sequential(nn.Flatten(), nn.Linear(CONTEXT_FRAMES * POSE_DIM, width),
                                  nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width))
        self.position = nn.Sequential(nn.Linear(1, width), nn.Tanh())
        self.text = nn.Linear(text_width, width)
        self.attention = nn.MultiheadAttention(width, num_heads=4, batch_first=True)
        self.null_text = nn.Parameter(torch.zeros(1, 1, width))
        self.trunk = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                   nn.Linear(2 * width, width), nn.GELU())

    def forward(self, context, ordinal, text, valid, use_context, use_text):
        q = self.position(ordinal[:, None])
        q = q + self.pose(context) * use_context[:, None]
        words = torch.cat((self.null_text.expand(len(q), -1, -1), self.text(text)), dim=1)
        keep = F.pad(valid & use_text[:, None], (1, 0), value=True)
        h, _ = self.attention(q[:, None], words, words, key_padding_mask=~keep, need_weights=False)
        return self.trunk(q + h[:, 0])


class MaskedPredictor(nn.Module):
    def __init__(self, text_width, width=192, projected=96):
        super().__init__()
        self.encoder = TextPoseContext(text_width, width)
        self.physical = nn.Linear(width, TARGET_FRAMES * POSE_DIM)
        self.feature = nn.Linear(width, projected)

    def forward(self, *inputs):
        fused = self.encoder(*inputs)
        output = self.physical(fused).reshape(len(fused), TARGET_FRAMES, POSE_DIM)
        return output, self.feature(fused)


@torch.no_grad()
def train_projection(target, fit, dims=96):
    flat = target.flatten(1).float()
    center = flat[fit].mean(0)
    subset = flat[fit] - center
    _, _, basis = torch.pca_lowrank(subset, q=dims + 8, center=False, niter=2)
    projected = (flat - center) @ basis[:, :dims]
    return projected / projected[fit].std(0).clamp_min(1e-4)


def forward(model, bank, indices, use_context, use_text, text_indices=None):
    ci = bank["clips"][indices if text_indices is None else text_indices]
    return model(bank["context"][indices], bank["ord"][indices], bank["text"][ci].float(),
                 bank["valid"][ci], use_context, use_text)


def fit_predictor(bank, fit, aux, updates, width):
    torch.manual_seed(428)
    device = bank["pose"].device
    predictor = MaskedPredictor(bank["text"].shape[-1], width).to(device)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=6e-4, weight_decay=.02)
    rng = torch.Generator(device=device).manual_seed(848)
    for k in range(updates):
        batch = fit[torch.randint(len(fit), (64,), device=device, generator=rng)]
        retained = torch.rand((2, len(batch)), device=device, generator=rng) > .18
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prediction, feature = forward(predictor, bank, batch, retained[0], retained[1])
        ref = bank["pose"][batch]
        prediction = prediction.float()
        loss = F.smooth_l1_loss(prediction, ref)
        loss = loss + .5 * F.smooth_l1_loss(prediction.diff(dim=1), ref.diff(dim=1))
        if aux is not None:
            loss = loss + .25 * F.mse_loss(feature.float(), aux[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(predictor.parameters(), 1.)
        optimizer.step()
        if (k + 1) % 400 == 0 or k + 1 == updates:
            print(k + 1, round(float(loss.detach()), 5), flush=True)
    return predictor.eval()


@torch.no_grad()
def predictions(net, bank, ids, mode, peers=None):
    device = bank["pose"].device
    phase = []
    for offset in range(0, len(ids), 96):
        query = ids[offset:offset + 96]
        partner = None if peers is None else peers[offset:offset + 96]
        retain_context = torch.full_like(query, mode in ("joint", "context_only"), dtype=torch.bool)
        retain_text = torch.full_like(query, mode in ("joint", "text_only"), dtype=torch.bool)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            poses, _ = forward(net, bank, query, retain_context, retain_text, partner)
        phase.append(poses.float())
    return torch.cat(phase)


def distances(pose, proto):
    squared = (proto - pose).square()
    return squared.flatten(1).mean(-1), squared[..., 24:120].flatten(1).mean(-1)


def score(query, prototype, reference):
    d, h = distances(query, prototype)
    ratio = query[..., 24:120].diff(dim=-2).square().mean().sqrt()
    ratio = ratio / reference[..., 24:120].diff(dim=-2).square().mean().sqrt().clamp_min(.01)
    return [float(d[0] < d[1:].min()), float(h[0] < h[1:].min()), float(d[1:].min() - d[0]),
            float((query[..., 24:120] - reference[..., 24:120]).square().mean()), float(ratio)]


def stats(values):
    points = np.array([x for spans in values.values() for x in spans])
    return dict(zip(METRICS, points.mean(0).tolist(), strict=True))


@torch.no_grad()
def evaluate(net, bank, trials, prototypes, partners, rows, results):
    device = bank["pose"].device
    ids = torch.tensor(list(trials), device=device)
    ref = bank["pose"][ids]
    for mode in MODES:
        pred = predictions(net, bank, ids, mode)
        scores = defaultdict(list)
        for i, x, y in zip(trials, pred, ref, strict=True):
            scores[rows[i]["name"]].append(score(x, prototypes[i], y))
        results[mode] = {"metrics": stats(scores), "by_clip": scores}
    if partners:
        p = torch.tensor(partners, device=device)
        own = predictions(net, bank, p[:, 0], "joint")
        swapped = predictions(net, bank, p[:, 0], "joint", peers=p[:, 1])
        gaps = []
        for (i, j), good, other in zip(partners, own, swapped, strict=True):
            proto = torch.stack([prototypes[i][0], prototypes[j][0]])
            actual, _ = distances(good, proto)
            decoy, _ = distances(other, proto)
            gaps.append(((actual[1] - actual[0]) - (decoy[1] - decoy[0])).item())
        results["caption_swap"] = {"signed_gain": float(np.mean(gaps)), "gaps": gaps,
                                   "ordered_items": len(gaps)}


def oracle(ranks, field, rows):
    by_clip = defaultdict(list)
    for i, proto in ranks.items():
        d = (field[proto].mean(1) - field[i]).flatten(1).square().mean(1)
        by_clip[rows[i]["name"]].append(float(d[0] < d[1:].min()))
    return {"top1": float(np.mean([v for g in by_clip.values() for v in g])), "by_clip": by_clip}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--updates", type=int, default=1600)
    parser.add_argument("--width", type=int, default=192)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stored = torch.load(args.cache, map_location="cpu", weights_only=True)
    rows, captions = stored["rows"], stored["captions"]
    clip_ids = stored["clips"].tolist()
    fit, held, signers = partitions(rows, captions, clip_ids, args.fold)
    trials = lexical_trials(rows, fit, held)
    partners = same_context_pairs(rows, trials, clip_ids, captions)
    print(args.fold, signers, "training occurrences", len(fit), "eligible", len(trials),
          "swaps", len(partners), flush=True)
    if not trials or len(fit) < 104:
        raise ValueError("Insufficient cross-signer, novel-context support")
    bank = {k: v.to(device) for k, v in stored.items() if torch.is_tensor(v)}
    bank["ord"] = torch.tensor([r["ordinal"] for r in rows], device=device)
    del stored
    fit_ids = torch.tensor(fit, device=device)
    torch.manual_seed(2048)
    control = train_projection(bank["pose"], fit_ids)
    torch.manual_seed(2048)
    teacher = train_projection(bank.pop("teacher"), fit_ids)
    prototypes = {i: bank["pose"][v].mean(1) for i, v in trials.items()}
    result = {"held_out_signers": signers, "train_clips": len({rows[i]["name"] for i in fit}),
              "train_spans": len(fit), "dev_spans_before_filter": len(held),
              "trials": len(trials), "dev_clips": len({rows[i]["name"] for i in trials}),
              "chance": float(np.mean([1 / len(v) for v in trials.values()])),
              "steps": args.updates, "seed_model": 428, "seed_batch": 848,
              "oracle": {k: oracle(trials, v, rows) for k, v in
                         (("pose", bank["pose"]), ("pca", control), ("jepa", teacher))},
              "arms": {}}
    for arm, auxiliary in zip(ARMS, (None, control, teacher), strict=True):
        print("starting", arm, flush=True)
        predictor = fit_predictor(bank, fit_ids, auxiliary, args.updates, args.width)
        result["arms"][arm] = {}
        evaluate(predictor, bank, trials, prototypes, partners, rows, result["arms"][arm])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(arm, {k: v["metrics"] for k, v in result["arms"][arm].items()
                    if "metrics" in v}, flush=True)


if __name__ == "__main__":
    main()
