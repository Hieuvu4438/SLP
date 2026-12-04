"""Compare physical and Sign-JEPA targets with held-out signer-pair evaluation."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_rwth_masked_targets import TextPoseContext

RANK = 64
SAMPLES = 6
COLUMNS = ("energy_score", "source_geometry_distance", "repeat_geometry_distance",
           "shape_distance", "hand_path_distance", "shape_motion_ratio",
           "sample_distance", "reference_pair_distance", "duration_log_error",
           "point_mass_energy_score")


def split_rows(rows, fold):
    counts = Counter(r["signer"] for r in rows if r["split"] == "val")
    groups = [set(), set()]
    sizes = [0, 0]
    for signer, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        k = int(sizes[1] < sizes[0])
        groups[k].add(signer)
        sizes[k] += n
    held = groups[fold]
    dev = [i for i, r in enumerate(rows) if r["split"] == "val" and r["signer"] in held]
    captions = {rows[i]["caption"] for i in dev}
    glosses = {rows[i]["transcript"] for i in dev}
    fit = [i for i, r in enumerate(rows) if r["split"] == "train" and r["signer"] not in held
           and r["caption"] not in captions and r["transcript"] not in glosses]
    return fit, dev, sorted(held)


def linked(rows, allowed):
    """Match central occurrences by caption, full gloss sequence and position."""
    groups = defaultdict(dict)
    for i in allowed:
        r = rows[i]
        key = (r["caption"], r["transcript"], r["index"])
        groups[key].setdefault(r["signer"], i)
    return [tuple(x.values()) for x in groups.values() if len(x) >= 2]


def views(groups, *, disjoint):
    rng = np.random.default_rng(762)
    pair = []
    for g in groups:
        order = rng.permutation(g).tolist()
        other = order[1::2] if disjoint else order[1:] + order[:1]
        first = order[:len(order) - 1:2] if disjoint else order
        pair.extend(zip(first, other, strict=True))
    return pair


def hardness(rows, queries, pool, *, near=False):
    options = defaultdict(list)
    for k in pool:
        r = rows[k]
        before, after = r["context"]
        keys = ((r["signer"], 0, before), (r["signer"], 1, after)) if near else (
            (r["signer"], before, after),
        )
        for key in keys:
            options[key].append(k)
    used = set()
    chosen = []
    for j, (a, b) in enumerate(queries):
        x, y = rows[a], rows[b]
        signer, (before, after) = y["signer"], y["context"]
        if near:
            candidates = set(options[signer, 0, before]) | set(options[signer, 1, after])
        else:
            candidates = options[signer, before, after]
        negatives = [k for k in candidates if k not in used
                     and rows[k]["word"] != x["word"] and rows[k]["caption"] != x["caption"]
                     and rows[k]["transcript"] != x["transcript"]
                     and .60 <= rows[k]["duration"] / y["duration"] <= 1.67
                     and (not near or rows[k]["context"] != y["context"])]
        if not negatives:
            continue
        n = min(negatives, key=lambda k: (
            abs(rows[k]["ordinal"] - y["ordinal"]), abs(rows[k]["duration"] - y["duration"]), k
        ))
        chosen.append((j, n))
        used.add(n)
    return chosen


@torch.no_grad()
def target_coordinates(raw, train, rank):
    x = raw.flatten(1).float()
    mu, scale = x[train].mean(0), x[train].std(0).clamp_min(.03)
    x = (x - mu) / scale
    _, _, basis = torch.pca_lowrank(x[train], q=rank + 8, niter=3)
    basis = basis[:, :rank]
    z = x @ basis
    v = z[train].std(0).clamp_min(.08)
    return z / v, v[:, None] * basis.T, x


class DistributionPredictor(nn.Module):
    """A shared masked context predictor with a sampled physical-feature head."""

    def __init__(self, text_width, width=192):
        super().__init__()
        self.context = TextPoseContext(text_width, width)
        self.noise = nn.Linear(48, width, bias=False)
        self.excitation = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.output = nn.Linear(width, RANK)
        self.auxiliary = nn.Linear(width, RANK)

    def forward(self, x, at, text, keep, context_on, text_on, noise):
        h = self.context(x, at, text, keep, context_on, text_on)
        sample = h[:, None] + self.noise(noise)
        return self.output(self.excitation(sample)).float(), self.auxiliary(h).float()


def rms(x):
    return (x.square().mean(-1) + 1e-8).sqrt()


def score_energy(samples, observation):
    a = rms(samples[:, :, None] - observation[:, None]).mean((1, 2))
    i, j = torch.triu_indices(samples.shape[1], samples.shape[1], 1, device=samples.device)
    b = rms(samples[:, i] - samples[:, j]).mean(1)
    return a - .5 * b


def apply(net, bank, ids, text_ids, context_on, text_on, noise):
    text = bank["clips"][text_ids]
    return net(bank["context"][ids].float(), bank["ordinal"][ids], bank["text"][text].float(),
               bank["valid"][text], context_on, text_on, noise)


def finger_projection(x):
    return x[..., :-1].unflatten(-1, (12, 48))[..., :30].flatten(-2)


def caption_finger_loss(net, bank, matched, fingers, restore, rng, *, compare):
    dev = restore.device
    batch = matched[torch.randint(len(matched), (32,), device=dev, generator=rng)]
    source, positive, negative = batch.T
    use = torch.ones(len(source) * 2, device=dev, dtype=torch.bool)
    eps = torch.randn((len(source), SAMPLES, 48), device=dev, generator=rng).repeat(2, 1, 1)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        out, _ = apply(net, bank, source.repeat(2), torch.cat((source, negative)), use, use, eps)
    valid, swapped = (out.mean(1) @ restore).chunk(2)
    same = rms(valid - fingers[positive])
    objective = same.mean()
    if compare:
        # The same source and random samples isolate the effect of the caption swap.
        incorrect = rms(swapped - fingers[positive])
        negative_valid = rms(valid - fingers[negative])
        negative_swapped = rms(swapped - fingers[negative])
        margin = .5 * (incorrect - same + negative_valid - negative_swapped)
        objective = objective + .1 * F.softplus((.08 - margin) / .1).mean()
    return objective


def fit(net, bank, train, feat, teacher, repeat, updates, *, triplets=None, compare=False):
    dev = feat.device
    g = torch.Generator(device=dev).manual_seed(5159)
    g_pairs = torch.Generator(device=dev).manual_seed(5160)
    optimizer = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=.02)
    for step in range(updates):
        ids = train[torch.randint(len(train), (64,), device=dev, generator=g)]
        source, view = ids.T
        alternate = view if repeat else source
        eps = torch.randn((len(source), SAMPLES, 48), device=dev, generator=g)
        use = torch.rand((2, len(source)), device=dev, generator=g) > .15
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out, aux = apply(net, bank, source, source, use[0], use[1], eps)
        target = feat[torch.stack((source, alternate), dim=1)]
        y = (teacher[source] + teacher[alternate]) * .5
        shape = score_energy(out, target).mean()
        mse = F.mse_loss(aux, y)
        loss = shape + .15 * mse
        if triplets is not None:
            loss = loss + .25 * caption_finger_loss(net, bank, *triplets, g_pairs, compare=compare)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if (step + 1) % 400 == 0 or step + 1 == updates:
            print(step + 1, round(shape.item(), 5), round(mse.item(), 5), flush=True)
    return net.eval()


@torch.no_grad()
def predict(net, bank, ids, restore, noise, mode, text_ids=None):
    dev = restore.device
    guesses = []
    text = ids if text_ids is None else text_ids
    for offset in range(0, len(ids), 96):
        at = slice(offset, offset + 96)
        q = ids[at]
        signal = [torch.full((len(q),), mode in accepted, device=dev, dtype=torch.bool)
                  for accepted in (("joint", "context"), ("joint", "text"))]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out, _ = apply(net, bank, q, text[at], *signal, noise[at])
        guesses.append(out @ restore)
    return torch.cat(guesses)


def describe(pred, reference, mean, scale):
    # Score in physical pre-PCA space, with a common metric and target for all arms.
    clean = pred.mean(1)
    shape = (clean[..., :-1].reshape(-1, 12, 48)[..., :30] * scale[:-1].reshape(12, 48)[:, :30]
             + mean[:-1].reshape(12, 48)[:, :30])
    target = (reference[..., :-1].reshape(-1, 2, 12, 48)[..., :30]
              * scale[:-1].reshape(12, 48)[:, :30]
              + mean[:-1].reshape(12, 48)[:, :30])
    va = shape.diff(dim=1).square().mean((1, 2)).sqrt()
    vb = target.diff(dim=2).square().mean((2, 3)).sqrt().mean(1).clamp_min(.01)
    angle = rms(clean[:, None] - reference)
    e = (clean[:, None, :-1] - reference[..., :-1]).reshape(-1, 2, 12, 48)
    j, k = torch.triu_indices(pred.shape[1], pred.shape[1], 1, device=pred.device)
    dispersion = rms(pred[:, j] - pred[:, k]).mean(-1)
    return torch.stack((score_energy(pred, reference), angle[:, 0], angle[:, 1],
                        rms(e[..., :30].flatten(2)).mean(1),
                        rms(e[..., 42:].flatten(2)).mean(1), va / vb,
                        dispersion, rms(reference[:, 0] - reference[:, 1]),
                        (clean[:, None, -1] - reference[..., -1]).abs().mean(1) * scale[-1],
                        angle.mean(1)),
                       dim=1).cpu().numpy()


def interval(values, names):
    groups = defaultdict(list)
    for sample, name in zip(values, names, strict=True):
        groups[name].append(sample)
    counts = np.array([len(x) for x in groups.values()])
    sums = np.stack([np.asarray(x).sum(axis=0) for x in groups.values()])
    rng = np.random.default_rng(477)
    ix = rng.integers(0, len(groups), (5000, len(groups)))
    bs = sums[ix].sum(1) / counts[ix].sum(1).reshape((-1,) + (1,) * (sums.ndim - 1))
    return {"mean": np.asarray(values).mean(0).tolist(),
            "ci95": np.percentile(bs, [2.5, 97.5], axis=0).tolist()}


def standard(raw, train):
    x = raw.flatten(1).float()
    return x[train].mean(0), x[train].std(0).clamp_min(.03)


def contrast(net, bank, probe, prediction, refs, scored, restore, samples, ix, negative, *, by_finger=False):
    wrong = predict(net, bank, probe[ix, 0], restore, samples[ix], "joint", text_ids=negative)
    ref_a, ref_b = refs[ix, 1], scored[negative]
    right = prediction[ix].mean(1)
    wrong = wrong.mean(1)
    outcomes = {}
    for key, (a, b, x, y) in [("all", (ref_a, ref_b, right, wrong))] + (
        [("finger", tuple(finger_projection(v) for v in (ref_a, ref_b, right, wrong)))] if by_finger else []
    ):
        m = rms(x - b) - rms(x - a)
        k = rms(y - b) - rms(y - a)
        outcomes[key] = torch.stack(((m > 0).float(), m, m - k), -1).cpu().numpy()
    return outcomes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=(0, 1), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--experiment", choices=("teacher", "contrast"), default="teacher")
    args = p.parse_args()
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    rows = data["rows"]
    training, test, signers = split_rows(rows, args.fold)
    choose = views(linked(rows, training), disjoint=False)
    queries = views(linked(rows, test), disjoint=True)
    decoys = {"exact": hardness(rows, queries, test), "one_neighbor": hardness(rows, queries, test, near=True)}
    if not choose or not queries:
        raise ValueError("Need repeated occurrences")
    name = [rows[a]["caption"] for a, _ in queries]
    print("fold", args.fold, "train items", len(choose), "dev pairs", len(queries),
          "lexical", {k: len(v) for k, v in decoys.items()}, "signers", signers, flush=True)
    bank = {k: data[k].to(dev) for k in ("context", "clips", "text", "valid")}
    bank["ordinal"] = torch.tensor([r["ordinal"] for r in rows], device=dev)
    train = torch.tensor(training, device=dev)
    physical = data.pop("geometry").to(dev).flatten(1)
    times = torch.tensor([np.log(r["duration"]) for r in rows], device=dev, dtype=torch.float32)
    physical = torch.cat((physical, times[:, None]), dim=-1)
    mean, scale = standard(physical, train)
    torch.manual_seed(341)
    feat, restore, scored = target_coordinates(physical, train, RANK)
    triplets = None
    if args.experiment == "teacher":
        torch.manual_seed(341)
        jepa, _, _ = target_coordinates(data.pop("teacher").to(dev), train, RANK)
        arms = (("geometry_single", feat, False, False), ("geometry_repeat", feat, True, False),
                ("jepa_single", jepa, False, False), ("jepa_repeat", jepa, True, False))
    else:
        hard_train = [(choose[i][0], choose[i][1], k) for i, k in hardness(rows, choose, training, near=True)]
        if not hard_train:
            raise ValueError("Need hard training negatives")
        triplets = (torch.tensor(hard_train, device=dev), finger_projection(scored), finger_projection(restore))
        arms = (("finger_control", feat, True, False), ("finger_contrast", feat, True, True))
    pairs = torch.tensor(choose, device=dev)
    probe = torch.tensor(queries, device=dev)
    distractors = {k: torch.tensor(v, device=dev).T for k, v in decoys.items() if v}
    refs = scored[probe]
    rng = torch.Generator(device=dev).manual_seed(8189)
    samples = torch.randn((len(probe), SAMPLES, 48), device=dev, generator=rng)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"fold": args.fold, "signers": signers, "train_pairs": len(pairs),
              "train_captions": len({rows[k]["caption"] for k in training}),
              "dev_queries": len(probe), "dev_captions": len(set(name)),
              "contrast_trials": {k: len(v) for k, v in decoys.items()},
              "contrast_metrics": ["correct_caption_win_rate", "correct_caption_margin", "caption_swap_gain"],
              "updates": args.updates, "samples": SAMPLES, "metrics": COLUMNS, "arms": {},
              "experiment": args.experiment, "train_triplets": 0 if triplets is None else len(triplets[0])}
    matched = {}
    lexical = {}
    for label, teacher, repeat, compare in arms:
        print(label, flush=True)
        torch.manual_seed(595)
        net = DistributionPredictor(bank["text"].shape[-1]).to(dev)
        net = fit(net, bank, pairs, feat, teacher, repeat, args.updates, triplets=triplets, compare=compare)
        result = {}
        for mode in ("joint", "context", "text"):
            prediction = predict(net, bank, probe[:, 0], restore, samples, mode)
            actual = describe(prediction, refs, mean, scale)
            result[mode] = interval(actual, name)
            if mode == "joint":
                matched[label] = actual
                for scope, (ix, negative) in distractors.items():
                    gains = contrast(net, bank, probe, prediction, refs, scored, restore, samples, ix, negative,
                                     by_finger=args.experiment == "contrast")
                    for part, gain in gains.items():
                        key = scope if part == "all" else scope + "_" + part
                        result[key + "_contrast"] = interval(gain, [name[j] for j in ix.tolist()])
                        lexical[f"{key}_{label}"] = gain
        report["arms"][label] = result
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        torch.save(net.state_dict(), args.output / f"{label}.pt")
        print(label, result["joint"]["mean"],
              {k: result[k + "_contrast"]["mean"] for k in distractors}, flush=True)
    if args.experiment == "teacher":
        comparisons = (("jepa_repeat", "geometry_repeat"), ("jepa_single", "geometry_single"),
                       ("geometry_repeat", "geometry_single"), ("jepa_repeat", "jepa_single"))
        report["interaction"] = interval(matched["jepa_repeat"] - matched["jepa_single"]
                                         - matched["geometry_repeat"] + matched["geometry_single"], name)
    else:
        comparisons = (("finger_contrast", "finger_control"),)
    report["paired"] = {f"{a}_minus_{b}": interval(matched[a] - matched[b], name) for a, b in comparisons}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for scope, (ix, _) in distractors.items():
        lexical[f"{scope}_caption"] = np.asarray(name)[ix.tolist()]
        if args.experiment == "contrast":
            lexical[f"{scope}_finger_caption"] = lexical[f"{scope}_caption"]
    np.savez_compressed(args.output / "scores_by_query.npz", caption=name, **matched, **lexical)


if __name__ == "__main__":
    main()
