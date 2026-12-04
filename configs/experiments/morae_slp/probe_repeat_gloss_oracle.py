"""Hold the exemplar renderer fixed while changing how its central gloss is chosen."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from configs.experiments.morae_slp.pilot_repeat_masked_signs import (
    SAMPLES,
    finger_projection,
    hardness,
    interval,
    linked,
    rms,
    score_energy,
    split_rows,
    standard,
    views,
)


def text_features(data, index, dev):
    clips = data["clips"][index]
    unique, where = clips.unique(return_inverse=True)
    tokens = data["text"][unique].to(device=dev, dtype=torch.float32)
    mask = data["valid"][unique].to(dev)[..., None]
    pooled = (tokens * mask).sum(1) / mask.sum(1).clamp_min(1)
    return F.normalize(pooled, dim=-1)[where.to(dev)]


def context_features(data, index, dev):
    context = data["context"][index].to(device=dev, dtype=torch.float32)
    return context.reshape(len(context), 2, 8, -1).mean(2).flatten(1)


def central_gloss(ranked_glosses):
    # Unweighted vote with nearest-neighbor tie-breaking.
    names = list(dict.fromkeys(ranked_glosses))
    return sorted(names, key=lambda w: -ranked_glosses.count(w))


def plan_gloss(words, vocabulary, phase, fallback):
    supported = [(abs((i + .5) / len(words) - phase), word) for i, word in enumerate(words)
                 if word in vocabulary]
    return min(supported, key=lambda item: item[0])[1] if supported else fallback


def generate(ordered, fit_word, by_gloss, selected_glosses):
    rendered = []
    for slots, word in zip(ordered.tolist(), selected_glosses, strict=True):
        allowed = list(islice((slot for slot in slots if fit_word[slot] == word), SAMPLES))
        if not allowed:
            raise ValueError(f"No renderer entries for {word!r}")
        if len(allowed) < SAMPLES:
            # Cycle the available donors when the masked gloss has few examples.
            allowed = [allowed[i % len(allowed)] for i in range(SAMPLES)]
        rendered.append(allowed)
    return by_gloss[torch.tensor(rendered, device=by_gloss.device)]


def factual(samples, reference):
    center = samples.mean(1)
    return torch.stack((score_energy(samples, reference),
                        rms(center[:, None] - reference).mean(1),
                        rms(finger_projection(center[:, None] - reference)).mean(1)), 1).cpu().numpy()


def rank_against(samples, valid, negative):
    center = samples.mean(1)
    margin = rms(center - negative) - rms(center - valid)
    return torch.stack(((margin > 0).float(), margin), 1).cpu().numpy()


@torch.inference_mode()
def summarize(args):
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.cache, weights_only=True, map_location="cpu", mmap=True)
    rows = data["rows"]
    plans = {}
    if args.caption_plans is not None:
        for line in args.caption_plans.read_text().splitlines():
            if line.strip():
                name, words = line.split(":", 1)
                plans[name] = words.split()
    duration = torch.tensor([np.log(r["duration"]) for r in rows], device=dev, dtype=torch.float32)
    raw = torch.cat((data["geometry"].to(dev).flatten(1), duration[:, None]), 1)
    result = {}
    decision_metrics = ["gloss_top1", "gloss_top5"]
    if plans:
        decision_metrics.extend(("external_plan_has_any", "external_plan_at_position", "external_plan_contains_gloss"))
    all_fact, all_contrast, all_captions, all_hard_captions, all_choice = [], [], [], [], []
    for fold in (0, 1):
        fit, test, _ = split_rows(rows, fold)
        fit_id = torch.tensor(fit)
        mean, scale = standard(raw, fit_id.to(dev))
        coord = (raw - mean) / scale
        probe = views(linked(rows, test), disjoint=True)
        near = dict(hardness(rows, probe, test, near=True))
        train_words = [rows[i]["word"] for i in fit]
        vocabulary = set(train_words)
        keep = [i for i, (a, _) in enumerate(probe) if rows[a]["word"] in vocabulary]
        captions = [rows[probe[i][0]]["caption"] for i in keep]
        queries = torch.tensor([probe[i] for i in keep])
        source = queries[:, 0]
        phase = torch.tensor([r["ordinal"] for r in rows], device=dev)
        text = text_features(data, source, dev) @ text_features(data, fit_id, dev).T
        fit_context = context_features(data, fit_id, dev)
        query_context = context_features(data, source, dev)
        mu = fit_context.mean(0)
        width = fit_context.std(0).clamp_min(.05)
        context = F.normalize((query_context - mu) / width, dim=1) @ F.normalize((fit_context - mu) / width, dim=1).T
        phase_cost = (phase[source.to(dev), None] - phase[fit_id.to(dev)]).abs()
        compatibility = .8 * text + .2 * context - .15 * phase_cost
        order = compatibility.argsort(dim=1, descending=True, stable=True)
        top = [central_gloss([train_words[v] for v in q]) for q in order[:, :32].tolist()]
        actual = [rows[i]["word"] for i in source.tolist()]
        predicted = [q[0] for q in top]
        decision = [(a == t[0], a in t[:5]) for a, t in zip(actual, top, strict=True)]
        ref = coord[queries.to(dev)]
        fit_coord = coord[fit_id.to(dev)]
        words = {"predicted": predicted, "oracle": actual}
        if plans:
            items = [rows[i] for i in source.tolist()]
            hypotheses = [plans.get(r["name"], []) for r in items]
            external = [plan_gloss(seq, vocabulary, r["ordinal"], default)
                        for seq, r, default in zip(hypotheses, items, predicted, strict=True)]
            words["external_plan"] = external
            words["external_slot_oracle"] = [truth if truth in seq else guess
                                             for truth, seq, guess in zip(actual, hypotheses, external, strict=True)]
            decision = [(*knn, bool(seq), guess == truth, truth in seq)
                        for knn, seq, guess, truth in zip(decision, hypotheses, external, actual, strict=True)]
        choice = np.asarray(decision, dtype=np.float32)
        generated = {k: generate(order, train_words, fit_coord, selected) for k, selected in words.items()}
        fact = {k: factual(v, ref) for k, v in generated.items()}
        positions = [j for j, i in enumerate(keep) if i in near and rows[near[i]]["word"] in vocabulary]
        negatives = [near[keep[j]] for j in positions]
        hard_names = [captions[j] for j in positions]
        ix = torch.tensor(positions, device=dev)
        neg_ids = torch.tensor(negatives, device=dev)
        wrong_pose = generate(order[ix], train_words, fit_coord, [rows[i]["word"] for i in negatives])
        compared = {k: v[ix] for k, v in generated.items()}
        compared["wrong"] = wrong_pose
        hard = {k: rank_against(v, ref[ix, 1], coord[neg_ids]) for k, v in compared.items()}
        result[fold] = {"dev_pairs": len(probe), "known_gloss_pairs": len(keep), "lexical_queries": len(positions),
                        "decision": interval(choice, captions),
                        "geometry": {k: interval(v, captions) for k, v in fact.items()},
                        "contrast": {k: interval(v, hard_names) for k, v in hard.items()}}
        all_fact.append(fact)
        all_contrast.append(hard)
        all_captions.extend(captions)
        all_hard_captions.extend(hard_names)
        all_choice.append(choice)
    fact = {k: np.concatenate([f[k] for f in all_fact]) for k in all_fact[0]}
    hard = {k: np.concatenate([s[k] for s in all_contrast]) for k in all_contrast[0]}
    report = {
        "geometry_metrics": ["energy", "mean_to_each_ref", "finger_distance"],
        "decision_metrics": decision_metrics, "external_plan": str(args.caption_plans) if plans else None,
        "contrast_metrics": ["win_rate", "margin"],
        "folds": result, "geometry_queries": len(all_captions), "contrast_queries": len(all_hard_captions),
        "decision": interval(np.concatenate(all_choice), all_captions),
        "geometry": {k: interval(v, all_captions) for k, v in fact.items()},
        "geometry_oracle_minus_predicted": interval(fact["oracle"] - fact["predicted"], all_captions),
        "contrast": {k: interval(v, all_hard_captions) for k, v in hard.items()},
        "contrast_oracle_minus_predicted": interval(hard["oracle"] - hard["predicted"], all_hard_captions),
    }
    if plans:
        report["geometry_slot_oracle_minus_external"] = interval(
            fact["external_slot_oracle"] - fact["external_plan"], all_captions,
        )
        report["contrast_slot_oracle_minus_external"] = interval(
            hard["external_slot_oracle"] - hard["external_plan"], all_hard_captions,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k not in {"folds", "geometry", "contrast"}}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--caption-plans", type=Path)
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
