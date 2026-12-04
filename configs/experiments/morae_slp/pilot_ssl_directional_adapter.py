"""Test a rollout-calibrated directional loss on an early SignRAE endpoint."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.audit_segmental_caption_pairs import signer_map
from configs.experiments.morae_slp.diagnose_generation import RUNS, choose, group, normalized
from configs.experiments.morae_slp.pilot_paired_endpoint import initial_cache, phase_grid
from configs.experiments.morae_slp.pilot_segmental_grounding import partition
from configs.experiments.morae_slp.pilot_v3_cue_bridge import CueAdapter, data_in_chunks, roll
from configs.experiments.morae_slp.probe_ssl_rollout_metric import (
    HAND, MODES, SIZE, cosines, dev_segments, fit_metric, pair_segments, records,
)
from configs.experiments.morae_slp.probe_ssl_same_source import contrast
from configs.experiments.morae_slp.wrist_chart_pilot import feature_parents, score_arm
from methods.morae_slp.data import valid_frames
from methods.morae_slp.method import Method
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_kinematics
from slp.evaluation.smplx_fk import default_fk
from slp.tracking.run import RunContext

ARMS = ("frozen", "geometry", "euclidean", "rollout_covariance", "random_same_spectrum")


def prepare_fit(corpus, cfg, bank, train, dev, maximum, seed):
    chosen, _ = partition(bank["names"], train.inputs, dev.inputs)
    official = {row["name"]: i for i, row in enumerate(train.inputs)}
    signers = signer_map(corpus, cfg, "train")
    meta, features, sources = [], [], []
    for k in chosen:
        name = bank["names"][k]
        native = train.targets[official[name]]
        target = bank["target"][k].float().numpy()
        for tags, span, (descriptor, _) in records(bank["words"][k], bank["bounds"][k], target, target):
            a, b = span
            meta.append((name, signers[name], tags, (b - a) * len(native), span))
            features.append(descriptor)
            sources.append(k)
    values = np.stack(features).reshape(-1, 133, MODES)
    paired = pair_segments(meta, values, seed, phase_tolerance=.10, maximum=maximum)
    if len(paired) < 16:
        raise ValueError("Fewer than 16 matched training pairs")
    pairs = paired[:, :2]
    rows = [train.inputs[official[meta[i][0]]] for i in pairs.ravel()]
    spans = np.asarray([meta[i][4] for i in pairs.ravel()]).reshape(-1, 2, 2).mean(1)
    targets = bank["target"][[sources[i] for i in pairs.ravel()]].float()
    features = values[pairs.ravel(), HAND].reshape(-1, 2, 90 * MODES)
    return rows, targets, torch.from_numpy(spans), torch.from_numpy(features[:, 0] - features[:, 1])


def descriptors(pose, length, span):
    t = (torch.arange(SIZE, device=pose.device, dtype=torch.float32) + .5) / SIZE
    distance = span[:, :1] + (span[:, 1:] - span[:, :1]) * t[None]
    index = (distance * (length[:, None] - 1)).clamp(min=0)
    lower = index.long().minimum(length[:, None] - 1)
    upper = (lower + 1).minimum(length[:, None] - 1)
    fingers = pose[..., HAND]
    left = fingers.gather(1, lower[..., None].expand(-1, -1, fingers.shape[-1]))
    right = fingers.gather(1, upper[..., None].expand_as(left))
    selected = left.lerp(right, (index - lower).clamp(0., 1.)[..., None])
    basis = (np.pi * t[:, None] * torch.arange(MODES, device=pose.device)[None]).cos() / SIZE
    return torch.einsum("tm,btc->bcm", basis, selected).reshape(len(pose), -1)


def learn(arm, model, cached, lengths, targets, span, difference, metric, args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    layer = CueAdapter(model.space.latent_dim).to(model.device)
    opt = torch.optim.AdamW(layer.parameters(), lr=5e-4)
    x_store, z_store, text = cached
    for step in range(1, args.updates + 1):
        pairs = rng.choice(len(difference), 8, replace=False)
        ids = (2 * pairs[:, None] + np.arange(2)).ravel()
        sizes = torch.as_tensor(lengths[ids], device=model.device)
        keep = valid_frames(sizes, int(sizes.max()))
        x, z = [pad_sequence([store[i] for i in ids], batch_first=True).to(model.device)
                for store in (x_store, z_store)]
        delta = layer(x, z, text[ids], keep)
        generated = model.space.decode_flow(z + delta, sizes)
        posed = phase_grid(generated, sizes)
        target = targets[ids]
        pose_loss = F.mse_loss(posed[..., 24:120], target[..., 24:120])
        pose_loss += .4 * F.mse_loss(posed[..., :24], target[..., :24])
        loss = pose_loss + .1 * delta.square().sum() / (keep.sum() * delta.shape[-1])
        direction_loss = loss.new_zeros(())
        if metric is not None:
            generated_fingers = descriptors(generated, sizes, span[pairs].repeat_interleave(2, 0))
            diff = generated_fingers[::2] - generated_fingers[1::2]
            gold = difference[pairs]
            margin = 2 * ((diff @ metric) * gold).sum(-1) / gold.square().sum(-1).clamp_min(1.)
            direction_loss = F.softplus(-3 * margin).mean()
            loss = loss + args.weight * direction_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == args.updates:
            print(arm, step, float(pose_loss.detach()), float(direction_loss.detach()), flush=True)
    return layer.eval()


def rollout(model, data, rows, adapter):
    out = []
    for start in range(0, len(rows), 16):
        ids = np.arange(start, min(start + 16, len(rows)))
        value, _ = roll(model, data, rows, ids, adapter, 0)
        out.extend(value)
    return out


def pack_lexical(corpus, root, dev, model, seed):
    meta, clean, _ = dev_segments(corpus, root, align=False)
    pairs = pair_segments(meta, clean, seed, phase_tolerance=.10)
    if not len(pairs):
        raise ValueError("No phase- and duration-matched validation pairs")
    i, j, neighbors = pairs.T
    lookup = {row["name"]: row for row in dev.inputs}
    rows = [lookup[meta[k][0]] for k in np.stack((i, j), axis=1).ravel()]
    source = [row | {"name": rows[k - k % 2]["name"]} for k, row in enumerate(rows)]
    features, mask, lang, lens = data_in_chunks(model, rows)
    lens = np.rint(lens.reshape(-1, 2).mean(1)).astype(int).repeat(2)
    windows = np.array([(np.asarray(meta[a][4]) + np.asarray(meta[b][4])) / 2
                        for a, b in zip(i, j, strict=True)]).repeat(2, axis=0)
    ids = [row["name"] for row in rows]
    captions = [normalized(row["text"]) for row in rows]
    labels = [sorted(captions[k:k + 2]) for k in range(0, len(captions), 2)]
    return (features, mask, lang, lens), source, ids, labels, windows, clean[i] - clean[j], neighbors


def score_contrasts(generated, spans, gold, neighbor, observed):
    values = contrast(generated, spans)
    diff = values[:, 0] - values[:, 1]
    raw = diff[:, HAND].reshape(len(diff), -1)
    target = gold[:, HAND].reshape(len(diff), -1)
    pred = {k: cosines(raw, target, matrix) for k, matrix in observed.items()}
    upper, upper_target = (x[:, :30].reshape(len(diff), -1) for x in (diff, gold))
    pred["proximal"] = cosines(upper, upper_target, np.eye(upper.shape[-1]))
    groups = {}
    for tag, mask in (("all", neighbor >= 0), ("shared_neighbor", neighbor >= 1)):
        if not mask.any():
            continue
        groups[tag] = {
            "pairs": int(mask.sum()),
            **{k: {"accuracy": float((v[mask] > 0).mean()), "cosine": float(v[mask].mean())}
               for k, v in pred.items()},
        }
    return groups, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus", choices=("phoenix", "csl"), default="csl")
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--fit-pairs", type=int, default=560)
    parser.add_argument("--clips", type=int, default=128)
    parser.add_argument("--seed", type=int, default=841)
    parser.add_argument("--weight", type=float, default=.10)
    args = parser.parse_args()
    if min(args.updates, args.clips) < 1 or args.fit_pairs < 16 or not (0. < args.weight < 1.):
        parser.error("Use positive updates/clips, at least 16 fit pairs and a weight in (0, 1)")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tag, subdir, temperature = RUNS[0 if args.corpus == "phoenix" else 1]
    path = Path("outputs/runs") / f"morae_v2ctrl_{tag}" / "morae_slp" / subdir
    root = Path("outputs/morae_slp/receiver_oof") / args.corpus
    cfg = load_yaml(path / "config.yaml")
    cfg["method"]["device"] = "cuda"
    cfg["method"]["sampler"].update(temperature=temperature, cfg_scale=1., steps=5, solver="euler")
    cfg["method"]["export_predictions"] = False
    train, dev = (load_sign_smplx_split(cfg, k) for k in ("train", "val"))
    args.output.mkdir(parents=True, exist_ok=False)
    model = Method(cfg, RunContext(args.output, args.seed, logging.getLogger("directional")))
    model.load_checkpoint(path / "checkpoints/model.pt")
    model.sampler.update(temperature=temperature, cfg_scale=1., steps=5, solver="euler")
    bank = torch.load(root / "fit.pt", weights_only=True, mmap=True)
    fit, target, span, diff = prepare_fit(args.corpus, cfg, bank, train, dev, args.fit_pairs, args.seed)
    del bank
    target, span, diff = (x.to(device=model.device, dtype=torch.float32) for x in (target, span, diff))
    fit_features = data_in_chunks(model, fit)
    paired_lengths = np.rint(fit_features[-1].reshape(-1, 2).mean(1)).astype(int).repeat(2)
    cache = initial_cache(model, fit, fit_features, paired_lengths)
    del fit_features
    metrics, _ = fit_metric(root, .2, args.seed)
    print(f"Cached {len(fit) // 2} training pairs", flush=True)

    lex_data, lex_rows, lex_ids, lex_labels, lex_spans, gold, neighbors = pack_lexical(
        args.corpus, root, dev, model, args.seed + 1
    )
    ids = choose(cfg, dev, args.clips)
    rows = [dev.inputs[i] for i in ids]
    refs = [dev.targets[i] for i in ids]
    row_data = data_in_chunks(model, rows)
    clusters = [group(args.corpus, r["name"]) if args.corpus == "phoenix"
                else normalized(r["text"]) for r in rows]
    fk = default_fk("cuda")
    parents = feature_parents(fk.layer)
    hand_mean = fk.layer.pose_mean[36:159].detach().float()
    report = {"run": str(path), "config": vars(args) | {"output": str(args.output)},
              "fit_pair_count": len(fit) // 2, "geometry_ids": [r["name"] for r in rows],
              "lexical_ids": lex_ids, "arms": {}, "contrasts": {}}
    geom_baseline, lex_baseline = {}, {}
    base_speed = soke_kinematics(refs)["hand_speed"].mean()
    evaluation_metrics = {k: metrics[k] for k in ("euclidean", "rollout_covariance")}
    for arm in ARMS:
        adapter = None
        if arm != "frozen":
            matrix = torch.as_tensor(metrics[arm], dtype=torch.float32, device=model.device) if arm in metrics else None
            adapter = learn(arm, model, cache, paired_lengths, target, span, diff, matrix, args)
            torch.save(adapter.state_dict(), args.output / f"{arm}.pt")
        predictions = rollout(model, row_data, rows, adapter)
        geometric = score_arm(predictions, refs, fk, hand_mean, parents)
        scores = {key: np.asarray([r[key] for r in geometric]) for key in geometric[0]}
        geom_baseline[arm] = scores
        speed = float(soke_kinematics(predictions)["hand_speed"].mean() / base_speed)
        lex_generated = rollout(model, lex_data, lex_rows, adapter)
        lexical, lex_scores = score_contrasts(lex_generated, lex_spans, gold, neighbors, evaluation_metrics)
        lex_baseline[arm] = lex_scores
        report["arms"][arm] = {
            "geometry": {key: float(x.mean()) for key, x in scores.items()},
            "hand_speed_ratio": speed, "lexical": lexical,
        }
        np.savez_compressed(args.output / f"{arm}_predictions.npz",
                            **{r["name"]: p for r, p in zip(rows, predictions, strict=True)})
        np.savez_compressed(args.output / f"{arm}_scores.npz",
                            **scores, **{f"pair_{k}": x for k, x in lex_scores.items()})
        for reference in ARMS:
            if arm == reference or reference not in geom_baseline:
                continue
            paired = {key: list(cluster_bootstrap_ci(x - geom_baseline[reference][key], clusters)[:3])
                      for key, x in scores.items()}
            for key, v in lex_scores.items():
                acc = (v > 0).astype(float) - (lex_baseline[reference][key] > 0)
                intervals = [cluster_bootstrap_ci(acc, [row[k] for row in lex_labels]) for k in (0, 1)]
                paired[f"pair_accuracy_{key}"] = [float(acc.mean()), min(x[1] for x in intervals),
                                                   max(x[2] for x in intervals)]
            report["contrasts"][f"{arm}_minus_{reference}"] = paired
        (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(arm, report["arms"][arm], flush=True)


if __name__ == "__main__":
    main()
