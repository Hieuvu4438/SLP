"""Test an exemplar-centered source on SO(3) with the exemplar supplied to both flows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, geometry, joint_data
from configs.experiments.morae_slp.probe_articulated_donors import (
    GRID,
    angular_errors,
    collect,
    local_scores,
    matching_clips,
    standard_pose,
)
from configs.experiments.morae_slp.probe_shared_clock import sample
from configs.experiments.morae_slp.wrist_chart_pilot import inverse, product
from methods.morae_slp.receiver_slot_flow import hand_chart, write_chart
from slp import geometry as G
from slp.config import load_yaml

PART = [*range(24), *range(120, 133)]
JOINTS = 32
ARTICULATORS = (slice(0, 1), slice(1, 2), slice(2, 17), slice(17, 32))


def path_velocity(start, target, time):
    """Shortest SO(3) interpolation via S3 and its analytic velocity in ambient coordinates."""
    v = G.logmap(start, G.align_sign(target, start))
    size = v.norm(dim=-1, keepdim=True)
    angle = time[:, None, None, None] * size
    state = G.expmap(start, time[:, None, None, None] * v)
    return state, v * angle.cos() - start * (size * angle.sin())


class AnchoredField(nn.Module):
    def __init__(self, vocab, width=160):
        super().__init__()
        self.motion = nn.Linear(8 * JOINTS + len(PART), width)
        self.gloss = nn.Embedding(vocab, 48, padding_idx=0)
        self.context = nn.Linear(3 * 48, width)
        self.time = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.phase = nn.Parameter(torch.randn(GRID, width) * .02)
        self.register_buffer("freq", torch.arange(1., 9.) * torch.pi)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, dim_feedforward=2 * width, dropout=0.,
                                       activation="gelu", batch_first=True, norm_first=True),
            num_layers=3, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        self.head = nn.Linear(width, 4 * JOINTS)

    def forward(self, state, proximal, donor, words, t):
        canonical = G.sign_convention(state)
        h = self.motion(torch.cat((canonical.flatten(-2), donor.flatten(-2), proximal), dim=-1))
        tick = t[:, None] * self.freq
        cond = self.context(self.gloss(words).flatten(1)) + self.time(
            torch.cat((tick.sin(), tick.cos()), dim=-1)
        )
        y = self.head(self.layers(h + self.phase + cond[:, None])).float().unflatten(-1, (JOINTS, 4))
        sign = G.inner(state, canonical).sign()
        return G.project(state, sign * y)


def sample_pairs(library, maximum):
    pools = library[0]
    entries = [x for group in pools.values() if len(group) >= 8 for x in group]
    rng = np.random.default_rng(7842)
    order = rng.permutation(len(entries))
    truth, guides, words, signer = [], [], [], []
    for ix in order:
        item = entries[ix]
        candidates = pools[item.word]
        ids = rng.choice(len(candidates), size=min(48, len(candidates)), replace=False)
        peers = [candidates[j] for j in ids if candidates[j].signer != item.signer
                 and candidates[j].caption != item.caption
                 and candidates[j].transcript != item.transcript
                 and .55 * item.length <= candidates[j].length <= 1.8 * item.length]
        if not peers:
            continue
        # Avoid selecting on the target hands or any score measured in development.
        best = min(peers, key=lambda q: np.square(
            item.motion[:, 12:24] - q.motion[:, 12:24]).mean())
        truth.append(item.motion)
        guides.append(best.motion)
        words.append((item.neighbors[0], item.word, item.neighbors[1]))
        signer.append(item.signer)
        if len(truth) == maximum:
            break
    return truth, guides, words, signer


def construct(poses, device):
    return torch.as_tensor(np.stack(poses), device=device, dtype=torch.float32)


def encode_words(rows, vocab, device):
    return torch.as_tensor([[vocab.get(word, 0) for word in r] for r in rows], device=device)


def jitter(center, epsilon, width):
    return G.normalize(G.expmap(center, G.project(center, epsilon) * width))


def exclude_signer_means(q, words, signers, count, n_signers, prior):
    key = words * n_signers + signers
    sums = q.new_zeros((count * n_signers, *q.shape[1:]))
    sums.index_add_(0, key, G.align_sign(q, prior))
    sums = sums.unflatten(0, (count, n_signers))
    remaining = sums.sum(dim=1, keepdim=True) - sums
    mean = G.normalize(remaining)
    return torch.where(remaining.norm(dim=-1, keepdim=True) > 1e-6, mean, prior)


def atlas_residual(center, exemplar):
    # Translate both rotations into a shared tangent space at the identity.
    relative = G.quat_to_aa(product(inverse(center), exemplar))
    level = relative.mean(dim=1, keepdim=True)
    return level.expand_as(relative), relative - level


def learn_shrinkage(center, exemplar, target, distance):
    at_anchor = atlas_residual(center, exemplar)
    at_target = atlas_residual(center, target)
    bins = torch.quantile(distance, distance.new_tensor([.25, .50, .75]))
    group = torch.bucketize(distance, bins)
    weight = torch.zeros((4, 2, JOINTS), device=center.device)
    for i in range(4):
        keep = group == i
        for j, (p, y) in enumerate(zip(at_anchor, at_target, strict=True)):
            for region in ARTICULATORS:
                cue, true = p[keep, :, region], y[keep, :, region]
                if not len(cue):
                    cue, true = p[:, :, region], y[:, :, region]
                alpha = (cue * true).sum() / cue.square().sum().clamp_min(1e-8)
                weight[i, j, region] = alpha.clamp(0., 1.)
    return bins, weight


def shrunk_source(mean, exemplar, distance, calibration):
    bins, factors = calibration
    selected = factors[torch.bucketize(distance, bins)]
    level, temporal = atlas_residual(mean, exemplar)
    u = selected[:, None, 0, :, None] * level + selected[:, None, 1, :, None] * temporal
    return G.normalize(product(mean, G.aa_to_quat(u)))


def temporal_noise(target, center):
    level, motion = atlas_residual(center, target)
    residual = level + motion
    left, right = residual[:, :-1], residual[:, 1:]
    power = (left.square().sum((0, 1, 3)) * right.square().sum((0, 1, 3))).sqrt()
    rho = ((left * right).sum((0, 1, 3)) / power.clamp_min(1e-8)).clamp(0., .985)
    lag = torch.arange(target.shape[1], device=target.device)
    covariance = rho[:, None, None].pow((lag[:, None] - lag[None, :]).abs())
    return rho, torch.linalg.cholesky(covariance)


def fit(target, centers, donor, body, words, sigma, vocab, label, steps, clock=None):
    torch.manual_seed(987)
    dev = target.device
    rng = torch.Generator(device=dev).manual_seed(835)
    model = AnchoredField(vocab).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.02,
                            fused=dev.type == "cuda")
    for k in range(steps):
        ids = torch.randint(len(words), (64,), device=dev, generator=rng)
        y, cue = target[ids], donor[ids]
        eps = torch.randn(y.shape, device=dev, generator=rng)
        if clock is not None:
            eps = torch.einsum("jts,bsjc->btjc", clock, eps)
        origin = centers[ids]
        x = jitter(origin, eps, sigma)
        t = torch.rand(len(x), device=dev, generator=rng)
        state, velocity = path_velocity(x, y, t)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            prediction = model(state, body[ids], cue, words[ids], t)
        loss = ((prediction - velocity) / sigma).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if (k + 1) % 500 == 0 or k + 1 == steps:
            print("fit", label, k + 1, round(loss.item(), 6), flush=True)
    return model.eval()


@torch.inference_mode()
def rollout(model, eps, center, sigma, proximal, cue, labels, steps, clock=None):
    frames = []
    dev = eps.device
    for start in range(0, len(eps), 64):
        sl = slice(start, start + 64)
        e = eps[sl] if clock is None else torch.einsum("jts,bsjc->btjc", clock, eps[sl])
        q = jitter(center[sl], e, sigma)
        for k in range(steps):
            t = torch.full((len(q),), k / steps, device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v = model(q, proximal[sl], cue[sl], labels[sl], t)
            q = G.normalize(G.expmap(q, v / steps))
        frames.append(q)
    return torch.cat(frames)


def interp_rotations(q, length):
    steps = torch.linspace(0, len(q) - 1, length, device=q.device)
    left = steps.long()
    right = (left + 1).clamp_max(len(q) - 1)
    return G.geodesic(q[left], G.align_sign(q[right], q[left]), (steps - left)[:, None, None])


def render(packed, q, stats, strength):
    cursor = 0
    poses, spans = [], []
    dev = q.device if q is not None else stats[0].device
    standard = tuple(t.cpu().numpy() for t in stats)
    for _, base, _, regions in packed:
        output = torch.as_tensor(base, device=dev).clone()
        local = []
        for a, b, target, *_ in regions:
            o = output[a:b]
            if q is not None:
                anchor = hand_chart(o, stats)
                goal = interp_rotations(q[cursor], b - a)
                ticks = (torch.arange(b - a, device=dev) + .5) / (b - a)
                taper = strength * torch.sin(torch.pi * ticks).square()[:, None, None]
                y = G.geodesic(anchor, G.align_sign(goal, anchor), taper)
                output[a:b] = write_chart(o, y, stats)
            current = output[a:b].cpu().numpy().copy()
            local.append((*angular_errors(current, target, standard), current, target))
            cursor += 1
        poses.append(output.cpu().numpy())
        spans.append(local)
    return poses, spans


def args_for_run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    p.add_argument("--train-spans", type=Path)
    p.add_argument("--dev-spans", type=Path)
    p.add_argument("--clips", type=int, default=96)
    p.add_argument("--train-windows", type=int, default=12000)
    p.add_argument("--updates", type=int, default=2000)
    p.add_argument("--source-kinds", nargs="+", default=["unconditional", "lexical_mean", "anchored"],
                   choices=("unconditional", "lexical_mean", "anchored", "shrunk", "shrunk_temporal"))
    return p.parse_args()


def main():
    args = args_for_run()
    torch.set_num_threads(1)
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    lib = collect(args, cfg)
    packed = matching_clips(args, cfg, lib)
    motion, donors, words, signers = sample_pairs(lib, args.train_windows)
    print("fit windows", len(motion), "eval clips", len(packed), flush=True)
    vocabulary = {g: i + 1 for i, g in enumerate(sorted({w for p in words for w in p}))}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = tuple(torch.as_tensor(t, device=dev) for t in standard_pose())
    train, samples = (construct(z, dev) for z in (motion, donors))
    y = hand_chart(train, stats)
    anchor = hand_chart(samples, stats)
    prior = G.normalize(y.mean((0, 1), keepdim=True))
    radii = G.geodesic_distance(prior, G.align_sign(y, prior))
    sigma = (.5 * radii.square().mean((0, 1)).sqrt()).clamp_min(.035)[None, None, :, None]
    train_words = encode_words(words, vocabulary, dev)
    n_vocab = len(vocabulary) + 1
    signer_map = {g: k + 1 for k, g in enumerate(sorted(set(signers)))}
    train_signers = torch.tensor([signer_map[x] for x in signers], device=dev)
    means = exclude_signer_means(y, train_words[:, 1], train_signers, n_vocab,
                                len(signer_map) + 1, prior)
    full = [p for _, _, p, _ in packed]
    refs = joint_data(full)
    speed = dynamics_of(refs)
    regions = [(base[a:b], good, bad, detail) for _, base, _, spans in packed
               for a, b, _, good, bad, detail in spans]
    query = construct([sample(p, np.linspace(0, len(p) - 1, GRID)) for p, *_ in regions], dev)
    guides = construct([z[1].motion for z in regions], dev)
    cue = hand_chart(guides, stats)
    decoy = hand_chart(construct([z[2].motion for z in regions], dev), stats)
    query_words = encode_words([(d["neighbors"][0], q.word, d["neighbors"][1])
                                for _, q, _, d in regions], vocabulary, dev)
    query_signers = torch.tensor([signer_map.get(d["receiver_signer"], 0)
                                  for *_, d in regions], device=dev)
    eps = torch.randn(cue.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(887))
    arms = {"base": None, "raw_anchor": cue}
    args.output.mkdir(parents=True, exist_ok=True)
    training = {"unconditional": prior.expand_as(y), "anchored": anchor,
                "lexical_mean": means[train_words[:, 1], train_signers]}
    inference = {"unconditional": prior.expand_as(cue), "anchored": cue,
                 "lexical_mean": means[query_words[:, 1], query_signers]}
    distance = (train[..., 12:24] - samples[..., 12:24]).square().mean((1, 2))
    test_dist = (query[..., 12:24] - guides[..., 12:24]).square().mean((1, 2))
    shrinkage = learn_shrinkage(training["lexical_mean"], anchor, y, distance)
    training["shrunk"] = shrunk_source(training["lexical_mean"], anchor, distance, shrinkage)
    inference["shrunk"] = shrunk_source(inference["lexical_mean"], cue, test_dist, shrinkage)
    rho, clock = temporal_noise(y, training["shrunk"])
    lengths = {k: G.geodesic_distance(v, G.align_sign(y, v)).mean().item()
               for k, v in training.items()}
    wanted = hand_chart(construct([
        sample(p.goal, np.linspace(0, len(p.goal) - 1, GRID))
        for _, _, _, spans in packed for p in spans
    ], dev), stats)
    dev_lengths = {k: G.geodesic_distance(v, G.align_sign(wanted, v)).mean().item()
                   for k, v in inference.items()}
    for kind in args.source_kinds:
        center_kind = "shrunk" if kind == "shrunk_temporal" else kind
        origin = training[center_kind]
        coloring = clock if kind == "shrunk_temporal" else None
        model = fit(y, origin, anchor, train[..., PART], train_words, sigma, n_vocab,
                    kind, args.updates, coloring)
        checkpoint = {"model": model.state_dict(), "prior": prior.cpu(), "sigma": sigma.cpu(),
                      "vocabulary": vocabulary, "data": args.data, "signers": signer_map,
                      "clock": None if coloring is None else coloring.cpu()}
        torch.save(checkpoint, args.output / f"{kind}.pt")
        candidates = {f"{kind}_{nfe}": (inference[center_kind], nfe) for nfe in (5, 1)}
        if kind == "anchored":
            candidates["wrong_source_5"] = (decoy, 5)
        for variant, (center, steps) in candidates.items():
            arms[variant] = rollout(model, eps, center, sigma, query[..., PART], cue, query_words,
                                    steps, coloring)
    torch.save({"means": means.cpu(), "sigma": sigma.cpu(),
                "shrinkage": [t.cpu() for t in shrinkage]}, args.output / "calibration.pt")
    rows = [r for r, *_ in packed]
    result = {"split": "val", "trains": len(y), "clips": len(packed), "signs": len(regions),
              "updates": args.updates, "noise_seed": 887, "mean_s3_origin_angle": lengths,
              "dev_s3_origin_angle": dev_lengths,
              "shrinkage_coefficients": shrinkage[1][..., [0, 1, 2, 17]].cpu().tolist(),
              "dev_farthest_bucket": float((test_dist > shrinkage[0][-1]).float().mean()),
              "temporal_rho_by_joint": rho.cpu().tolist(),
              "local_columns": ["palm_deg", "finger_deg", "hand_jpe_cm", "hand_pa_cm",
                                "hand_velocity_error_cm_per_frame"], "arms": {}}
    values = {}
    for arm, sample_q in arms.items():
        poses, slots = render(packed, sample_q, stats, strength=.80)
        real = joint_data(poses)
        native = geometry(real, refs)
        features = np.stack(list(native.values()), axis=1)
        within = local_scores(slots)
        values[arm] = np.column_stack((within, features))
        row = {"local": within.mean(0).tolist(), "full": features.mean(0).tolist(),
               "ratios": (dynamics_of(real) / speed).tolist()}
        if arm != "base":
            row["delta_base"] = paired_intervals(values[arm] - values["base"], rows)
        result["full_columns"] = list(native)
        result["arms"][arm] = row
        (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
        folder = args.output / arm
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "generation.npz",
                            **{r["name"]: q for r, q in zip(rows, poses, strict=True)})
        print(arm, row["local"], row["full"], flush=True)
    for arm in ("anchored_5", "anchored_1", "shrunk_temporal_5", "shrunk_temporal_1"):
        if arm not in values:
            continue
        ref = arm.rsplit("_", 1)[-1]
        result["arms"][arm]["paired"] = {
            other: paired_intervals(values[arm] - values[other], rows)
            for other in ("raw_anchor", f"unconditional_{ref}", f"lexical_mean_{ref}", f"shrunk_{ref}")
            if other in values}
    (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(args.output / "by_clip.npz", ids=[r["name"] for r in rows], **values)


if __name__ == "__main__":
    main()
