"""Region masking and a calibrated d64 codec with latent and decoded assignment links."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .assignment import ConvMatcher, WindowMatcher, assignment_scores, pair_logits, posterior_kl
from ..core.autoencoder import Compressor, MotionDecoder, part_mse
from ..core.data import PART_SLICES, valid_frames, with_velocity
from ..core.layers import Attention, Transformer, init_weights, masked_mean
from .redesign_instrument import audit, check_pairs, fit_matcher, matched_pairs, pair_batch, read_logits, rngs
from ..core.stages import atomic_save, latent_stats
from ..core.training import lr_factor, precision_context

# Body and each hand have FK features computed with all other regions neutral.
# Keeping the FK inputs region-local prevents information leaking across a mask.
LANDMARK_SIZES = (36, 63, 63, 0)
POSE_SIZES = tuple(sl.stop - sl.start for sl in PART_SLICES.values())
KIN_SIZES = tuple(2 * p + g for p, g in zip(POSE_SIZES, LANDMARK_SIZES, strict=True))


@torch.no_grad()
def local_landmark_cache(clips, fk, device):
    chunks = []
    frames = torch.cat(clips.poses)
    for batch in frames.split(2048):
        features = batch.to(device)
        parts = []
        for region in ("body", "lhand", "rhand"):
            sl = PART_SLICES[region]
            neutral = torch.zeros_like(features)
            neutral[:, sl] = features[:, sl]
            points = fk.from_features(neutral)
            center = points["pelvis"][:, None] if region == "body" else points[region][:, :1]
            parts.append((10 * (points[region] - center)).flatten(1))
        chunks.append(torch.cat(parts, -1).half().cpu())
    return list(torch.cat(chunks).split(clips.lengths.tolist()))


def regional_features(poses, landmarks):
    delta = torch.zeros_like(poses)
    delta[:, 1:] = poses[:, 1:] - poses[:, :-1]
    return [torch.cat((poses[..., sl], delta[..., sl], geo), -1)
            for sl, geo in zip(PART_SLICES.values(), landmarks.split(LANDMARK_SIZES, -1),
                               strict=True)]


class RegionEncoder(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        region_width = width // 4
        self.projections = nn.ModuleList(nn.Linear(size, region_width) for size in KIN_SIZES)
        self.region = nn.Parameter(torch.randn(4, region_width) * .02)
        self.missing = nn.Parameter(torch.randn(4, region_width) * .02)
        self.norm = nn.LayerNorm(region_width)
        self.mix = Attention(region_width, 4, rope=False)
        self.temporal = Transformer(width, depth, 8, mlp_ratio=3)
        self.out = nn.LayerNorm(width)
        init_weights(self)

    def forward(self, regions, valid, hidden=None):
        h = torch.stack([proj(region) for proj, region in zip(self.projections, regions,
                                                           strict=True)], dim=2)
        if hidden is not None:
            h = torch.where(hidden[..., None], self.missing, h)
        h = (h + self.region).flatten(0, 1)
        h = h + self.mix(self.norm(h), None)
        h = h.flatten(1).reshape(*valid.shape, -1)
        return self.out(self.temporal(h, valid)[-1]) * valid[..., None]


def region_mask(lengths, valid, rng):
    b = len(lengths)
    spans = torch.tensor([4, 8, 16], device=lengths.device)
    width = spans[torch.randint(3, (b, 2), generator=rng, device=lengths.device)]
    width = torch.minimum(width, (lengths[:, None] - 1).clamp_min(1))
    start = (torch.rand((b, 2), generator=rng, device=lengths.device)
             * (lengths[:, None] - width + 1)).long()
    region = torch.rand((b, 4), generator=rng, device=lengths.device).argsort(1)[:, :2]
    frame = torch.arange(valid.size(1), device=lengths.device)
    active = (frame[None, :, None] >= start[:, None]) & (frame[None, :, None] <
                                                        (start + width)[:, None])
    return (active[..., None] & F.one_hot(region, 4)[:, None].bool()).any(2) & valid[..., None]


def mask_encoder_input(features, hidden):
    """The next frame's velocity must not reveal a masked pose at its left endpoint."""
    previous = F.pad(hidden[:, :-1], (0, 0, 1, 0))
    output = []
    for i, (size, feature) in enumerate(zip(POSE_SIZES, features, strict=True)):
        pose, velocity, landmark = feature.split((size, size, LANDMARK_SIZES[i]), -1)
        velocity = velocity.masked_fill((hidden | previous)[..., i, None], 0)
        output.append(torch.cat((pose, velocity, landmark), -1))
    return output


def landmarks_batch(cache, ids, device):
    return pad_sequence([cache[i] for i in ids], batch_first=True).to(device).float()


class AssignmentCodec(nn.Module):
    def __init__(self, width, depth, dim, decoder_width, decoder_depth):
        super().__init__()
        self.encoder = RegionEncoder(width, depth)
        self.compressor = Compressor(width, dim, width * 2, 8)
        self.decoder = MotionDecoder(dim, decoder_width, decoder_depth, 8)
        init_weights(self.compressor)
        init_weights(self.decoder)
        self.register_buffer("latent_mean", torch.zeros(dim))
        self.register_buffer("latent_std", torch.ones(dim))
        self.latent_dim = dim

    def posterior(self, pose, landmarks, lengths):
        valid = valid_frames(lengths, pose.size(1))
        features = regional_features(pose, landmarks)
        return self.compressor(self.encoder(features, valid), valid)

    def decode(self, latent, lengths):
        valid = valid_frames(lengths, latent.size(1))
        return self.decoder(latent, valid).float() * valid[..., None]

    def decode_flow(self, q, lengths):
        return self.decode(q.float() * self.latent_std + self.latent_mean, lengths)


def pair_sample(sources, rng, count):
    fold = int(rng.choice(len(sources), p=np.asarray([len(p) for p, _ in sources]) /
                          sum(len(p) for p, _ in sources)))
    pairs, targets = sources[fold]
    chosen = rng.choice(len(pairs), size=min(count, len(pairs)), replace=False)
    return fold, pairs[chosen], targets[chosen]


def optimize(stage, models, updates, lr, compute, device, precision, progress):
    params = [p for m in models for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    started = time.monotonic()
    for step in range(updates):
        opt.param_groups[0]["lr"] = lr * lr_factor(step, min(updates // 10, 100), updates, .1)
        opt.zero_grad(set_to_none=True)
        with precision_context(device, precision):
            loss = compute()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == updates:
            progress(stage, step + 1, updates, float(loss.detach()), time.monotonic() - started)


def fit_encoder(codec_args, linked, train, landmarks, instruments, settings, device, precision,
                seed, progress):
    rng, gen = rngs(seed, device)
    encoder = RegionEncoder(codec_args["width"], codec_args["depth"]).to(device)
    heads = nn.ModuleList(nn.Linear(codec_args["width"], size) for size in KIN_SIZES).to(device)
    reader = WindowMatcher(codec_args["width"], train.tokens[0].size(1), depth=1).to(device)

    def compute():
        _, pairs, p = pair_sample(instruments["oof"], rng, settings["pair_batch"])
        pose, lengths, tokens, mask = pair_batch(train, pairs, device)
        geometry = landmarks_batch(landmarks, pairs.reshape(-1), device)
        valid = valid_frames(lengths, pose.size(1))
        hidden = region_mask(lengths, valid, gen)
        features = regional_features(pose, geometry)
        h = encoder(mask_encoder_input(features, hidden), valid, hidden)
        recon = torch.stack([masked_mean((head(h).float() - target).square(), hidden[..., i])
                             for i, (head, target) in enumerate(zip(heads, features, strict=True))])
        logits = pair_logits(reader, h, lengths, tokens, mask, torch.ones_like(lengths).float())
        hard = F.softplus(-logits).mean()
        loss = posterior_kl(logits.float(), p.to(device)) + .20 * hard
        return recon.mean() + (settings["encoder_weight"] if linked else 0.) * loss

    optimize("p1_encoder_link" if linked else "p1_encoder_masked",
             (encoder, heads, reader), settings["encoder_updates"], 3e-4, compute, device,
             precision, progress)
    return encoder.eval().requires_grad_(False)


def fit_codec(codec_args, encoder, linked, train, landmarks, instruments, settings, fk,
              device, precision, seed, progress, stage):
    rng, gen = rngs(seed, device)
    codec = AssignmentCodec(**codec_args).to(device)
    codec.encoder.load_state_dict(encoder.state_dict())
    codec.encoder.eval().requires_grad_(False)
    reader = WindowMatcher(codec_args["dim"], train.tokens[0].size(1), depth=2).to(device)
    weights = {part: 1. for part in PART_SLICES}

    def compute():
        fold, pairs, p = pair_sample(instruments["oof"], rng, settings["pair_batch"])
        x, lengths, tokens, mask = pair_batch(train, pairs, device)
        valid = valid_frames(lengths, x.size(1))
        geo = landmarks_batch(landmarks, pairs.reshape(-1), device)
        mean, logvar = codec.posterior(x, geo, lengths)
        eps = torch.randn(mean.shape, device=device, generator=gen)
        predicted = codec.decode(mean + eps * (.5 * logvar).exp(), lengths)
        rec, _ = part_mse(predicted, x, valid, weights)
        vel = masked_mean(((predicted[:, 1:] - predicted[:, :-1]) -
                           (x[:, 1:] - x[:, :-1])).square(), valid[:, 1:])
        body, hand = fk(predicted, x, lengths, settings["fk_frames"])
        kl = masked_mean(.5 * (mean.square() + logvar.exp() - logvar - 1).sum(-1), valid)
        time = torch.ones(len(x), device=device)
        latent = pair_logits(reader, mean, lengths, tokens, mask, time)
        deterministic = codec.decode(mean, lengths)
        decoded = pair_logits(instruments["teachers"][fold], with_velocity(deterministic, lengths),
                              lengths, tokens, mask, time) * instruments["scales"][fold]
        target = p.to(device)
        link = posterior_kl(latent.float(), target) + posterior_kl(decoded.float(), target)
        return (rec + .1 * vel + .02 * (body + hand) + 1e-4 * kl
                + (settings["codec_weight"] if linked else 0.) * link)

    optimize(stage, (codec, reader), settings["codec_updates"], 4e-4, compute, device,
             precision, progress)
    return codec.eval().requires_grad_(False)


@torch.no_grad()
def encode(codec, clips, landmarks, device, precision):
    order = np.argsort(clips.lengths)
    stored = [None] * len(order)
    for ids in np.array_split(order, max(1, (len(order) + 23) // 24)):
        x = pad_sequence([clips.poses[i] for i in ids], batch_first=True).to(device)
        length = torch.as_tensor(clips.lengths[ids], device=device)
        with precision_context(device, precision):
            mean, _ = codec.posterior(x, landmarks_batch(landmarks, ids, device), length)
        for i, value, n in zip(ids, mean.cpu(), clips.lengths[ids], strict=True):
            stored[i] = value[:n].clone()
    return stored


@torch.no_grad()
def reconstruct(codec, motion, device):
    rows = []
    for start in range(0, len(motion), 24):
        subset = motion[start:start + 24]
        x = pad_sequence(subset, batch_first=True).to(device)
        length = torch.tensor([len(x) for x in subset], device=device)
        result = codec.decode(x, length).cpu()
        rows.extend(x[:len(q)].clone() for x, q in zip(result, subset, strict=True))
    return rows


def fit_and_audit_codec(codec, train, dev, train_geo, dev_geo, instruments, settings, fk,
                        device, precision, seed, path):
    train_q = encode(codec, train, train_geo, device, precision)
    dev_q = encode(codec, dev, dev_geo, device, precision)
    # The independent-fit and calibration broadcasts stay outside codec optimisation and
    # normalization. Readouts and gates are tuned on train; dev is report-only.
    mean, std = latent_stats(train_q, instruments["main"].tolist(), .01)
    codec.latent_mean.copy_(mean)
    codec.latent_std.copy_(std)
    atomic_save(codec.state_dict(), path)
    cal_pairs, dev_pairs = (instruments["pairs"][key] for key in ("cal", "dev"))
    cal_ids = np.unique(cal_pairs)
    train_rec = train.poses.copy()
    for index, result in zip(cal_ids, reconstruct(codec, [train_q[i] for i in cal_ids], device),
                             strict=True):
        train_rec[index] = result
    dev_rec = reconstruct(codec, dev_q, device)
    evaluator = instruments["independent"]
    scale = instruments["independent_scale"]
    audit_rows = {}
    for name, clips, pairs, rec, ids in (("cal", train, cal_pairs, train_rec, cal_ids),
                                        ("dev", dev, dev_pairs, dev_rec, np.arange(len(dev_q)))):
        logits = read_logits(evaluator, clips, pairs, device, velocity=True, motion=rec)
        mse = float(np.mean([float((rec[i] - clips.poses[i]).square().mean()) for i in ids]))
        fk_row = []
        for batch in np.array_split(ids, max(1, (len(ids) + 23) // 24)):
            a = pad_sequence([rec[i] for i in batch], batch_first=True).to(device)
            b = pad_sequence([clips.poses[i] for i in batch], batch_first=True).to(device)
            lengths = torch.as_tensor(clips.lengths[batch], device=device)
            with torch.no_grad():
                body, hand = fk(a, b, lengths, 16)
            fk_row.append((len(batch), float(body), float(hand)))
        audit_rows[name] = {
            "decoded": assignment_scores(logits, scale), "mse": mse,
            "fk_body": sum(n * body for n, body, _ in fk_row) / len(ids),
            "fk_hand": sum(n * hand for n, _, hand in fk_row) / len(ids),
        }
    train_q = [(q - mean) / std for q in train_q]
    dev_q = [(q - mean) / std for q in dev_q]
    torch.manual_seed(seed)
    readout = ConvMatcher(codec.latent_dim, train.tokens[0].size(1)).to(device)

    def make_pairs(pair_seed):
        return check_pairs(matched_pairs(train, instruments["reference"], pair_seed),
                           "independent latent readout")

    fit_matcher(readout, train, make_pairs, settings["readout_updates"], 3e-4, device, precision,
                seed, motion=train_q)
    results, scale = audit(readout, train, cal_pairs, dev, dev_pairs, device, motion=train_q,
                           dev_motion=dev_q)
    for name, stats in results.items():
        audit_rows["cal" if name == "calibration" else name]["latent"] = stats
    atomic_save({"model": readout.state_dict(), "scale": scale}, path.with_name("readout.pt"))
    return audit_rows, train_q, dev_q
