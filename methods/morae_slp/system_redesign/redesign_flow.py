"""CFM and the held-out, same-state caption-swap diagnostic and loss."""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .assignment import WindowMatcher, assignment_scores, encode_prompts, inverse_temperature
from ..core.data import valid_frames
from ..core.dit import DurationHead, LatentDiT
from ..core.flow import integrate, training_pair
from .redesign_codec import AssignmentCodec, optimize
from .redesign_instrument import (
    BINS,
    at_time,
    clip_target,
    fit_matcher,
    nuisance_logits,
    pair_batch,
    read_logits,
    rngs,
    signed_gradient,
    vector_rms,
)
from ..core.stages import atomic_save
from ..core.text import TextEncoder
from ..core.training import lr_factor, precision_context


def language(clips, ids, device):
    return torch.tensor([clips.languages[i] for i in ids], device=device)


def fit_duration(train, main, text_dim, settings, device, precision, seed, progress):
    rng, _ = rngs(seed, device)
    head = DurationHead(text_dim, token_count=False).to(device)

    def compute():
        ids = rng.choice(main, min(len(main), 64), replace=False)
        _, lengths, tokens, mask = train.batch(ids, device)
        return F.l1_loss(head(tokens, mask, language(train, ids, device)).float(),
                         lengths.float().log())

    optimize("p2_duration", (head,), settings["duration_updates"], .001, compute, device,
             precision, progress)
    return head.eval().requires_grad_(False)


def read_field(model, state, valid, tokens, mask, times, langs, *, swapped=False):
    drop = torch.zeros(len(state), device=state.device, dtype=torch.bool)
    if swapped:
        partner = torch.arange(len(state), device=state.device) ^ 1
        conditions = model.condition(torch.cat((tokens, tokens[partner])),
                                     torch.cat((mask, mask[partner])),
                                     torch.cat((langs, langs[partner])), drop.repeat(2))
        result = model(state.repeat(2, 1, 1), times.repeat(2), valid.repeat(2, 1),
                       conditions).float()
        a, b = result.chunk(2)
        return (a - b) * valid[..., None]
    conditions = model.condition(tokens, mask, langs, drop)
    return model(state, times, valid, conditions).float() * valid[..., None]


def fit_endpoint(train, motion, independent_fit, settings, device, precision, seed, progress):
    rng, gen = rngs(seed, device)
    model = LatentDiT(motion[0].size(1), train.tokens[0].size(1), width=192, depth=4,
                      heads=4, ff=512, dropout=0.).to(device)

    def compute():
        ids = rng.choice(independent_fit, min(24, len(independent_fit)), replace=False)
        q, lengths, tokens, mask = train.batch(ids, device, motion)
        valid = valid_frames(lengths, q.size(1))
        bins = torch.tensor(BINS, device=device)
        t = bins[torch.randint(len(bins), (len(q),), device=device, generator=gen)]
        state = at_time(q, lengths, t, gen)
        out = read_field(model, state, valid, tokens, mask, t, language(train, ids, device))
        return per_clip_mse(out, q, valid).mean()

    optimize("p2_endpoint_reference", (model,), settings["critic_updates"], 5e-4, compute,
             device, precision, progress)
    return model.eval().requires_grad_(False)


def per_clip_mse(a, b, valid):
    return ((a - b).square() * valid[..., None]).sum((1, 2)) / (valid.sum(1) * a.size(-1))


def cosines(a, b):
    a, b = a.flatten(1), b.flatten(1)
    return F.cosine_similarity(a, b, dim=-1, eps=1e-8)


def fit_critic(kind, train, train_q, dev, dev_q, instruments, endpoint, settings,
               device, precision, seed, path, log=None):
    pairs = np.concatenate([p for p, _ in instruments["exact"]])
    targets = torch.cat([p for _, p in instruments["exact"]])
    torch.manual_seed(seed)
    clean = WindowMatcher(train_q[0].size(1), train.tokens[0].size(1)).to(device)
    fit_matcher(clean, train, lambda _s: pairs, settings["critic_updates"], 4e-4, device,
                precision, seed, motion=train_q, regime=f"{kind}_noisy", targets=targets, log=log)
    cal, confirm = [instruments["pairs"][key] for key in ("cal_exact", "dev_exact")]
    nuisance = {
        "cal": assignment_scores(nuisance_logits(instruments["nuisance"], train, cal)),
        "dev": assignment_scores(nuisance_logits(instruments["nuisance"], dev, confirm)),
    }
    diagnostics, eligible, scales, caps = {}, [], {}, {}
    for t in BINS:
        score_cal = read_logits(clean, train, cal, device, motion=train_q, time=t,
                                seed=seed + 1, draws=3)
        score_dev = read_logits(clean, dev, confirm, device, motion=dev_q, time=t,
                                seed=seed + 2, draws=3)
        scales[t] = inverse_temperature(score_cal)
        stats_cal = assignment_scores(score_cal, scales[t])
        stats_dev = assignment_scores(score_dev, scales[t])
        transfer_cal, cap = check_direction(clean, endpoint, train, train_q, cal, t, scales[t],
                                             device, seed + 3)
        transfer_dev, _ = check_direction(clean, endpoint, dev, dev_q, confirm, t, scales[t],
                                           device, seed + 4)
        caps[t] = cap
        # Train-calibration only. Dev reports confirmation independently of selection.
        passed = (stats_cal["logloss"] < nuisance["cal"]["logloss"] and cap > 1e-8
                  and transfer_cal["cosine"] > 0)
        if passed:
            eligible.append(t)
        diagnostics[str(t)] = {"cal": stats_cal, "dev": stats_dev, "direction_cal": transfer_cal,
                               "direction_dev": transfer_dev, "rms_cap": cap, "eligible": passed,
                               "dev_confirmation": (stats_dev["logloss"] < nuisance["dev"]["logloss"]
                                                    and transfer_dev["cosine"] > 0)}
    atomic_save({"critic": clean.state_dict(), "scales": scales, "caps": caps,
                 "eligible": eligible}, path)
    return clean, scales, caps, eligible, {"nuisance": nuisance, "bins": diagnostics}


def check_direction(critic, endpoint, clips, motion, pairs, t, scale, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    targets, rms = [], []
    for start in range(0, len(pairs), 8):
        chunk = pairs[start:start + 8]
        q, lengths, tokens, mask = pair_batch(clips, chunk, device, motion)
        valid = valid_frames(lengths, q.size(1))
        times = torch.full((len(q),), t, device=device)
        z = at_time(q, lengths, times, rng)
        target = signed_gradient(critic, z, valid, tokens, mask, times, scale)
        with torch.no_grad():
            endpoint_direction = read_field(endpoint, z, valid, tokens, mask, times,
                                            language(clips, chunk.reshape(-1), device),
                                            swapped=True) / (1 - t)
        # Varying padded lengths across chunks require reducing before concatenating.
        targets.append(cosines(target, endpoint_direction).cpu())
        rms.append(vector_rms(target, valid).cpu())
    similarity = torch.cat(targets)
    return {"cosine": float(similarity.mean()), "positive": float(similarity.gt(0).float().mean()),
            "states": len(similarity)}, float(torch.cat(rms).quantile(.95))


def fit_flow(kind, train, motion, instruments, model_args, settings, device, precision, seed,
             progress, stage, *, critic_bundle=None, bins=()):
    rng, gen = rngs(seed, device)
    model = LatentDiT(motion[0].size(1), train.tokens[0].size(1), **model_args).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(.99)).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["flow_lr"], weight_decay=.01)
    pool = instruments["main"]
    if critic_bundle is None:
        critic, scales, caps = None, {}, {}
    else:
        critic, scales, caps = critic_bundle
    pairs = np.concatenate([pair for pair, _ in instruments["exact"]])
    if kind != "cfm" and (not len(bins) or critic is None):
        raise ValueError("Directional training requires audited bins and a critic")
    start = time.monotonic()
    total = settings["flow_updates"]
    for step in range(total):
        ids = rng.choice(pool, min(settings["flow_batch"], len(pool)), replace=False)
        q, lengths, text, mask = train.batch(ids, device, motion)
        valid = valid_frames(lengths, q.size(1))
        t = torch.rand(len(q), device=device, generator=gen)
        noise = torch.randn(q.shape, device=device, generator=gen)
        z, velocity = training_pair(q, noise, t)
        z = z * valid[..., None]
        model.train()
        with precision_context(device, precision):
            pred = read_field(model, z, valid, text, mask, t, language(train, ids, device))
            loss = per_clip_mse(pred, velocity, valid).mean()
        primary = loss.detach()
        auxiliary = None
        if bins:
            chosen = pairs[rng.choice(len(pairs), min(settings["flow_pair_batch"], len(pairs)),
                                      replace=False)]
            assert np.all(train.lengths[chosen[:, 0]] == train.lengths[chosen[:, 1]])
            chosen_times = list(rng.choice(bins, len(chosen)))
            p, lens, text, mask = pair_batch(train, chosen, device, motion)
            times = torch.tensor(chosen_times, device=device, dtype=p.dtype).repeat_interleave(2)
            keep = valid_frames(lens, p.size(1))
            state = at_time(p, lens, times, gen)
            target = signed_gradient(critic, state, keep, text, mask, times, 1.)
            mul = torch.tensor([scales[t] for t in chosen_times], device=device,
                               dtype=p.dtype).repeat_interleave(2)
            cap = torch.tensor([caps[t] for t in chosen_times], device=device,
                               dtype=p.dtype).repeat_interleave(2)
            target = clip_target(target * mul[:, None, None], keep, cap)
            if kind == "reverse":
                target = -target
            # Both conditions see the same state with dropout disabled in the auxiliary pass.
            model.eval()
            with precision_context(device, precision):
                response = read_field(model, state, keep, text, mask, times,
                                      language(train, chosen.reshape(-1), device), swapped=True)
                element = F.smooth_l1_loss(response, target, reduction="none", beta=.1)
                auxiliary = (element.sum((1, 2)) / (keep.sum(1) * p.size(-1))).mean()
                loss = loss + (0. if kind == "cfm" else settings["flow_weight"]) * auxiliary
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = settings["flow_lr"] * lr_factor(
            step, min(200, total // 10), total, .1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        ema.update_parameters(model)
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == total:
            progress(stage, step + 1, total, float(loss.detach()), time.monotonic() - start,
                     cfm=float(primary), response=None if auxiliary is None else float(auxiliary.detach()))
    return ema.module.eval().requires_grad_(False)


def seeded_noise(names, lengths, dim, device, seed):
    rng = torch.Generator(device=device)
    rows = []
    for name, length in zip(names, lengths, strict=True):
        digest = hashlib.blake2b(f"{seed}/0/{name}".encode(), digest_size=8).digest()
        rng.manual_seed(int.from_bytes(digest, "little"))
        rows.append(torch.randn((length, dim), device=device, generator=rng))
    return pad_sequence(rows, batch_first=True)


@torch.no_grad()
def sample(model, codec, duration, clips, steps, device, precision, seed):
    motions, latents = [], []
    for start in range(0, len(clips.names), 16):
        ids = np.arange(start, min(start + 16, len(clips.names)))
        tokens = pad_sequence([clips.tokens[i] for i in ids], batch_first=True).to(device).float()
        mask = valid_frames(torch.as_tensor(clips.token_counts[ids], device=device), tokens.size(1))
        langs = language(clips, ids, device)
        with precision_context(device, precision):
            log_length = duration(tokens, mask, langs).float()
            length = log_length.clamp(math.log(40), math.log(400)).exp().round().long()
            state = seeded_noise(clips.names[ids], length.tolist(), codec.latent_dim, device, seed)
            valid = valid_frames(length, state.size(1))
            condition = model.condition(tokens, mask, langs, torch.zeros_like(length).bool())
            q = integrate(lambda z, t: model(z, t, valid, condition).float(), state, steps,
                          "euler", valid)
        poses = codec.decode_flow(q, length).cpu()
        lengths = length.tolist()
        motions.extend(poses[i, :n].clone() for i, n in enumerate(lengths))
        q = q.cpu()
        latents.extend(q[i, :n].clone() for i, n in enumerate(lengths))
    return motions, latents


@torch.no_grad()
def rollout_directions(model, duration, endpoint, critic_bundle, clips, pairs, motion, device,
                       seed):
    critic, scales, _ = critic_bundle
    rows = {t: {"cfm_state": [], "rollout_state": []} for t in BINS}
    for start in range(0, len(pairs), 8):
        chosen = pairs[start:start + 8]
        ids = chosen.reshape(-1)
        q, lengths, tokens, mask = pair_batch(clips, chosen, device, motion)
        valid = valid_frames(lengths, q.size(1))
        langs = language(clips, ids, device)
        z0 = seeded_noise(clips.names[ids], lengths.tolist(), q.size(-1), device, seed)
        predicted = duration(tokens, mask, langs).clamp(math.log(40), math.log(400))
        length = predicted.exp().round().long()
        z = seeded_noise(clips.names[ids], length.tolist(), q.size(-1), device, seed)
        predicted_valid = valid_frames(length, z.size(1))
        for step in range(17):
            time = step / 20
            times = torch.full((len(z),), time, device=device)
            for t in BINS:
                if step != round(20 * t):
                    continue
                for key, state, keep in (
                    ("cfm_state", training_pair(q, z0, times)[0], valid),
                    ("rollout_state", z, predicted_valid),
                ):
                    response = read_field(model, state, keep, tokens, mask, times, langs,
                                          swapped=True)
                    reference = read_field(endpoint, state, keep, tokens, mask, times, langs,
                                           swapped=True) / (1 - t)
                    gradient = signed_gradient(critic, state, keep, tokens, mask, times, scales[t])
                    rows[t][key].append(torch.stack((cosines(response, reference),
                                                     cosines(response, gradient)), 1).cpu())
            z += read_field(model, z, predicted_valid, tokens, mask, times, langs) / 20
    return {str(t): {key: dict(zip(("cosine_endpoint", "cosine_critic"),
                                  torch.cat(values).mean(0).tolist(), strict=True))
                     for key, values in states.items()} for t, states in rows.items()}


class RedesignGenerator:
    """Restore a pilot checkpoint and generate from named text inputs."""

    def __init__(self, path, device="cuda", precision=None):
        self.device = torch.device(device)
        self.precision = precision or ("bf16" if self.device.type == "cuda" else "fp32")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("version") != 1:
            raise ValueError("Unsupported redesign checkpoint")
        self.text = TextEncoder(**state["text"])
        self.codec = AssignmentCodec(**state["codec_args"])
        text_dim = self.text.output_dim
        self.dit = LatentDiT(self.codec.latent_dim, text_dim, **state["dit_args"])
        self.duration = DurationHead(text_dim, token_count=False)
        self.codec.load_state_dict(state["codec"])
        self.dit.load_state_dict(state["dit"])
        self.duration.load_state_dict(state["duration"])
        for model in (self.text, self.codec, self.dit, self.duration):
            model.to(self.device).eval().requires_grad_(False)

    def predict(self, inputs, nfe=5, seed=0):
        if nfe < 1:
            raise ValueError("nfe must be positive")
        if not inputs:
            return []
        prompts = encode_prompts(inputs, self.text, self.device)
        poses, _ = sample(self.dit, self.codec, self.duration, prompts, nfe, self.device,
                          self.precision, seed)
        return [pose.numpy() for pose in poses]
