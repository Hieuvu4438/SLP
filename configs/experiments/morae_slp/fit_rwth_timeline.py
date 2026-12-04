"""Predict coherent gloss and timing hypotheses from the frozen caption alone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.probe_shared_clock import FRAMES
from methods.morae_slp.gloss import word_error_rate


class Timeline(nn.Module):
    def __init__(self, text_dim, n_gloss, max_words, width=192):
        super().__init__()
        self.bos, self.eos = n_gloss, n_gloss + 1
        self.max_words = max_words
        self.text = nn.Sequential(nn.Linear(text_dim, width), nn.LayerNorm(width))
        self.lexical = nn.Embedding(n_gloss + 2, width)
        self.position = nn.Parameter(torch.randn(max_words + 1, width) * .02)
        self.decode = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, 4, 3 * width, dropout=.1, batch_first=True,
                                       activation="gelu", norm_first=True),
            num_layers=2, norm=nn.LayerNorm(width),
        )
        self.next_gloss = nn.Linear(width, n_gloss + 2)
        self.pace = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 2))

    def hidden(self, prefix, memory, memory_valid):
        causal = torch.ones((prefix.shape[1],) * 2, device=prefix.device, dtype=torch.bool).triu(1)
        q = self.lexical(prefix) + self.position[:prefix.shape[1]]
        return self.decode(q, memory, tgt_mask=causal, memory_key_padding_mask=~memory_valid)

    def duration(self, h, word):
        loc, scale = self.pace(torch.cat((h, self.lexical(word)), dim=-1)).float().unbind(-1)
        return loc.clamp(-5., 2.), .06 + F.softplus(scale).clamp_max(1.)

    def forward(self, prefix, memory, valid, words):
        h = self.hidden(prefix, memory, valid)
        return self.next_gloss(h).float(), self.duration(h, words)


def tensors(data, model, device):
    before = [F.pad(x, (1, 0), value=model.bos) for x in data["sequence"]]
    after = [F.pad(x, (0, 1), value=model.eos) for x in data["sequence"]]
    duration = [F.pad(x, (0, 1), value=float("nan")) for x in data["duration"]]
    return [pad_sequence(z, batch_first=True, padding_value=value).to(device)
            for z, value in zip((before, after, duration), (model.bos, -100, float("nan")),
                                strict=True)]


def fit(model, train, device, updates):
    prefix, targets, times = tensors(train, model, device)
    text, keep = [train[k].to(device) for k in ("text", "valid")]
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=.015, fused=device.type == "cuda")
    gen = torch.Generator(device=device).manual_seed(827)
    for k in range(updates):
        ix = torch.randint(len(prefix), (64,), device=device, generator=gen)
        valid_words = targets[ix]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, (loc, scale) = model(prefix[ix], model.text(text[ix].float()), keep[ix],
                                         valid_words.clamp_min(0))
        token_loss = F.cross_entropy(logits.flatten(0, 1), valid_words.flatten())
        valid_clock = times[ix].isfinite()
        y = times[ix][valid_clock].clamp_min(1e-4).log()
        obs, std = loc[valid_clock], scale[valid_clock]
        time_loss = (((y - obs) / std).square() / 2 + std.log()).sum() / valid_clock.sum().clamp_min(1)
        loss = token_loss + .25 * time_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if (k + 1) % 1000 == 0 or k + 1 == updates:
            print("planner", k + 1, [round(x.item(), 4) for x in (token_loss, time_loss)],
                  flush=True)
    return model.eval()


def rasterize(words, clock, frames=FRAMES):
    """Convert positive durations into one label per center of the normalized raster."""
    if len(words) != len(clock) or not len(words):
        raise ValueError("Each plan needs a duration for every nonempty word")
    durations = np.asarray(clock, dtype=float)
    if frames < 1 or not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError("Expected positive finite durations and a nonempty timeline")
    progress = np.cumsum(durations)
    phases = (np.arange(frames) + .5) / frames
    index = np.searchsorted(progress / progress[-1], phases, side="right")
    return np.asarray(words)[index]


@torch.no_grad()
def decode(model, memory, valid, rng=None, *, return_duration=False):
    device = memory.device
    n = len(memory)
    prefix = torch.full((n, 1), model.bos, device=device)
    stopped = torch.zeros(n, device=device, dtype=torch.bool)
    words, spans = [], []
    for j in range(model.max_words):
        h = model.hidden(prefix, memory, valid)[:, -1]
        scores = model.next_gloss(h).float()
        scores[:, [0, model.bos]] = -torch.inf
        if j == 0:
            scores[:, model.eos] = -torch.inf
        if rng is None:
            next_word = scores.argmax(-1)
        else:
            next_word = torch.multinomial(scores.softmax(-1), 1, generator=rng).flatten()
        next_word = torch.where(stopped, model.eos, next_word)
        loc, scale = model.duration(h, next_word)
        if rng is not None:
            loc = loc + scale * torch.randn(loc.shape, device=device, generator=rng)
        words.append(next_word)
        spans.append(loc.clamp(-7., 3.).exp())
        stopped |= next_word == model.eos
        if bool(stopped.all()):
            break
        prefix = torch.cat((prefix, next_word[:, None]), dim=1)
    a, b = [torch.stack(x, dim=1).cpu().numpy() for x in (words, spans)]
    sequences, plans, clock_values = [], [], []
    for word, clock in zip(a, b, strict=True):
        good = word != model.eos
        sequences.append(word[good].tolist())
        plans.append(rasterize(word[good], clock[good]))
        clock_values.append((clock[good] / clock[good].sum()).tolist())
    if return_duration:
        return sequences, clock_values
    return sequences, torch.from_numpy(np.stack(plans)).short()


@torch.no_grad()
def extract(model, data, device, how_many):
    chosen, uniform, sampled, known, sequences = [], [], [], [], []
    rng = torch.Generator(device=device).manual_seed(4657)
    prefixes, targets, _ = tensors(data, model, device)
    for start in range(0, len(data["rows"]), 32):
        sl = slice(start, start + 32)
        h = model.text(data["text"][sl].to(device).float())
        valid = data["valid"][sl].to(device)
        tokens, phase = decode(model, h, valid)
        sequences.extend(tokens)
        chosen.append(phase)
        uniform.extend(rasterize(z, np.ones(len(z))) for z in tokens)
        batch = len(h)
        if how_many:
            _, random = decode(model, h.repeat_interleave(how_many, dim=0),
                               valid.repeat_interleave(how_many, dim=0), rng=rng)
            sampled.append(random.reshape(batch, how_many, FRAMES))
        # Oracle labels isolate the error of the duration model.
        _, (loc, _) = model(prefixes[sl], h, valid, targets[sl].clamp_min(0))
        for sequence, scale in zip(data["sequence"][sl], loc.cpu().exp().numpy(), strict=True):
            known.append(rasterize(sequence.numpy(), scale[:len(sequence)]))
    return {"ids": [r["name"] for r in data["rows"]], "vocab": data["vocab"],
            "greedy": torch.cat(chosen), "greedy_uniform": torch.from_numpy(np.stack(uniform)).short(),
            "sampled": torch.cat(sampled) if sampled else None,
            "oracle_predicted_timing": torch.from_numpy(np.stack(known)).short(),
            "sequence": sequences}


def evaluate(data, plans):
    truth = data["dense"]
    mask = truth >= 0
    equal_real = torch.from_numpy(np.stack([
        rasterize(z.numpy(), np.ones(len(z))) for z in data["sequence"]
    ]))
    columns = {k: float((plans[k][mask] == truth[mask]).float().mean())
               for k in ("greedy", "greedy_uniform", "oracle_predicted_timing")}
    columns["oracle_uniform_timing"] = float((equal_real[mask] == truth[mask]).float().mean())
    hit = (plans["sampled"] == truth[:, None]).float().mean(1)[mask]
    columns["sampled_mean_match"] = hit.mean().item()
    columns["sampled_any_match"] = (hit > 0).float().mean().item()
    refs = [z.tolist() for z in data["sequence"]]
    return {"frame_match": columns, "aligned_dev_clips": int(mask.any(dim=1).sum()),
            "gloss_wer": word_error_rate(plans["sequence"], refs),
            "unk_ref_fraction": sum(x.count(1) for x in refs) / sum(map(len, refs)),
            "dev": len(refs)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=5000)
    p.add_argument("--sampled", type=int, default=8)
    args = p.parse_args()
    if args.sampled < 2:
        p.error("--sampled must yield at least two coherent hypotheses")
    torch.set_num_threads(1)
    torch.manual_seed(868)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.cache / "train.pt", weights_only=True, map_location="cpu")
    val = torch.load(args.cache / "val.pt", weights_only=True, map_location="cpu")
    max_words = max(max(len(z) for z in train["sequence"]), 24) + 3
    model = Timeline(train["text"].shape[-1], len(train["vocab"]), max_words).to(device)
    model = fit(model, train, device, args.updates)
    args.output.mkdir(parents=True, exist_ok=True)
    for split, data in (("val", val), ("train", train)):
        result = extract(model, data, device, args.sampled if split == "val" else 0)
        torch.save(result, args.output / f"{split}_plans.pt")
        if split == "val":
            audit = evaluate(data, result)
            audit.update(updates=args.updates, hypotheses=args.sampled, vocab=len(train["vocab"]))
            (args.output / "planner.json").write_text(json.dumps(audit, indent=2) + "\n")
            print(audit, flush=True)


if __name__ == "__main__":
    main()
