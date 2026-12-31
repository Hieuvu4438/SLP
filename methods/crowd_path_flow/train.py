"""Two teachers. People teach the whole motion of the sentences they signed; a crowd of networks teaches the path of sentences that nobody signed.

Why: a sentence decides where the hands go (what changes slower than about 1 Hz), hardly how they get there. A single recording is one signer's answer, and
after a few passes a network knows the recordings by heart. New sentences cost nothing. Networks that read a sentence in different ways are wrong about its path in
different ways, so what they agree on is better than any of them; what they do not agree on, the fast part, is left to the people.

Every step takes one batch from each. The two losses are those of the reported method (phase 1: the clean latent on the time line of the reference; phase 2: all six
steps on the network's own timing, soft-DTW in 3D); for the crowd both sides go through the low-pass of path.py first. Lengths, borders and amplitude come from people only, with
their full weight.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from slp.utils.seed import set_seed

from .codec import KinemaCheremeCodec, LatentStandardizer
from .data import CORPORA, _collate_cache, _resample_seq_1d, _sample_bucket_indices, atomic_save, cosine_warmup
from .geometry import KinemaSMPLX, extract_chereme_state, unpack_chereme_state
from .language import (
    DEFAULT_QWEN_PATH,
    Qwen3TokenizerAdapter,
    make_proprio_feedback_fn,
    sample_smooth_gp_noise,
    sample_staggered_training_times,
)
from . import pause
from .model import PathNetwork, layout
from .objectives import chereme_bound_soft_dtw_divergence, full_orientation_envelope_loss
from .path import path
from .plans import SignBook
from .prototypes import Uses

ROOT = Path("outputs/chereme_anchor_flow")


def decode_state(codec, scale, fk, y, tok, half):
    """latents -> 3D state of every second frame, as in V23's rollout training"""
    d = codec.decode(scale.inverse(y, tok), tok, fk)
    r, e = d.rot41.float()[:, 0::2], d.expr.float()[:, 0::2]
    b, n = r.shape[:2]
    j, lh, rh = fk.forward_from_rotmats(r.reshape(-1, 41, 3, 3), e.reshape(-1, 10), chunk=2048)
    st = extract_chereme_state(j.view(b, n, 76, 3), lh.view(b, n, 21, 3), rh.view(b, n, 21, 3), face_norm=d.pose_133.float()[:, 0::2, 120:133], frame_mask=half)
    st["act_logits"] = d.act_logits.float()[:, 0::2]
    st["activity"] = st["act_logits"].sigmoid()
    return st


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=list(CORPORA))
    p.add_argument("name")
    p.add_argument("--plans", type=Path, required=True)
    p.add_argument("--crowd", type=Path, default=None, help="sentences without a recording and what a crowd of networks makes of them; none = the reported method")
    p.add_argument("--hz", type=float, default=1.0, help="the crowd teaches what is slower than this")
    p.add_argument("--all-of-it", action="store_true", help="control: the crowd teaches the whole motion")
    p.add_argument("--share", type=float, default=1.0, help="weight of the crowd against that of the people")
    p.add_argument("--aligned", type=int, default=3000, help="steps of phase 1")
    p.add_argument("--rollout", type=int, default=1200, help="steps of phase 2")
    p.add_argument("--init", type=Path, default=None, help="V23 checkpoint; default: V23 of the corpus")
    p.add_argument("--batch", type=int, nargs=2, default=(32, 12))
    p.add_argument("--lr", type=float, nargs=2, default=(9e-5, 3e-4), help="transformer, other parts")
    p.add_argument("--aligned-weight", type=float, default=0.3, help="weight of the loss of phase 1 during phase 2")
    p.add_argument("--envelope", type=float, default=0.12)
    p.add_argument("--unseen", type=float, default=0.5, help="share of clips shown the plan of a planner that has not seen the sentence")
    p.add_argument("--phases", type=int, default=6, help="frames of a prototype")
    p.add_argument("--spread", type=float, default=0.3, help="noise around the prototypes")
    p.add_argument("--least", type=int, default=5)
    p.add_argument("--memory", type=float, default=20, help="most GPU memory to take, in GB; the card is shared")
    p.add_argument("--long", type=int, nargs=2, default=(45, 30), help="batches with more text + motion tokens than this are recomputed in the backward pass")
    p.add_argument("--every", type=int, default=500, help="steps between two states on disk, from which --resume goes on; the last one is deleted at the end")
    p.add_argument("--resume", type=Path, default=None, help="state of an interrupted training with the same options")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    return p


def train_network(a: argparse.Namespace) -> Path:
    """trains as the options say; returns the checkpoint"""
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(a.seed, True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.memory * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    train = torch.load(ROOT / f"v20/cache_caget/{a.corpus}/train.pt", map_location="cpu", weights_only=True)
    store = torch.load(ROOT / "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
    fk = KinemaSMPLX().to(dev).eval()
    codec = KinemaCheremeCodec(**store["codec_cfg"]).to(dev).eval().requires_grad_(False)
    codec.load_state_dict(store["codec"])
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(store["standardizer"])
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    f = json.loads(a.plans.read_text())
    own, unseen = [f["train"][n] for n in train["names"]], f["unseen"]
    book = SignBook.of([[g for g, *_ in q] for q in own], tok, a.least)
    net = PathNetwork(len(book), phases=a.phases).to(dev)
    net.load_v23(torch.load(a.init or ROOT / f"v23/stage4/{a.corpus}/caf_v23_s4_{a.corpus}.pt", map_location="cpu", weights_only=True)["llm"])
    uses = Uses(train["y"], own, book, a.phases)
    net.proto.copy_(uses.mean())
    feel = make_proprio_feedback_fn(codec, scale, fk)
    named = [(n, q) for n, q in net.named_parameters() if q.requires_grad]
    ema = {n: q.detach().clone() for n, q in named}
    opt = torch.optim.AdamW([dict(params=[q for n, q in named if n.startswith("qwen.")], lr=a.lr[0]), dict(params=[q for n, q in named if not n.startswith("qwen.")], lr=a.lr[1])],
                            betas=(0.9, 0.95), weight_decay=0.03, fused=dev.type == "cuda")
    size, rng = np.array([len(v) for v in train["y"]]), np.random.default_rng(a.seed)
    crowd, sizes = None, {"people": size}
    if a.crowd:
        crowd = torch.load(a.crowd, map_location="cpu", weights_only=True)
        if crowd["corpus"] != a.corpus:
            raise ValueError(f"{a.crowd} belongs to {crowd['corpus']}")
        sizes["crowd"] = np.array([len(v) for v in crowd["y"]])
        print(f"{len(crowd['texts'])} sentences signed by nobody, told by {crowd['crowd']}", flush=True)
    d = codec.latent_dims
    part = torch.tensor([1.0] * d[0] + [1.5] * d[1] + [1.35] * d[2] + [1.35] * d[3], device=dev)
    part = part / part.mean()
    ref = 56.0 if a.corpus == "phoenix" else 60.0
    dtw = dict(gamma=0.06, band=18, hold_boost=0.45, part_aux_weight=0.55, body_aux_share=0.66, finger_aux_share=0.16, body_coupled_boost=1.65, idle_arm_weight=0.45, exact_dtw_weight=0.55, length_scale_ref=ref)
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def save(path: Path) -> None:
        mine = {n: q.detach().clone() for n, q in named}
        with torch.no_grad():
            for n, q in named:
                q.copy_(ema[n])
            atomic_save(dict(net=net.compact_state(), names=book.names, corpus=a.corpus, phases=a.phases, spread=a.spread, args={k: str(v) for k, v in vars(a).items()}), path)
            for n, q in named:
                q.copy_(mine[n])

    def plans(ids, swap: float, rng: np.random.Generator):
        """tensors of the plans, and which clips keep their own"""
        q, cut, mine = [], [], []
        for i in ids:
            t = train["texts"][i]
            other = unseen.get(t) if swap and rng.random() < swap else None
            mine.append(not other)
            q.append(other or [g for g, *_ in own[i]])
            cut.append(np.zeros((len(other), 2)) if other else np.array([z[1:] for z in own[i]]).reshape(-1, 2))
        return book.batch(q, cut, dev), torch.tensor(mine, device=dev)

    def shorten(on: bool) -> None:
        (net.qwen.gradient_checkpointing_enable if on else net.qwen.gradient_checkpointing_disable)(**(dict(gradient_checkpointing_kwargs={"use_reentrant": False}) if on else {}))

    def noise(like):
        return sample_smooth_gp_noise(like.shape, device=dev, ell=net.gp_ell)

    def material(who: str, ids: list[int], swap: float, rng: np.random.Generator):
        """latents, their mask, text, language, length, plans with borders in tokens, prototypes; a clip never helps to make its own prototypes"""
        if who == "people":
            y, s3, tm, half, text, text_mask, lang, units, _ = _collate_cache(train, ids, tok, dev, speed_aug=0.08, rng=rng)
            P, mine = plans(ids, swap, rng)
            return y, (s3, half), tm, text, text_mask, lang, units, P, mine, uses.without(ids, P["sign"]).to(dev)
        y = [crowd["y"][i].float() for i in ids]
        y = [_resample_seq_1d(v, max(10, min(100, round(len(v) * rng.uniform(0.92, 1.08))))) for v in y]
        units = torch.tensor([len(v) for v in y], device=dev)
        tm = torch.arange(int(units.max()), device=dev)[None] < units[:, None]
        text, text_mask = tok.encode_batch([crowd["texts"][i] for i in ids], device=dev)
        P = book.batch([[g for g, *_ in crowd["plans"][i]] for i in ids], [np.array([z[1:] for z in crowd["plans"][i]]).reshape(-1, 2) for i in ids], dev)
        lang = torch.full((len(ids),), CORPORA[a.corpus][1], dtype=torch.long, device=dev)
        half = tm.repeat_interleave(2, 1)
        return pad_sequence(y, batch_first=True).to(dev), (None, half), tm, text, text_mask, lang, units, P, torch.ones(len(ids), dtype=torch.bool, device=dev), net.proto[P["sign"]]

    def losses(who: str, ids: list[int], roll: bool, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        """people teach lengths, borders and the whole motion; the crowd teaches the path only, with the same two losses, taken after the low-pass"""
        y, (s3, half), tm, text, text_mask, lang, units, P, mine, proto = material(who, ids, a.unseen if roll else 0.0, rng)
        shorten(tm.shape[1] + text.shape[1] > a.long[roll])
        L, w = {}, tm.float()
        only = (lambda x: x) if who == "people" or a.all_of_it else (lambda x: path(x, tm, a.hz))
        with torch.autocast(**amp):
            R = net.read(text, text_mask, lang, *(P[z] for z in ("sign", "pieces", "item")))
            cut = P["cut"] * units[:, None, None]
            if who == "people":
                L["units"] = 0.25 * net.duration_field.compute_loss({"total_units": R["units"], "tok_dur": torch.zeros_like(text_mask, dtype=torch.float)}, units, text_mask)
                real = (P["item"] & mine[:, None]).float()
                L["length"] = 0.2 * (F.smooth_l1_loss(R["log_len"].float(), (cut[..., 1] - cut[..., 0]).clamp_min(0.25).log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
            anchor = net.anchors(R["state"], cut[..., 0], cut[..., 1], P["item"], tm)
            src = net.source(proto, cut[..., 0], cut[..., 1], P["item"], tm)
            if roll:  # half of the own plans and all others stand on the time line that the network gives them
                told = mine & (torch.rand(len(ids), device=dev) < 0.5)
                u, v = layout(R["log_len"].detach(), P["item"], tm)
                u, v = torch.where(told[:, None], cut[..., 0], u), torch.where(told[:, None], cut[..., 1], v)
                anchor_roll, src_roll = net.anchors(R["state"], u, v, P["item"], tm), net.source(proto, u, v, P["item"], tm)
            t = sample_staggered_training_times(len(ids), tm.shape[1], dev)
            now = ((1 - t)[..., None] * (src + a.spread * noise(y)) + t[..., None] * y) * w[..., None]
            x1 = net.estimate(text, text_mask, lang, now, t, tm, anchor, None, src)
            need = (1 - 0.5 * t) * w * mine[:, None]
            L["match"] = (a.aligned_weight if roll else 1.0) * ((only(x1 - y).square() * part).mean(-1) * need).sum() / need.sum().clamp_min(1)
            if roll:
                z = only(net.generate(text, text_mask, lang, tm, src_roll + a.spread * noise(y), anchor_roll, feel, src_roll))
                st = decode_state(codec, scale, fk, z, tm, half)
                if who == "people":
                    gt = unpack_chereme_state(s3)
                else:
                    with torch.no_grad():
                        gt = decode_state(codec, scale, fk, only(y), tm, half)
                o = chereme_bound_soft_dtw_divergence(st, gt, half, **dtw)
                L["dtw"] = o["soft_dtw"] + 0.25 * o["dynamics"]
                if who == "people":
                    L["envelope"] = a.envelope * full_orientation_envelope_loss(st, gt, half, under_weight=0.22)["total"]
        return L

    order = {who: rng if who == "people" else np.random.default_rng([a.seed, 1]) for who in sizes}  # people come in the order of the reported method
    share = {who: 1.0 if who == "people" else a.share for who in sizes}
    net.train()
    t0, log, step, rest = time.monotonic(), {}, 0, a.out / a.corpus / f"{a.name}.rest.pt"
    done = pause.resume(a.resume, named, ema, opt, order) if a.resume else 0
    for roll, total in enumerate((a.aligned, a.rollout)):
        for k in range(total):
            if step < done:
                step += 1
                continue
            for g, lr in zip(opt.param_groups, a.lr):
                g["lr"] = lr * cosine_warmup(k, 150, total, 0.1)
            opt.zero_grad(set_to_none=True)
            for who in sizes:
                L = losses(who, _sample_bucket_indices(sizes[who], a.batch[roll], order[who]), bool(roll), order[who])
                w = share[who] / sum(share.values())  # the teachers share the losses on the motion; those that only people have keep the weight of the reported method
                sum(v * (w if n in ("match", "dtw") else 1.0) for n, v in L.items()).backward()
                for n, v in L.items():
                    log.setdefault(f"{who} {n}", []).append(v.detach())
            torch.nn.utils.clip_grad_norm_([q for _, q in named], 1.0)
            opt.step()
            step += 1
            with torch.no_grad():
                m = min(0.995, step / (step + 19))
                for n, q in named:
                    ema[n].lerp_(q.detach(), 1 - m)
            if step % 100 == 0 or step == a.aligned + a.rollout:
                memory = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0
                print(f"step {step} " + " ".join(f"{n} {torch.stack(v).float().mean():.4f}" for n, v in log.items()) + f" ({time.monotonic() - t0:.0f} s, {memory:.0f} GB)", flush=True)
                log = {}
            if a.every and step % a.every == 0:
                pause.store(rest, step, named, ema, opt, order)
    save(a.out / a.corpus / f"{a.name}.pt")
    rest.unlink(missing_ok=True)
    return a.out / a.corpus / f"{a.name}.pt"


if __name__ == "__main__":
    train_network(parser().parse_args())
