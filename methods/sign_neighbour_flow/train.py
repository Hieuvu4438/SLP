"""Phase 1 teaches the content on the time line of the reference, phase 2 what is used: the plan's own timing, all passes, a DTW loss in 3D.

`--estimator flow` is the training of `sign_residual_flow`, step by step. The other two estimators see the same clips, plans, prototypes, first
weights, losses and numbers of steps; only the flow is gone: in phase 1 the network corrects the prototypes themselves instead of noisy mixtures.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from slp.utils.seed import set_seed

from .codec import KinemaCheremeCodec, LatentStandardizer
from .data import CORPORA, _collate_cache, _sample_bucket_indices, atomic_save, cosine_warmup
from .geometry import KinemaSMPLX, extract_chereme_state, unpack_chereme_state
from .language import (
    DEFAULT_QWEN_PATH,
    Qwen3TokenizerAdapter,
    make_proprio_feedback_fn,
    sample_smooth_gp_noise,
    sample_staggered_training_times,
)
from .model import ESTIMATORS, SignNetwork, layout, owners
from .objectives import chereme_bound_soft_dtw_divergence, full_orientation_envelope_loss
from .plans import SignBook, evidence_of_names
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


def hold_out(texts: list[str], n: int, rng: np.random.Generator) -> np.ndarray:
    """places of about n clips: every clip of sentences drawn at random, until there are enough"""
    clips: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        clips.setdefault(t, []).append(i)
    out, all_of = [], list(clips.values())
    for k in rng.permutation(len(all_of)):
        if len(out) >= n:
            break
        out += all_of[k]
    return np.array(sorted(out), dtype=int)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=list(CORPORA))
    p.add_argument("name")
    p.add_argument("--plans", type=Path, required=True)
    p.add_argument("--estimator", choices=ESTIMATORS, default="flow")
    p.add_argument("--steps", type=int, default=6, help="passes of `refine`")
    p.add_argument("--aligned", type=int, default=3000, help="steps of phase 1")
    p.add_argument("--rollout", type=int, default=1200, help="steps of phase 2")
    p.add_argument("--passes", type=float, nargs=2, help="length of both phases in passes over the training clips instead of steps, so that one setting fits corpora of all sizes")
    p.add_argument("--watch", type=int, default=0, help="> 0: about so many training clips are left out, with all clips of their sentences, and every phase hands on the averaged weights with the lowest motion loss on them")
    p.add_argument("--watch-every", type=float, default=0.25, help="passes over the training clips between two looks at them")
    p.add_argument("--init", type=Path, default=None, help="V23 checkpoint; default: V23 of the corpus")
    p.add_argument("--batch", type=int, nargs=2, default=(32, 12))
    p.add_argument("--lr", type=float, nargs=2, default=(9e-5, 3e-4), help="transformer, other parts")
    p.add_argument("--aligned-weight", type=float, default=0.3, help="weight of the loss of phase 1 during phase 2")
    p.add_argument("--envelope", type=float, default=0.12)
    p.add_argument("--unseen", type=float, default=0.5, help="share of clips shown the plan of a planner that has not seen the sentence")
    p.add_argument("--phases", type=int, default=6, help="frames of a prototype; 0 = no prototypes")
    p.add_argument("--writes", action="store_true", help="the network writes the prototypes from the names of the signs instead of looking them up")
    p.add_argument("--evidence", type=Path, help="{clip: [z of every sign of its plan]}: the network is told how surely each is really signed")
    p.add_argument("--hide-evidence", type=float, default=0.1, help="in this share of the clips it is not told")
    p.add_argument("--absolute", action="store_true", help="the network is shown the prototypes but draws the motion anew instead of correcting them")
    p.add_argument("--reach", type=int, default=None, help="how a sign is made depends on the signs up to so many places away only, not on the sentence or the rest of the clip; default: on everything")
    p.add_argument("--even", action="store_true", help="flow: one clock for all tokens of a clip, no token is settled before the others")
    p.add_argument("--spread", type=float, default=0.3, help="flow: noise around the prototypes")
    p.add_argument("--jitter", type=float, default=0.0, help="without a flow: noise added to the prototypes that the network sees in training; none at inference, and what it corrects stays clean")
    p.add_argument("--least", type=int, default=5)
    p.add_argument("--memory", type=float, default=20, help="most GPU memory to take, in GB; the card is shared")
    p.add_argument("--long", type=int, nargs=2, default=(45, 30), help="batches with more text + motion tokens than this are recomputed in the backward pass")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    return p


def train_network(a: argparse.Namespace) -> Path:
    """trains as the options say; returns the checkpoint"""
    if not a.phases and (a.absolute or a.writes or a.estimator != "flow"):
        raise ValueError("without prototypes there is only the flow from noise")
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

    if a.passes:
        a.aligned, a.rollout = (round(p * len(train["y"]) / b) for p, b in zip(a.passes, a.batch, strict=True))
        print(f"{a.aligned} + {a.rollout} steps", flush=True)
    f = json.loads(a.plans.read_text())
    own, unseen = [f["train"][n] for n in train["names"]], f["unseen"]
    book = SignBook.of([[g for g, *_ in q] for q in own], tok, a.least)
    net = SignNetwork(len(book), estimator=a.estimator, steps=a.steps, phases=a.phases, writes=a.writes, clarity=bool(a.evidence), even=a.even, reach=a.reach).to(dev)
    net.load_v23(torch.load(a.init or ROOT / f"v23/stage4/{a.corpus}/caf_v23_s4_{a.corpus}.pt", map_location="cpu", weights_only=True)["llm"])
    flow, corrects = a.estimator == "flow", bool(a.phases) and not a.absolute
    uses, sure = None, None
    if a.evidence:
        z = json.loads(a.evidence.read_text())
        sure = [z.get(n) for n in train["names"]]
        for q, v in zip((net.usual, net.signed), evidence_of_names(book, own, sure), strict=True):
            q.copy_(v)
    if a.phases and not a.writes:
        uses = Uses(train["y"], own, book, a.phases)
        net.proto.copy_(uses.mean())
    if corrects:  # it starts at no change
        torch.nn.init.zeros_(net.out_head[-1].weight)
        torch.nn.init.zeros_(net.out_head[-1].bias)
    feel = make_proprio_feedback_fn(codec, scale, fk)
    named = [(n, q) for n, q in net.named_parameters() if q.requires_grad]
    ema = {n: q.detach().clone() for n, q in named}
    opt = torch.optim.AdamW([dict(params=[q for n, q in named if n.startswith("qwen.")], lr=a.lr[0]), dict(params=[q for n, q in named if not n.startswith("qwen.")], lr=a.lr[1])],
                            betas=(0.9, 0.95), weight_decay=0.03, fused=dev.type == "cuda")
    size, rng = np.array([len(v) for v in train["y"]]), np.random.default_rng(a.seed)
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
            atomic_save(dict(net=net.compact_state(), names=book.names, corpus=a.corpus, planned=True, phases=a.phases, writes=a.writes, clarity=bool(a.evidence), even=a.even, reach=a.reach, spread=a.spread, residual=corrects, estimator=a.estimator, steps=a.steps, args={k: str(v) for k, v in vars(a).items()}), path)
            for n, q in named:
                q.copy_(mine[n])

    def plans(ids, swap: float, hide: float, rng: np.random.Generator):
        """tensors of the plans, and which clips keep their own; the evidence of a share `hide` of the clips is not told"""
        q, cut, mine = [], [], []
        for i in ids:
            t = train["texts"][i]
            other = unseen.get(t) if swap and rng.random() < swap else None
            mine.append(not other)
            q.append(other or [g for g, *_ in own[i]])
            cut.append(np.zeros((len(other), 2)) if other else np.array([z[1:] for z in own[i]]).reshape(-1, 2))
        P = book.batch(q, cut, dev)
        if sure:  # the rest before and after and the plans of others have none
            e = torch.full(P["sign"].shape, float("nan"))
            for b, i in enumerate(ids):
                if mine[b] and sure[i] and rng.random() >= hide:
                    e[b, 1 : len(q[b]) + 1] = torch.tensor(sure[i])
            P["evidence"] = e.to(dev)
        return P, torch.tensor(mine, device=dev)

    def losses(ids: list[int], roll: bool, rng: np.random.Generator, watching: bool = False) -> dict[str, torch.Tensor]:
        """watching: clips that are not trained on; in phase 2 they are treated as at inference, with the plan of a planner that has not
        seen the sentence, the time line of the network and all passes"""
        y, s3, tm, half, text, text_mask, lang, units, _ = _collate_cache(train, ids, tok, dev, speed_aug=0.0 if watching else 0.08, rng=rng)
        long = not watching and (tm.shape[1] + text.shape[1] if a.reach is None else 2 * tm.shape[1]) > a.long[roll]
        (net.qwen.gradient_checkpointing_enable if long else net.qwen.gradient_checkpointing_disable)(**(dict(gradient_checkpointing_kwargs={"use_reentrant": False}) if long else {}))
        L = {}
        with torch.autocast(**amp):
            P, mine = plans(ids, (1.0 if watching else a.unseen) if roll else 0.0, 1.0 if watching and roll else a.hide_evidence, rng)
            R = net.read(text, text_mask, lang, *(P[z] for z in ("sign", "pieces", "item")))
            L["units"] = 0.25 * net.duration_field.compute_loss({"total_units": R["units"], "tok_dur": torch.zeros_like(text_mask, dtype=torch.float)}, units, text_mask)
            cut = P["cut"] * units[:, None, None]
            real = (P["item"] & mine[:, None]).float()
            L["length"] = 0.2 * (F.smooth_l1_loss(R["log_len"].float(), (cut[..., 1] - cut[..., 0]).clamp_min(0.25).log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
            anchor = net.anchors(R["state"], cut[..., 0], cut[..., 1], P["item"], tm, P.get("evidence"))
            anchor_roll = src = src_roll = None
            if a.phases:  # the table: never from the clip itself
                proto = uses.without(ids, P["sign"]).to(dev) if uses else net.forms(P["sign"], P["pieces"], P.get("evidence"))
                src = net.source(proto, cut[..., 0], cut[..., 1], P["item"], tm)
                if a.writes:  # what is written is judged by itself; the correction takes it as given
                    need = tm.float() * mine[:, None]
                    L["form"] = (((src - y).square() * part).mean(-1) * need).sum() / need.sum().clamp_min(1)
                    proto, src = proto.detach(), src.detach()
            if roll:  # half of the own plans and all others stand on the time line that the network gives them
                told = mine & (torch.rand(len(ids), device=dev) < (0.0 if watching else 0.5))
                u, v = layout(R["log_len"].detach(), P["item"], tm)
                u, v = torch.where(told[:, None], cut[..., 0], u), torch.where(told[:, None], cut[..., 1], v)
                anchor_roll = net.anchors(R["state"], u, v, P["item"], tm, P.get("evidence"))
                src_roll = net.source(proto, u, v, P["item"], tm) if a.phases else None

            def fresh(s):
                """where the passes start: noise around the prototypes for the flow, the prototypes for the others"""
                if not flow:
                    return s if watching or not a.jitter else s + a.jitter * sample_smooth_gp_noise(y.shape, device=dev, ell=net.gp_ell)
                z = sample_smooth_gp_noise(y.shape, device=dev, ell=net.gp_ell)
                return z if s is None else s + a.spread * z

            w = tm.float()
            if flow:
                t = sample_staggered_training_times(len(ids), tm.shape[1], dev, uniform_only=a.even)
                now = ((1 - t)[..., None] * fresh(src) + t[..., None] * y) * w[..., None]
            else:
                t, now = torch.zeros_like(w), fresh(src) * w[..., None]
            x1 = net.estimate(text, text_mask, lang, now, t, tm, anchor, None, src if corrects else None, owners(cut[..., 0], cut[..., 1], P["item"], tm)[0])
            need = (1 - 0.5 * t) * w * mine[:, None]
            L["aligned"] = (a.aligned_weight if roll else 1.0) * (((x1 - y).square() * part).mean(-1) * need).sum() / need.sum().clamp_min(1)
            if roll:
                many = None if flow or watching else int(rng.integers(1, net.steps + 1))
                z = net.generate(text, text_mask, lang, tm, fresh(src_roll), anchor_roll, feel, src_roll if corrects else None, many, own=owners(u, v, P["item"], tm)[0])
                st, gt = decode_state(codec, scale, fk, z, tm, half), unpack_chereme_state(s3)
                o = chereme_bound_soft_dtw_divergence(st, gt, half, **dtw)
                L["dtw"] = o["soft_dtw"] + 0.25 * o["dynamics"]
                L["envelope"] = a.envelope * full_orientation_envelope_loss(st, gt, half, under_weight=0.22)["total"]
        return L

    def watch(roll: bool) -> dict[str, float]:
        """losses of the averaged weights on the clips left out, always with the same noise and times"""
        out, r, mine = {}, np.random.default_rng(0), {n: q.detach().clone() for n, q in named}
        with torch.no_grad(), torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(0)
            net.eval()
            for n, q in named:
                q.copy_(ema[n])
            for i in range(0, len(aside), a.batch[roll]):
                ids = aside[i : i + a.batch[roll]].tolist()
                for n, v in losses(ids, roll, r, True).items():
                    out[n] = out.get(n, 0.0) + float(v) * len(ids) / len(aside)
            for n, q in named:
                q.copy_(mine[n])
            net.train()
        return out

    @torch.no_grad()
    def take(weights: dict[str, torch.Tensor]) -> None:
        """go on from these weights"""
        for n, q in named:
            ema[n].copy_(weights[n])
            q.copy_(weights[n])
        opt.state.clear()

    kept, aside = np.arange(len(size)), np.array([], dtype=int)
    if a.watch:
        aside = hold_out(train["texts"], a.watch, np.random.default_rng(0))  # the same clips for every seed
        kept, aside = np.setdiff1d(kept, aside), aside[size[aside].argsort(kind="stable")]
        print(f"{len(aside)} clips of {len({train['texts'][i] for i in aside})} sentences are left out and watched", flush=True)
    net.train()
    t0, log, step = time.monotonic(), {}, 0
    for roll, total in enumerate((a.aligned, a.rollout)):
        best, every = None, max(1, round(a.watch_every * len(size) / a.batch[roll]))
        for k in range(total):
            for g, lr in zip(opt.param_groups, a.lr):
                g["lr"] = lr * cosine_warmup(k, 150, total, 0.1)
            L = losses(kept[_sample_bucket_indices(size[kept], a.batch[roll], rng)].tolist(), bool(roll), rng)
            opt.zero_grad(set_to_none=True)
            sum(L.values()).backward()
            torch.nn.utils.clip_grad_norm_([q for _, q in named], 1.0)
            opt.step()
            step += 1
            with torch.no_grad():
                m = min(0.995, step / (step + 19))
                for n, q in named:
                    ema[n].lerp_(q.detach(), 1 - m)
            for n, v in L.items():
                log.setdefault(n, []).append(v.detach())
            if step % 100 == 0 or step == a.aligned + a.rollout:
                memory = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0
                print(f"step {step} " + " ".join(f"{n} {torch.stack(v).float().mean():.4f}" for n, v in log.items()) + f" ({time.monotonic() - t0:.0f} s, {memory:.0f} GB)", flush=True)
                log = {}
            if a.watch and ((k + 1) % every == 0 or k + 1 == total or (roll and not k)):
                seen = watch(bool(roll))
                print(f"watch {step} " + " ".join(f"{n} {v:.4f}" for n, v in seen.items()) + f" ({time.monotonic() - t0:.0f} s)", flush=True)
                now = seen["dtw"] + seen["envelope"] if roll else seen["aligned"]
                if best is None or now < best[0]:
                    best = now, step, {n: q.cpu().clone() for n, q in ema.items()}
        if best and best[1] != step:
            print(f"back to step {best[1]}", flush=True)
            take(best[2])
    save(a.out / a.corpus / f"{a.name}.pt")
    return a.out / a.corpus / f"{a.name}.pt"


if __name__ == "__main__":
    train_network(parser().parse_args())
