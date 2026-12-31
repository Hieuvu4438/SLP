"""Phase 1 teaches the content on the time line of the reference, phase 2 what is used: the plan's own timing, all six steps, a DTW loss in 3D.

This is the training of `sign_residual_flow` with the same clips in the same order, plans, prototypes, first weights, losses, numbers of steps and
passes through the network. What is new: the plan comes in after layer `--enter`, the flow starts from noise, and at layer `--tell` the motion tokens
must say the motion themselves (loss `early`), for every clip and in both phases.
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
from .model import ReadFirstNetwork, layout
from .objectives import chereme_bound_soft_dtw_divergence, full_orientation_envelope_loss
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
    p.add_argument("--enter", type=int, default=16, help="layers that work without the plan; 0 = the plan is there from the start")
    p.add_argument("--tell", type=int, default=16, help="layer after which the motion tokens must say the motion")
    p.add_argument("--early", type=float, default=1.0, help="weight of that loss; 0 = not asked")
    p.add_argument("--aligned", type=int, default=3000, help="steps of phase 1")
    p.add_argument("--rollout", type=int, default=1200, help="steps of phase 2")
    p.add_argument("--init", type=Path, default=None, help="V23 checkpoint; default: V23 of the corpus")
    p.add_argument("--batch", type=int, nargs=2, default=(32, 12))
    p.add_argument("--lr", type=float, nargs=2, default=(9e-5, 3e-4), help="transformer, other parts")
    p.add_argument("--aligned-weight", type=float, default=0.3, help="weight of the loss of phase 1 during phase 2")
    p.add_argument("--envelope", type=float, default=0.12)
    p.add_argument("--unseen", type=float, default=0.5, help="share of clips shown the plan of a planner that has not seen the sentence")
    p.add_argument("--phases", type=int, default=6, help="frames of a prototype")
    p.add_argument("--least", type=int, default=5)
    p.add_argument("--memory", type=float, default=20, help="most GPU memory to take, in GB; the card is shared")
    p.add_argument("--long", type=int, nargs=2, default=(45, 30), help="batches with more text + motion tokens than this are recomputed in the backward pass")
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
    net = ReadFirstNetwork(len(book), phases=a.phases, enter=a.enter, tell=a.tell).to(dev)
    net.load_v23(torch.load(a.init or ROOT / f"v23/stage4/{a.corpus}/caf_v23_s4_{a.corpus}.pt", map_location="cpu", weights_only=True)["llm"])
    uses = Uses(train["y"], own, book, a.phases)
    net.proto.copy_(uses.mean())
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
            atomic_save(dict(net=net.compact_state(), names=book.names, corpus=a.corpus, phases=a.phases, enter=a.enter, tell=a.tell, args={k: str(v) for k, v in vars(a).items()}), path)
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

    def losses(ids: list[int], roll: bool) -> dict[str, torch.Tensor]:
        y, s3, tm, half, text, text_mask, lang, units, _ = _collate_cache(train, ids, tok, dev, speed_aug=0.08, rng=rng)
        shorten(tm.shape[1] + text.shape[1] > a.long[roll])
        L, w = {}, tm.float()
        P, mine = plans(ids, a.unseen if roll else 0.0, rng)
        with torch.autocast(**amp):
            R = net.read(text, text_mask, lang, *(P[z] for z in ("sign", "pieces", "item")))
            L["units"] = 0.25 * net.duration_field.compute_loss({"total_units": R["units"], "tok_dur": torch.zeros_like(text_mask, dtype=torch.float)}, units, text_mask)
            cut = P["cut"] * units[:, None, None]
            real = (P["item"] & mine[:, None]).float()
            L["length"] = 0.2 * (F.smooth_l1_loss(R["log_len"].float(), (cut[..., 1] - cut[..., 0]).clamp_min(0.25).log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
            anchor = net.anchors(R["state"], cut[..., 0], cut[..., 1], P["item"], tm)
            proto = uses.without(ids, P["sign"]).to(dev)  # the table: never from the clip itself
            src = net.source(proto, cut[..., 0], cut[..., 1], P["item"], tm)
            # flow matching: the clean latent from a mixture of noise and the clip
            t = sample_staggered_training_times(len(ids), tm.shape[1], dev)
            now = ((1 - t)[..., None] * noise(y) + t[..., None] * y) * w[..., None]
            early, x1 = net.estimate(text, text_mask, lang, now, t, tm, anchor, src)
            miss = lambda x: ((x - y).square() * part).mean(-1)  # noqa: E731
            weight, need = a.aligned_weight if roll else 1.0, (1 - 0.5 * t) * w
            if a.early:  # the sentence is right for every clip
                L["early"] = a.early * weight * (miss(early) * need).sum() / need.sum().clamp_min(1)
            need = need * mine[:, None]  # the time line of a plan of another planner is not known
            L["plan"] = weight * (miss(x1) * need).sum() / need.sum().clamp_min(1)
            if roll:  # half of the own plans and all others stand on the time line that the network gives them
                own_line = mine & (torch.rand(len(ids), device=dev) < 0.5)
                u, v = layout(R["log_len"].detach(), P["item"], tm)
                u, v = torch.where(own_line[:, None], cut[..., 0], u), torch.where(own_line[:, None], cut[..., 1], v)
                z = net.generate(text, text_mask, lang, tm, noise(y), net.anchors(R["state"], u, v, P["item"], tm), net.source(proto, u, v, P["item"], tm), feel)
                st, gt = decode_state(codec, scale, fk, z, tm, half), unpack_chereme_state(s3)
                o = chereme_bound_soft_dtw_divergence(st, gt, half, **dtw)
                L["dtw"] = o["soft_dtw"] + 0.25 * o["dynamics"]
                L["envelope"] = a.envelope * full_orientation_envelope_loss(st, gt, half, under_weight=0.22)["total"]
        return L

    net.train()
    t0, log, step = time.monotonic(), {}, 0
    for roll, total in enumerate((a.aligned, a.rollout)):
        for k in range(total):
            for g, lr in zip(opt.param_groups, a.lr):
                g["lr"] = lr * cosine_warmup(k, 150, total, 0.1)
            opt.zero_grad(set_to_none=True)
            L = losses(_sample_bucket_indices(size, a.batch[roll], rng), bool(roll))
            sum(L.values()).backward()
            for n, v in L.items():
                log.setdefault(n, []).append(v.detach())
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
    save(a.out / a.corpus / f"{a.name}.pt")
    return a.out / a.corpus / f"{a.name}.pt"


if __name__ == "__main__":
    train_network(parser().parse_args())
