"""Train the sign-anchored flow from the weights of V23: aligned flow matching first, then the six-step rollout.

Once every token knows its sign, prediction and reference stand on one time line, and plain flow matching can teach the
content. The rollout phase then trains what is used: the plan's own timing, six steps, the 3D feedback, and V23's DTW loss.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from slp.utils.seed import set_seed

from .cascade import ORDER, TOGETHER, CascadeFlow, DraftFlow, spread_times
from .codec import KinemaCheremeCodec, LatentStandardizer
from .critic import Critic, with_objection
from .data import CORPORA, _collate_cache, _sample_bucket_indices, atomic_save, cosine_warmup
from .geometry import KinemaSMPLX, extract_chereme_state, unpack_chereme_state
from .language import (
    DEFAULT_QWEN_PATH,
    Qwen3TokenizerAdapter,
    make_proprio_feedback_fn,
    sample_smooth_gp_noise,
    sample_staggered_training_times,
)
from .losses import another, chain_loss, chance, count_loss, direct_loss, protocol_loss, size_loss
from .model import SignAnchorFlow, layout, loosen, sign_levels
from .objectives import chereme_bound_soft_dtw_divergence, full_orientation_envelope_loss
from .plans import GAP, SignBook, evidence_of_names, signers
from .prototypes import Uses, bridge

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


def training_times(level: torch.Tensor, still: float = 0.4) -> torch.Tensor:
    """V23's mixture for given levels [B,M]: 40 % of the clips (`still`) at 0, 20 % with early tokens ahead, the others at one time"""
    b, dev = len(level), level.device
    even = torch.rand((b, 1), device=dev) * 0.96
    ahead = torch.rand((b, 1), device=dev) * 0.88 * torch.tensor([1.0, 0.75, 0.58], device=dev)[level]
    mode = torch.rand((b, 1), device=dev)
    return torch.where(mode < still, 0.0, torch.where(mode < 0.8, even, ahead))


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


def judged(seen: dict[str, float], roll: bool) -> float:
    """what decides which weights are the best, from the losses on the clips left out: only what the motion costs, since the losses of
    the clip length and of the lengths of the signs would outvote it by their noise; in the rollout phase only the shown motion"""
    aside = ("error", "caught", "units", "length") + (("form", "draft", "flow") if roll else ())
    return sum(v for n, v in seen.items() if n not in aside)


class Cuts:
    """The length of a phase, found on the clips left out: when `patience` steps in a row brought nothing better, the best weights come
    back and the learning rate falls to a third; when that has happened `cuts` times and still nothing is better, the phase ends. One
    rule for corpora of all sizes: a small one is learned by heart after a few passes, a large one still gains after five"""

    def __init__(self, patience: int, cuts: int):
        self.patience, self.cuts = patience, cuts
        self.best, self.at, self.since, self.cut = float("inf"), 0, 0, 0

    def rate(self, step: int, warm: int = 150) -> float:
        """factor on the learning rate of this step, counted from 0; it also rises slowly after a cut, when the optimizer starts anew"""
        return min(1.0, (step + 1 - self.since) / (warm // 3 if self.cut else warm)) * 3.0**-self.cut

    def look(self, steps: int, loss: float) -> str:
        """after so many steps: better | on | back = take the best weights and go on more slowly | end"""
        if loss < self.best:
            self.best, self.at = loss, steps
            return "better"
        if steps - max(self.at, self.since) < self.patience:
            return "on"
        if self.cut == self.cuts:
            return "end"
        self.cut, self.since = self.cut + 1, steps
        return "back"


def hide_words(mask: torch.Tensor, share: float) -> tuple[torch.Tensor, torch.Tensor]:
    """mask [B,T] of the words of every sentence -> the same with holes, and which sentences are still whole. A share of the clips
    loses a part of its sentence, any part from nothing to all but one word: a sentence cannot be learned by heart by its words"""
    cut = torch.rand(len(mask), 1, device=mask.device) * (torch.rand(len(mask), 1, device=mask.device) < share)
    luck = torch.rand(mask.shape, device=mask.device) * mask
    keep = mask & ((luck >= cut) | (luck == luck.amax(1, keepdim=True)))
    return keep, (keep == mask).all(1)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=[*CORPORA, "all"], help="all = one network for all corpora; {corpus} in a path of plans or evidence then stands for each of them")
    p.add_argument("name")
    p.add_argument("--plans", type=Path, help="file of plans; without it the network has no anchors (control)")
    p.add_argument("--aligned", type=int, default=3000, help="steps of aligned flow matching")
    p.add_argument("--rollout", type=int, default=1200, help="steps of rollout training")
    p.add_argument("--passes", type=float, nargs=2, help="length of both phases in passes over the training clips instead of steps, so that one setting fits corpora of all sizes")
    p.add_argument("--init", default=None, help="V23 checkpoint; default: V23 of the corpus; none = only the language model is pretrained")
    p.add_argument("--start", type=Path, default=None, help="checkpoint of this module to go on from; one of all corpora may go on with a single one")
    p.add_argument("--batch", type=int, nargs=2, default=(32, 12))
    p.add_argument("--lr", type=float, nargs=2, default=(9e-5, 3e-4), help="transformer, other parts")
    p.add_argument("--loose", type=float, default=0.0, help="dropout inside the language model, which has none of its own")
    p.add_argument("--hide-words", type=float, default=0.0, help="share of the clips that lose a random part of their sentence while they are learned; their plan stays whole")
    p.add_argument("--flow", type=float, default=0.3, help="weight of flow matching in the rollout phase")
    p.add_argument("--envelope", type=float, default=0.12)
    p.add_argument("--loss", choices=("v23", "protocol", "shape", "chain"), default="v23", help="rollout phase: V23's coupled soft-DTW, dynamics and envelope losses; only the DTW-JPE of the benchmark; the same with a second look at every hand, both palms turned alike; or arms, palm directions and finger shapes on one path, each in units of the distance between two sentences")
    p.add_argument("--contrast", type=float, default=0.0, help="not with --loss v23: this share of the same error to the clip of another sentence of the batch is taken off (0 to 1)")
    p.add_argument("--size", type=float, default=0.0, help="not with --loss v23: weight of the squared log ratio of how large the movements of a clip are and should be")
    p.add_argument("--size-lags", type=int, nargs="*", default=(), help="--size: look at the size of the movements at these time scales too, in frames (even numbers), not only over the whole clip")
    p.add_argument("--critic", type=float, default=0.0, help="> 0: in the rollout phase a small network learns to tell the generated motion from real motion, without the sentence, and what it holds against it pushes this many times as hard as the error")
    p.add_argument("--critic-alone", type=int, default=100, help="--critic: first steps, in which it only learns")
    p.add_argument("--speed", type=float, default=0.08, help="training clips are made up to this much faster or slower by interpolating their latents, which also blurs them (docs/03, 3.12); 0 = as they are")
    p.add_argument("--clip-length", choices=("v23", "poisson"), default="v23", help="how the clip length is learned: V23's loss with five constants, or the Poisson likelihood of the number of tokens; its best answer is the mean, so all clips together come out as long as real ones")
    p.add_argument("--unseen", type=float, default=0.5, help="share of clips shown the plan of a planner that has not seen the sentence")
    p.add_argument("--direct", type=float, default=0.0, help="weight of the frame by frame loss; it replaces the DTW loss where a clip stands on its own time line")
    p.add_argument("--signers", action="store_true", help="tell the network who signs a training clip; at inference nobody does")
    p.add_argument("--sign-levels", action="store_true", help="the middle of every sign settles first, not every fourth token")
    p.add_argument("--phases", type=int, default=0, help="> 0: the flow starts from the prototype of every sign, this many phases long")
    p.add_argument("--writes", action="store_true", help="the network writes the prototypes from the names of the signs, by least squares; there is no table of means")
    p.add_argument("--forms-first", type=int, default=0, help="--writes: so many steps before the first phase in which only the part that writes the forms learns; they are a small least-squares problem and take more steps than the language model can before it knows the clips by heart")
    p.add_argument("--beside", type=int, default=0, help="--writes: so many neighbours on either side of a sign shape its form")
    p.add_argument("--evidence", type=Path, help="{clip: [z of every item of its plan]}; sure uses of a sign make its prototype")
    p.add_argument("--tell-evidence", type=float, default=0.0, help="> 0: the network is told the evidence of every sign, hidden in this share of the clips")
    p.add_argument("--spread", type=float, default=0.3, help="noise around the prototypes")
    p.add_argument("--feel-prototype", action="store_true", help="show the first step the 3D body of the prototypes")
    p.add_argument("--residual", action="store_true", help="the network changes the prototypes instead of drawing anew; it starts at no change")
    p.add_argument("--cascade", choices=("chain", "together", "draft"), help="one pass of the language model, then a flow over four articulator streams; chain = body, wrists, hands settle in this order; draft = no flow: the network only estimates, and transport.py carries the estimate to real motion")
    p.add_argument("--true-time", type=float, default=0.5, help="rollout phase: share of the clips with their own plan whose signs stand where the reference has them; the others stand where the network puts them")
    p.add_argument("--split", action="store_true", help="cascade: the DTW loss teaches the draft only, the flow learns by matching only and does not see the language model")
    p.add_argument("--draft-dtw", type=float, default=0.0, help="cascade: weight of the DTW and envelope losses on the draft, besides those on the result")
    p.add_argument("--hide-signer", type=float, default=0.3)
    p.add_argument("--least", type=int, default=5)
    p.add_argument("--memory", type=float, default=20, help="most GPU memory to take, in GB; the card is shared")
    p.add_argument("--long", type=int, nargs=2, default=(45, 30), help="batches with more text + motion tokens than this are recomputed in the backward pass")
    p.add_argument("--save-aligned", action="store_true")
    p.add_argument("--watch", type=int, default=0, help="> 0: about so many training clips are left out with all clips of their sentences, and the losses on them are printed: they show when a phase has become too long")
    p.add_argument("--watch-every", type=float, default=250, help="steps between two looks at the clips left out; below 1: this share of a pass over the training clips, so that one setting fits corpora of all sizes")
    p.add_argument("--keep-best", action="store_true", help="--watch: every phase hands on the averaged weights with the lowest loss on the clips left out, so a phase may be too long for a corpus but not harm it; not the phase with a critic, whose aim is not the lowest error: it hands on its last weights")
    p.add_argument("--patience", type=int, default=0, help="--keep-best: a phase ends when so many looks in a row at the clips left out were no better")
    p.add_argument("--cuts", type=int, default=0, help="--keep-best: > 0: no fixed length and no fixed fall of the learning rate; when a whole pass over the training clips brought nothing better on the clips left out, the best weights come back and the rate falls to a third, so many times. --passes is then the most that a phase may take")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("outputs/caf_improve/ckpt"))
    return p


def train_network(a: argparse.Namespace) -> Path:
    """trains as the options say; returns the checkpoint"""
    if a.cascade and a.phases and not a.residual:
        raise SystemExit("--cascade: the forms of the signs are what the draft corrects (--residual)")
    if a.keep_best and not a.watch or a.patience and not a.keep_best:
        raise SystemExit("--keep-best needs clips to --watch, --patience needs --keep-best")
    if a.cuts and (not a.keep_best or a.patience or a.critic):
        raise SystemExit("--cuts needs --keep-best, and takes the place of --patience; a critic has no loss to be judged by")
    if any(k < 2 or k % 2 for k in a.size_lags) or a.size_lags and not a.size:
        raise SystemExit("--size-lags: even numbers of frames, and only with --size")
    if a.hide_words and a.clip_length != "poisson":
        raise SystemExit("--hide-words: the clip length is learned from whole sentences only, which V23's loss cannot do (--clip-length poisson)")
    if a.cascade == "draft" and (a.split or a.draft_dtw):
        raise SystemExit("--split and --draft-dtw belong to a cascade with a flow")
    if a.critic and (a.loss == "v23" or a.direct or a.split or a.draft_dtw):
        raise SystemExit("--critic: with --loss protocol, shape or chain on the result")
    if (a.contrast or a.size) and a.loss == "v23":
        raise SystemExit("--contrast and --size belong to --loss protocol or chain")
    if a.forms_first and not a.writes:
        raise SystemExit("--forms-first: a network that writes the forms (--writes)")
    if a.writes and a.evidence and not a.tell_evidence:
        raise SystemExit("--writes: evidence does not weigh the uses, it is told to the network (--tell-evidence)")
    corpora = list(CORPORA) if a.corpus == "all" else [a.corpus]
    if len(corpora) > 1 and (a.signers or not (a.start or a.init)):
        raise SystemExit("all corpora: name where to begin (--init or --start); signers are not told")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(a.seed, True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.memory * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    parts = [torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True) for c in corpora]
    train = {k: [v for q in parts for v in q[k]] for k in ("y", "state3d", "texts", "names", "lang")}
    home = {CORPORA[c][1]: np.flatnonzero(np.array(train["lang"]) == CORPORA[c][1]) for c in corpora}  # clips of every corpus
    stored = lambda path: [json.loads(Path(str(path).format(corpus=c)).read_text()) for c in corpora]
    first = torch.load(a.start, map_location="cpu", weights_only=True) if a.start else {}
    del parts
    store = torch.load(ROOT / "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
    fk = KinemaSMPLX().to(dev).eval()
    codec = KinemaCheremeCodec(**store["codec_cfg"]).to(dev).eval().requires_grad_(False)
    codec.load_state_dict(store["codec"])
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(store["standardizer"])
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    a.watch_every = max(1, round(a.watch_every * (len(train["y"]) / a.batch[0] if a.watch_every < 1 else 1)))
    if a.passes:
        a.aligned, a.rollout = (round(p * len(train["y"]) / b) for p, b in zip(a.passes, a.batch, strict=True))
        print(f"{a.aligned} + {a.rollout} steps", flush=True)
    own, unseen, book = None, {}, SignBook([], tok)
    if a.plans:
        f = stored(a.plans)
        signed = {n: q for p in f for n, q in p["train"].items()}
        own, unseen = [signed[n] for n in train["names"]], {t: q for p in f for t, q in p["unseen"].items()}
        book = SignBook(first["names"], tok) if first else SignBook.of([[g for g, *_ in q] for q in own], tok, a.least)
    people, who = [], None
    if a.signers:
        who = signers(a.corpus, train["names"], yaml.safe_load(Path(CORPORA[a.corpus][0]).read_text())["data"]["root"])
        people = sorted(set(who))
        print(f"{len(people)} signers", flush=True)
    order = dict(chain=ORDER, together=TOGETHER).get(a.cascade)
    knows = dict(signers=len(people), phases=a.phases, surety=a.tell_evidence > 0, writes=a.writes, beside=a.beside, tongues=first.get("tongues", len(CORPORA) if len(corpora) > 1 else 0))
    net = (CascadeFlow(len(book), order=order, spread=a.spread, blind=a.split, **knows) if order else (DraftFlow if a.cascade else SignAnchorFlow)(len(book), **knows)).to(dev)
    print(f"{sum(q.numel() for n, q in net.named_parameters() if not n.startswith('qwen.')) / 1e6:.0f} M parameters beside the language model", flush=True)
    if a.start:
        net.load_state_dict(first.pop("net"), strict=False)
    elif a.init != "none":
        net.load_v23(torch.load(a.init or ROOT / f"v23/stage4/{a.corpus}/caf_v23_s4_{a.corpus}.pt", map_location="cpu", weights_only=True)["llm"])
    uses, z = None, {n: q for p in stored(a.evidence) for n, q in p.items()} if a.evidence else {}
    sure = [z.get(n) for n in train["names"]]
    if a.tell_evidence:
        for q, v in zip((net.usual, net.signed), evidence_of_names(book, own, sure), strict=True):
            q.copy_(v)
    if a.phases and not a.writes:
        uses = Uses(train["y"], own, book, a.phases, [e or [1.0] * len(q) for e, q in zip(sure, own, strict=True)] if z else None)
        net.proto.copy_(uses.mean())
    if a.residual and not a.start:
        torch.nn.init.zeros_(net.out_head[-1].weight)
        torch.nn.init.zeros_(net.out_head[-1].bias)
    if a.loose:
        loosen(net.qwen, a.loose)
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
    if a.loss == "chain" or a.size:
        each = [chance([train["state3d"][i] for i in ids], [train["texts"][i] for i in ids], unpack_chereme_state, np.random.default_rng(0)) for ids in home.values()]
        apart = {k: float(np.mean([u[k] for u in each])) for k in each[0]}  # nearly the same in all corpora
        print("two sentences are apart by " + ", ".join(f"{k} {v:.4f}" for k, v in apart.items()), flush=True)
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    critic, notes = None, {}

    @contextmanager
    def averaged():
        """the network with the running mean of its weights"""
        mine = {n: q.detach().clone() for n, q in named}
        with torch.no_grad():
            for n, q in named:
                q.copy_(ema[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, q in named:
                    q.copy_(mine[n])

    def save(path: Path) -> None:
        with averaged():
            atomic_save(dict(net=net.compact_state(), names=book.names, signers=people, share=[who.count(q) for q in people] if who else [], corpus=a.corpus, planned=own is not None, sign_levels=a.sign_levels, phases=a.phases, writes=a.writes, beside=a.beside, spread=a.spread, feel_prototype=a.feel_prototype, residual=a.residual, surety=a.tell_evidence > 0, tongues=knows["tongues"], cascade=list(order) if order else a.cascade or [], blind=a.split, args={k: str(v) for k, v in vars(a).items()}), path)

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
        if a.tell_evidence:  # the rest before and after, the ways between two signs and the plans of others have none
            P["evidence"] = torch.full(P["sign"].shape, float("nan"))
            for b, i in enumerate(ids):
                if mine[b] and sure[i] and rng.random() >= hide:
                    P["evidence"][b, 1 : len(q[b]) + 1] = torch.tensor([float("nan") if g == GAP else v for g, v in zip(q[b], sure[i], strict=True)])
            P["evidence"] = P["evidence"].to(dev)
        return P, torch.tensor(mine, device=dev)

    def written(P: dict, lang: torch.Tensor, start: torch.Tensor, end: torch.Tensor, tm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """the forms of the planned signs, and these laid out in time"""
        form = bridge(net.prototypes(P["sign"], P["pieces"], P.get("evidence"), lang, start, end, P["item"]), P["sign"], book.index.get(GAP))
        return form, net.source(form, start, end, P["item"], tm)

    def learn_forms(steps: int, rng: np.random.Generator) -> None:
        """only the part that writes the forms of the signs, against the clips on their true time lines"""
        mine = {n: q for n, q in named if n.split(".")[0] in ("signs", "tongue", "form", "form_sure", "form_in", "form_place")}
        pen, before, seen = torch.optim.AdamW(mine.values(), 1e-3, betas=(0.9, 0.95), weight_decay=0.03), time.monotonic(), []
        for k in range(steps):
            pen.param_groups[0]["lr"] = 1e-3 * cosine_warmup(k, 150, steps, 0.05)
            ids = kept[_sample_bucket_indices(size[kept], 64, rng)].tolist()
            y, _, tm, _, _, _, lang, units, _ = _collate_cache(train, ids, tok, dev, speed_aug=0.0, rng=rng)
            P, _ = plans(ids, 0.0, a.tell_evidence, rng)
            cut = P["cut"] * units[:, None, None]
            loss = (((written(P, lang, cut[..., 0], cut[..., 1], tm)[1] - y).square() * part).mean(-1) * tm).sum() / tm.sum()
            pen.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mine.values(), 1.0)
            pen.step()
            seen.append(loss.detach())
            with torch.no_grad():
                for n, q in mine.items():
                    ema[n].lerp_(q.detach(), 1 - min(0.998, (k + 1) / (k + 11)))
            if (k + 1) % 1000 == 0 or k + 1 == steps:
                print(f"forms {k + 1} {torch.stack(seen).mean():.4f} ({time.monotonic() - before:.0f} s)", flush=True)
                seen = []
        with torch.no_grad():
            for n, q in mine.items():
                q.copy_(ema[n])

    def losses(ids: list[int], roll: bool, rng: np.random.Generator, watching: bool = False) -> dict[str, torch.Tensor]:
        """what a batch of clips costs in the first phase or in the rollout phase.
        watching: clips that are not trained on. In the rollout phase they are treated as at inference: the plan of a planner
        that has not seen the sentence, no evidence, the time line of the network"""
        test = watching and roll
        y, s3, tm, half, text, text_mask, lang, units, _ = _collate_cache(train, ids, tok, dev, speed_aug=0.0 if watching or roll and critic else a.speed, rng=rng)
        text_mask, whole = hide_words(text_mask.bool(), a.hide_words) if a.hide_words and not watching else (text_mask, None)
        long = tm.shape[1] + text.shape[1] > a.long[roll]
        (net.qwen.gradient_checkpointing_enable if long else net.qwen.gradient_checkpointing_disable)(**(dict(gradient_checkpointing_kwargs={"use_reentrant": False}) if long else {}))
        L = {}
        with torch.autocast(**amp):
            P, mine = plans(ids, (1.0 if test else a.unseen) if roll else 0.0, 1.0 if test else a.tell_evidence, rng) if own else ({}, torch.ones(len(ids), dtype=torch.bool, device=dev))
            by = who and torch.tensor([0 if rng.random() < a.hide_signer else people.index(who[i]) + 1 for i in ids], device=dev)
            R = net.read(text, text_mask, lang, *(P[z] for z in ("sign", "pieces", "item") if own), who=by)
            L["units"] = 0.25 * (count_loss(R["units"], units, whole) if a.clip_length == "poisson" else net.duration_field.compute_loss({"total_units": R["units"], "tok_dur": torch.zeros_like(text_mask, dtype=torch.float)}, units, text_mask))
            anchor = anchor_roll = level = level_roll = src = src_roll = seen = seen_roll = None
            if own:
                cut = P["cut"] * units[:, None, None]
                real = (P["item"] & mine[:, None]).float()
                L["length"] = 0.2 * (F.smooth_l1_loss(R["log_len"].float(), (cut[..., 1] - cut[..., 0]).clamp_min(0.25).log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
                anchor = net.anchors(R["state"], cut[..., 0], cut[..., 1], P["item"], tm, P.get("evidence"))
                if a.sign_levels:
                    level = sign_levels(cut[..., 0], cut[..., 1], P["item"], tm)
                if a.phases:  # the table: never from the clip itself
                    if uses:
                        proto = bridge(uses.without(ids, P["sign"]).to(dev), P["sign"], book.index.get(GAP))
                        src = net.source(proto, cut[..., 0], cut[..., 1], P["item"], tm)
                    else:
                        proto, src = written(P, lang, cut[..., 0], cut[..., 1], tm)
                    if a.writes:  # what is written is judged by itself; the flow takes it as given
                        need = tm.float() * mine[:, None]
                        L["form"] = (((src - y).square() * part).mean(-1) * need).sum() / need.sum().clamp_min(1)
                        proto, src = proto.detach(), src.detach()
                    seen = feel(src, tm) if a.feel_prototype else None
                if roll:  # half of the own plans and all others stand on the time line that the network gives them
                    told = mine & (torch.rand(len(ids), device=dev) < (0.0 if test else a.true_time))
                    u, v = layout(R["log_len"].detach(), P["item"], tm)
                    u, v = torch.where(told[:, None], cut[..., 0], u), torch.where(told[:, None], cut[..., 1], v)
                    anchor_roll = net.anchors(R["state"], u, v, P["item"], tm, P.get("evidence"))
                    level_roll = sign_levels(u, v, P["item"], tm) if a.sign_levels else None
                    if a.beside:  # the forms of that time line
                        proto = written(P, lang, u, v, tm)[0].detach()
                    src_roll = net.source(proto, u, v, P["item"], tm) if a.phases else None
                    seen_roll = feel(src_roll, tm) if a.feel_prototype else None
            w = tm.float()
            fresh = lambda s: sample_smooth_gp_noise(y.shape, device=dev, ell=net.gp_ell) if s is None else s + a.spread * sample_smooth_gp_noise(y.shape, device=dev, ell=net.gp_ell)
            if a.cascade:
                state, draft = net.draft(text, text_mask, lang, tm, anchor, by, src if a.residual else None)
                need = w * mine[:, None]
                mean = lambda e: ((e * part).mean(-1) * need).sum() / need.sum().clamp_min(1)
                L["draft"] = (a.flow if roll else 1.0) * mean((draft - y).square())
            if order:
                t = training_times(torch.tensor(order, device=dev).expand(len(ids), -1), 0.0 if a.split else 0.4)
                now, start = spread_times(t, net.latent_dim), draft.detach()
                noise = start + a.spread * sample_smooth_gp_noise(y.shape, device=dev, ell=net.gp_ell)
                mid, body = ((1 - now) * noise + now * y) * w[..., None], feel(start, tm)
                if a.split and rng.random() < 0.5:  # as in the later steps: the body of an estimate, not of the draft
                    with torch.no_grad():
                        body = feel(net.finish(state, mid, t, start, body, tm), tm)
                x1 = net.finish(state, mid, t, start, body, tm)
                L["flow"] = (a.flow if roll and not a.split else 1.0) * mean((x1 - y).square() * (1 - 0.5 * now))
            elif not a.cascade:
                t = sample_staggered_training_times(len(ids), tm.shape[1], dev) if level is None else training_times(level)
                noise = fresh(src)
                x1 = net.flow(text, text_mask, lang, ((1 - t)[..., None] * noise + t[..., None] * y) * w[..., None], t, tm, anchor, seen, by, level, src if a.residual else None)
                need = (1 - 0.5 * t) * w * mine[:, None]
                L["flow"] = (a.flow if roll else 1.0) * (((x1 - y).square() * part).mean(-1) * need).sum() / need.sum().clamp_min(1)
            if roll:
                z = net.draft(text, text_mask, lang, tm, anchor_roll, by, src_roll if a.residual else None)[1] if a.split else net.rollout(text, text_mask, lang, tm, fresh(None if a.cascade else src_roll), anchor_roll, feel, by, level=level_roll, body=seen_roll, base=src_roll if a.residual else None, **(dict(both=True) if a.draft_dtw else {}))
                z, first = z if a.draft_dtw else (z, None)
                st, gt = decode_state(codec, scale, fk, z, tm, half), unpack_chereme_state(s3)
                free = ~told if a.direct and own else torch.ones(len(ids), dtype=torch.bool, device=dev)
                part_of = lambda q, k: {n: v[k] for n, v in q.items()}
                if watching:
                    L["error"] = protocol_loss(st, gt, half)  # the same number for every kind of loss
                if a.loss != "v23":
                    other = torch.tensor(another([train["texts"][i] for i in ids], rng), device=dev) if a.contrast else None
                    L["dtw"] = chain_loss(st, gt, half, apart, other, a.contrast) if a.loss == "chain" else protocol_loss(st, gt, half, other, a.contrast, shape=a.loss == "shape")
                    if a.size:
                        L["size"] = a.size * size_loss(st, gt, half, apart, lags=tuple(k // 2 for k in a.size_lags))  # states of every second frame
                elif free.any():
                    o = chereme_bound_soft_dtw_divergence(part_of(st, free), part_of(gt, free), half[free], **dtw)
                    L["dtw"] = (o["soft_dtw"] + 0.25 * o["dynamics"]) * free.float().mean()
                if (~free).any():
                    L["direct"] = a.direct * direct_loss(part_of(st, ~free), part_of(gt, ~free), half[~free]) * (~free).float().mean()
                if critic:
                    with torch.no_grad():
                        true = decode_state(codec, scale, fk, y, tm, half)  # as the codec draws it
                    if watching:
                        L["caught"] = torch.tensor(critic.caught(st, true, half)).mean()
                    else:
                        notes["critic"] = critic.learn(st, true, half)
                        if critic.steps > a.critic_alone:
                            against = critic.objection(st, true, half)
                            notes["objection"] = float(against.detach())
                            L["dtw"], notes["push"] = with_objection(sum(L.pop(n) for n in ("dtw", "size") if n in L), against, z, a.critic)
                if a.loss == "v23":
                    L["envelope"] = a.envelope * full_orientation_envelope_loss(st, gt, half, under_weight=0.22)["total"]
                if first is not None:
                    st = decode_state(codec, scale, fk, first, tm, half)
                    o = chereme_bound_soft_dtw_divergence(st, gt, half, **dtw)
                    L["draft_dtw"] = a.draft_dtw * (o["soft_dtw"] + 0.25 * o["dynamics"] + a.envelope * full_orientation_envelope_loss(st, gt, half, under_weight=0.22)["total"])
        return L

    def watch(roll: bool, aside: np.ndarray) -> dict[str, float]:
        """losses on clips left out, always with the same noise and times"""
        out, r = {}, np.random.default_rng(0)
        with averaged(), torch.no_grad(), torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(0)
            net.eval()
            for i in range(0, len(aside), a.batch[roll]):
                ids = aside[i : i + a.batch[roll]].tolist()
                for n, v in losses(ids, roll, r, True).items():
                    out[n] = out.get(n, 0.0) + float(v) * len(ids) / len(aside)
            net.train()
        return out

    left = [ids[hold_out([train["texts"][i] for i in ids], a.watch, np.random.default_rng(0))] for ids in home.values()] if a.watch else []
    left, kept = [q[size[q].argsort(kind="stable")] for q in left], np.setdiff1d(np.arange(len(size)), np.concatenate([np.array([], dtype=int), *left]))
    for c, q in zip(corpora, left):
        print(f"{len(q)} clips of {len({train['texts'][i] for i in q})} sentences are left out and watched ({c})", flush=True)
    net.train()
    if a.forms_first:
        learn_forms(a.forms_first, np.random.default_rng(a.seed + 1))
    t0, log, step = time.monotonic(), {}, 0

    @torch.no_grad()
    def take(weights: dict[str, torch.Tensor]) -> None:
        """go on from these weights"""
        for n, q in named:
            ema[n].copy_(weights[n])
            q.copy_(weights[n])
        opt.state.clear()

    for roll, total in enumerate((a.aligned, a.rollout)):
        best, roll = None, bool(roll)
        plan = Cuts(round(len(train["y"]) / a.batch[roll]), a.cuts) if a.cuts else None
        if roll and total and a.critic:
            some = [train["state3d"][i][None].to(dev) for i in np.random.default_rng(0).choice(kept, min(512, len(kept)), replace=False)]
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
                critic = Critic.of([(unpack_chereme_state(v.float()), torch.ones(v.shape[:2], dtype=torch.bool, device=dev)) for v in some])
            for q in net.modules():  # the critic would learn to see the dropout, which is not there at inference
                if isinstance(q, torch.nn.Dropout):
                    q.p = 0.0
        for k in range(total):
            for g, lr in zip(opt.param_groups, a.lr):
                g["lr"] = lr * (plan.rate(k) if plan else cosine_warmup(k, 150, total, 0.1))
            L = losses(kept[_sample_bucket_indices(size[kept], a.batch[roll], rng)].tolist(), roll, rng)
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
            for n, v in notes.items():
                log.setdefault(n, []).append(torch.tensor(v))
            if step % 100 == 0:
                print(f"step {step} " + " ".join(f"{n} {torch.stack(v).float().mean():.4f}" for n, v in log.items()) + f" ({time.monotonic() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.0f} GB)", flush=True)
                log = {}
            last = k + 1 == total
            if a.watch and ((k + 1) % a.watch_every == 0 or last or (roll and not k)):
                now = 0.0
                for c, q in zip(corpora, left):
                    seen = watch(roll, q)
                    print(f"watch {step} " + " ".join(f"{n} {v:.4f}" for n, v in seen.items()) + f" ({c}, {time.monotonic() - t0:.0f} s)", flush=True)
                    now += judged(seen, bool(roll)) / len(left)
                if a.keep_best and not (roll and critic):
                    if best is None or now < best[0]:
                        best = now, step, {n: q.cpu().clone() for n, q in ema.items()}
                    last = last or bool(a.patience and step - best[1] >= a.patience * a.watch_every)
                    now = plan.look(k + 1, now) if plan and not last else ""
                    last = last or now == "end"
                    if now == "back":
                        print(f"back to step {best[1]}, learning rate / {3**plan.cut}", flush=True)
                        take(best[2])
            if last:
                break
        if best:
            print(f"best after {best[1]} steps", flush=True)
            take(best[2])
        if a.save_aligned and total and not roll:
            save(a.out / a.corpus / f"{a.name}_aligned.pt")
    save(a.out / a.corpus / f"{a.name}.pt")
    return a.out / a.corpus / f"{a.name}.pt"


if __name__ == "__main__":
    train_network(parser().parse_args())
