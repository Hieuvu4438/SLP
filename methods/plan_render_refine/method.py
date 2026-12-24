"""Plan -> render -> refine: sentence -> signs with durations -> signer-averaged regression -> transport to real motion."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from slp.data import Split
from slp.evaluation.smplx_fk import soke_stats
from slp.method import BaseMethod
from slp.paths import PROJECT_ROOT
from slp.skeleton_fk import SkeletonFK
from torch import Tensor, nn
from torch.nn import functional as F

from .clips import END, START, WHOLE, Clips, buckets, signers
from .content import content_words
from .layers import ema_update
from .losses import render_losses
from .names import resolve, write_names
from .planner import LANGUAGE, Planner, cross_fit, plan
from .refiner import Refiner, refine_losses, sample, spread, to_time_line
from .renderer import POSE, Renderer, export, layout, settle
from .sentence import ClipLength, Sentences
from .shapes import HandShapes
from .signs import align, reader_features, train_reader
from .transport import Transport, carry, levels, transport_losses

Plan = tuple[list[str], list[float]]


class Method(BaseMethod):
    more: list[Renderer] = []  # further renderers beside `renderer`; a new sentence is shown as the mean of all

    # ------------------------------------------------------------------ set-up
    def _setup(self, corpus: str) -> None:
        hp = self.hparams
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if hp["device"] == "auto" else hp["device"]
        self.corpus, self.lang = corpus, LANGUAGE[corpus]
        self.fk = SkeletonFK().to(self.dev).eval().requires_grad_(False)
        mean, std = (torch.from_numpy(v).to(self.dev) for v in soke_stats())
        self.unnormalise = lambda x: x * std + mean
        self.flat = -mean / std  # raw zeros: the pose that the references hold where no hand was found
        self.log = lambda s: self.ctx.logger.info(s)
        self.words = Sentences(hp["language_model"], self.lang, self.dev)
        self.stored: dict[str, Plan] = {}  # plans of an earlier run
        self.shapes: HandShapes | None = None

    def _joints(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """[...,133] -> body [...,12,3] from the pelvis, hands [...,2,21,3] from the wrists"""
        with torch.autocast(torch.device(self.dev).type, enabled=False):
            p = self.fk.from_features(x.float())
        hands = torch.stack([p[k] - p[k][..., :1, :] for k in ("lhand", "rhand")], -3)
        return p["body"] - p["pelvis"][..., None, :], hands

    def _amp(self):
        return torch.autocast(torch.device(self.dev).type, torch.bfloat16, enabled=torch.device(self.dev).type == "cuda")

    # ------------------------------------------------------------------ training
    def fit(self, train: Split, val: Split) -> None:
        hp = self.hparams
        if hp["trained"]:  # another decoding of a finished run, or its plans with other networks
            run = PROJECT_ROOT / hp["trained"]
            self.load(run / "checkpoints", refiner=hp["again"] in (None, "nets"))  # a new one can be of the other kind
            self.log(f"networks of {hp['trained']}")
            if hp["again"]:
                clips, unseen = self._finished(train, run)
                if hp["again"] == "renderer":
                    self.signers, self.share = clips.signers, clips.share  # `signer_labels` can differ from the earlier run
                    self._book(clips)
                    self._train_renderers(clips, unseen)
                if hp["again"] == "nets":
                    self._train_renderers(clips, unseen, [self.renderer, *self.more])
                else:
                    self._then_refine(clips, unseen)
        else:
            self._train(train)

    def _clips(self, train: Split) -> tuple[list[dict], Clips]:
        n = min(len(train), self.hparams["debug_limit"] or len(train))
        rows, targets = [train.inputs[i] for i in range(n)], [train.targets[i] for i in range(n)]
        who = signers(self.corpus, [r["name"] for r in rows], PROJECT_ROOT / self.cfg["data"]["root"]) if self.hparams["signer_labels"] else ["?"] * n
        return rows, Clips(targets, [r["text"] for r in rows], who, self._joints, self.unnormalise, self.dev)

    def _finished(self, train: Split, run: Path) -> tuple[Clips, dict[str, Plan]]:
        """the training clips with the signs that a finished run found in them, and its plans for sentences it had not seen"""
        rows, clips = self._clips(train)
        w = json.loads((run / "signs.json").read_text()) if self.plan != "whole" else None
        clips.set_items(w and [[tuple(q) for q in w[r["name"]]] for r in rows], vocab=self.vocab)
        plans = json.loads((run / "train_plans.json").read_text()) if self.plan in ("self", "gloss") else {}
        for f in ("signs.json", "train_plans.json"):  # this run can be the start of another one, too
            if (run / f).exists():
                shutil.copy(run / f, self.ctx.run_dir / f)
        if self.shapes:
            clips.shape = self.shapes.classes(clips.x)
        return clips, {t: tuple(q) for t, q in plans.items()}

    def _book(self, clips: Clips) -> None:
        """the code book of hand shapes and the class of both hands in every training frame"""
        k = self.hparams["renderer"]["shapes"]
        self.shapes = HandShapes(self._joints, k).fit(clips.x, clips.ok, self.ctx.seed) if k else None
        clips.shape = self.shapes.classes(clips.x) if k else None

    def _then_refine(self, clips: Clips, unseen: dict[str, Plan]) -> None:
        self.sigma, self.refiner = None, None
        if self.hparams["refiner"]["steps"]:
            self.save()  # from here the refiner alone can be trained again
            self.refiner = self._train_refiner(clips, unseen)

    def _train(self, train: Split) -> None:
        hp = self.hparams
        torch.backends.cuda.matmul.allow_tf32 = True
        self._setup(train.inputs[0]["src"])
        rows, clips = self._clips(train)
        texts = clips.texts
        self.length = ClipLength().fit(self.words.summary(texts), clips.len.astype(float), texts)
        gloss = [r.get("gloss", "").split() for r in rows]
        self.plan = plan_kind(hp["plan"], texts)
        self.log(f"plan: {self.plan} ({len(texts) / len(set(texts)):.2f} clips per sentence)")
        self.planners, unseen, least = [], {}, 1 if self.plan == "gloss" else hp["names"]["least"]
        if self.plan == "whole":
            clips.set_items(None)
        else:
            ft, names = self._features(clips), gloss
            if self.plan != "gloss":  # from here on the glosses are not read
                names = said = [content_words(t, self.lang) for t in texts]
            if self.plan == "self":
                names, self.words.asks, rounds = write_names(ft, texts, said, self.words.vectors(texts), least=least, log=self.log, **hp["names"]["discover"])
                if not rounds:
                    self.plan, names, self.words.asks = "words", said, {}
                    self.log("the motion found no better names than the words of the sentences: plan = words")
            if self.plan != "words":
                signs = sorted({g for q in names for g in q})
                pairs = [(t, g.split()) for t, g in sorted({(t, " ".join(g)) for t, g in zip(texts, names) if g})]
                self.planners, unseen = cross_fit(hp["language_model"], self.lang, signs, pairs, device=self.dev, log=self.log, **hp["planner"])
            if self.plan == "self":
                names = [resolve(g, w, self.words.asks) for g, w in zip(names, said)]
                unseen = {t: self._resolved(t, q) for t, q in unseen.items()}
            w = self._windows(clips, [r["name"] for r in rows], ft, names, least)
            for name, q in (("signs", {r["name"]: q for r, q in zip(rows, w)}), ("train_plans", unseen)):
                (self.ctx.run_dir / f"{name}.json").write_text(json.dumps(q, ensure_ascii=False))
            clips.set_items(w, least)
        self.vocab, self.signers, self.share = clips.vocab, clips.signers, clips.share
        self._book(clips)
        self._train_renderers(clips, unseen)
        self._then_refine(clips, unseen)

    @torch.no_grad()
    def _features(self, clips: Clips) -> list[Tensor]:
        return [reader_features(*self._joints(clips.x[a:b])) for a, b in zip(clips.off[:-1], clips.off[1:])]

    def _windows(self, clips: Clips, names: list[str], ft: list[Tensor], plans: list[list[str]], least: int):
        """[(sign, first frame, end), ...] of every training clip, read off the motion; signs rarer than `least` share one
        class of the reader. `windows` = a file with borders as fractions of the clip replaces the reader."""
        if self.hparams["windows"]:
            f = torch.load(PROJECT_ROOT / self.hparams["windows"].format(corpus=self.corpus), weights_only=False)
            known = dict(zip(f["names"], f["windows"]))
            return [[(g, round(a * k), max(round(a * k) + 1, round(e * k))) for g, a, e in known.get(n, [])] for n, k in zip(names, clips.len)]
        count = Counter(g for q in plans for g in q)
        signs = sorted(g for g, k in count.items() if k >= least)
        index = {g: k + 1 for k, g in enumerate(signs)}
        labels = [[index.get(g, len(signs) + 1) for g in q] for q in plans]
        net = train_reader(ft, labels, len(signs) + 1, log=self.log, **self.hparams["reader"])
        w = [[(g, a, b) for g, (_, a, b) in zip(q, r) if b - a >= 4] for q, r in zip(plans, align(net, ft, labels))]
        self.log(f"aligned {sum(map(len, w))} of {sum(map(len, plans))} {self.plan} items in {sum(map(bool, w))} of {len(w)} clips")
        return w

    def _resolved(self, text: str, q: Plan) -> Plan:
        """a planned sign without a name becomes the word of the sentence that stands behind it"""
        z = resolve(list(zip(*q)), content_words(text, self.lang), self.words.asks, lambda x: x[0], lambda x, w: (w, x[1]))
        return ([g for g, _ in z], [p for _, p in z]) if z else ([""], [1.0])

    def _fill(self, plans: list[Plan], size: int = 0) -> tuple[Tensor, Tensor, Tensor]:
        """plans -> sign indices, probabilities, mask, with the still parts at both ends added"""
        index, unknown = {g: k for k, g in enumerate(self.vocab)}, len(self.vocab)
        size = max(size, max(len(g) for g, _ in plans) + 2)
        i, p, m = np.full((len(plans), size), unknown), np.zeros((len(plans), size), np.float32), np.zeros((len(plans), size), bool)
        for b, (g, q) in enumerate(plans):
            i[b, : len(g) + 2] = [index[START], *(index.get(z, unknown) for z in g), index[END]]
            p[b, : len(g) + 2], m[b, : len(g) + 2] = [1.0, *(max(z, 1e-3) for z in q), 1.0], True
        return tuple(torch.from_numpy(z).to(self.dev) for z in (i, p, m))

    def _inputs(self, net: Renderer, clips: Clips, unseen: dict[str, Plan], ids, rng, share: float, hide_sign: float, hide_signer: float):
        """a batch with true or predicted plans on the training clips' own time lines"""
        B = clips.batch(ids, rng)
        own = [unseen.get(clips.texts[i], ([], [])) for i in ids]
        use = [bool(g) and rng.random() < share for g, _ in own]
        B["texts"], B["names"] = [clips.texts[i] for i in ids], [o[0] if u else [q[0] for q in clips.items[i][1:-1]] for i, o, u in zip(ids, own, use)]
        use = torch.tensor(use, device=self.dev)
        g, p, item = self._fill([o if u else ([], []) for o, u in zip(own, use.tolist())], B["g"].shape[1])
        e = g.shape[1] - B["g"].shape[1]
        true = F.pad(B["item"], (0, e))
        g = torch.where(use[:, None], g, F.pad(B["g"], (0, e), value=len(self.vocab)))
        p, item = torch.where(use[:, None], p, true.float()), torch.where(use[:, None], item, true)
        p = p * (torch.rand(p.shape, device=self.dev) >= hide_sign)
        s = torch.where(torch.rand(len(g), device=self.dev) < hide_signer, net.hidden, B["signer"])
        return B, g, p, item, s, use, F.pad(B["a"], (0, e)), F.pad(B["e"], (0, e))

    def _time_line(self, ld: Tensor, item: Tensor, B: dict, use: Tensor, a: Tensor, e: Tensor):
        """clips with a predicted plan use the predicted durations, the others their own sign borders"""
        a1, e1, i1, _ = layout(ld.detach(), item, B["frames"], B["own"].shape[1])
        return [torch.where(use[:, None], u, v) for u, v in ((a1, a), (e1, e), (i1, B["own"]))] + [B["mask"]]

    def _optimiser(self, net: nn.Module, hp: dict):
        """the learning rate falls to nothing, or stays as it is if the weights of the last steps are averaged (`average`)"""
        opt = torch.optim.AdamW(net.parameters(), hp["lr"], betas=(0.9, 0.99), weight_decay=0.01)

        def step(loss: Tensor, it: int) -> None:
            fall = 1.0 if hp.get("average") else 0.5 * (1 + math.cos(math.pi * it / hp["steps"])) + 1e-3
            for q in opt.param_groups:
                q["lr"] = hp["lr"] * min(1, it / hp["warmup"]) * fall
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        return step

    def _network(self, refine: bool = False) -> Renderer | Transport:
        hp, r = self.hparams["renderer"], self.hparams["refiner"]
        if refine and r["kind"] == "transport":
            return Transport(r["width"], r["layers"], r["heads"], r["window"], hp["dropout"]).to(self.dev)
        text = self.words.width if hp["text"] or self.plan != "gloss" else 0
        words = self.plan in ("self", "words") and self.hparams["names"]["meaning"]
        size = (len(self.vocab), len(self.signers), hp["width"], (r if refine else hp)["layers"], hp["heads"], hp["dropout"])
        return (Refiner(*size, text=text, words=words) if refine else Renderer(*size, hp["arms"], text, words, shapes=self.shapes.k if self.shapes else 0)).to(self.dev)

    def _train_renderers(self, clips: Clips, unseen: dict[str, Plan], done: list[Renderer] = ()) -> None:
        """networks that differ in their random start and in the order of the clips. What they do not agree on is chance, and
        the mean of them has less of it"""
        nets = list(done)
        for k in range(len(nets), max(1, self.hparams["renderer"]["nets"])):
            nets.append(self._train_renderer(clips, unseen, name=f"render{k + 1}" if k else "render", turn=k))
        self.renderer, *self.more = nets

    def _train_renderer(self, clips: Clips, unseen: dict[str, Plan], ids: np.ndarray | None = None, part: float = 1.0, name: str = "render", turn: int = 0) -> Renderer:
        """on all clips, or on the clips `ids` with this part of the steps -> the mean of the weights of the last steps"""
        hp = self.hparams["renderer"]
        hp = hp | dict(steps=round(part * hp["steps"]))
        rng = np.random.default_rng(self.ctx.seed + 1000 * turn)
        if turn:
            torch.manual_seed(self.ctx.seed + 1000 * turn)
        net, ema = self._network(), self._network()
        ema.load_state_dict(net.state_dict())
        step, w, t0, seen = self._optimiser(net, hp), hp["weights"], time.time(), []
        hide = self.hparams["names"]["hide"] if net.has_words else hp["hide_sign"]
        for it, ids in zip(range(1, hp["steps"] + 1), buckets(clips, hp["batch"], rng, ids)):
            B, g, p, item, s, use, a, e = self._inputs(net, clips, unseen, ids, rng, hp["predicted_plans"], hide, hp["hide_signer"])
            with self._amp():
                memory, meaning = self._read(net, B["texts"], B["names"], B["frames"], hp["hide_word"])
                h, ld = net.encode(g, p, item, s, meaning)
                y, shape = net.split(net(h, *self._time_line(ld, item, B, use, a, e), s, memory))
            L = render_losses(self._joints, y, B, self.flat, shape)
            real = (item & ~use[:, None]).float()
            L["duration"] = (F.smooth_l1_loss(ld.float(), (e - a).clamp_min(1).float().log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
            step(sum(w[k] * v for k, v in L.items()), it)
            ema_update(ema, net, it, last=it - round((1 - hp["average"]) * hp["steps"]) if hp["average"] else None)
            seen.append(torch.stack([v.detach() for v in L.values()]))
            if it % 250 == 0 or it == hp["steps"]:
                self.ctx.log_metrics({f"{name}/{k}": v for k, v in zip(L, torch.stack(seen).mean(0).tolist())} | {f"{name}/it_per_s": it / (time.time() - t0)}, step=it)
                seen = []
        return ema.eval().requires_grad_(False)

    def _read(self, net: Renderer, texts: list[str], plans: list[list[str]], frames: Tensor, hide: float = 0.0):
        """what `net` reads in the sentences: memory for its blocks and the meaning of every planned sign"""
        if not net.has_text:
            return None, None
        t, m, own = self.words(texts, plans if net.has_words else None)
        if hide:
            m = m & ((torch.rand(m.shape, device=self.dev) >= hide) | (torch.arange(m.shape[1], device=self.dev) == 0))
        return net.read(t, m, frames, own)

    def _renderings(self, clips: Clips, unseen: dict[str, Plan]) -> Clips:
        """every training clip as a renderer shows it, and the reference on the time line of this rendering

        folds > 1: the sentences are new to the renderer that shows them, as in use; so many renderers are trained, each
        without its part. 0: the final renderer, which has seen these clips and moves more on them than on new ones. The
        share `own` of the clips is rendered in the style of their signer, the others as the mean of the signers. The
        reference is taken without the shaking of the pose tracker, which the refiner would learn to imitate.
        """
        hp, rng = self.hparams["refiner"], np.random.default_rng(self.ctx.seed + 1)
        folds, names = max(1, hp["folds"]), sorted(set(clips.texts))
        part = dict(zip(names, rng.permutation(len(names)) % folds))
        part, rows, calm = np.array([part[clips.texts[i]] for i in clips.keep]), [], clips.steady(hp["steady"])
        for k in range(folds):
            net = self.renderer if folds == 1 else self._train_renderer(clips, unseen, clips.keep[part != k], 1 - 1 / folds, f"fold{k + 1}")
            ids = clips.keep[part == k]
            own = rng.random(len(ids)) < hp["own"]
            for q, share in ((ids[~own], True), (ids[own], False)):
                q = q[np.argsort(clips.len[q])]
                for s in range(0, len(q), hp["batch"]):
                    rows += self._rendered(net, calm, unseen, q[s : s + hp["batch"]], share, rng)
        ids, x, ok, windows, signer, base, gone = zip(*rows)
        pairs = clips.moved(ids, x, ok, windows, torch.stack(signer), base=base, gone=gone)
        if hp["kind"] == "transport" and self.shapes:  # the shape is decided before the transport, which must keep it: here, the right one
            base, seen, k = pairs.more["base"], pairs.ok & (pairs.more["gone"] < 0.5), self.shapes.classes(pairs.x)
            for a, b in zip(pairs.off[:-1], pairs.off[1:]):
                base[a:b] = self._formed(base[None, a:b], F.one_hot(k[None, a:b], self.shapes.k).float(), seen[None, a:b], self.hparams["decode"])[0]
        return pairs

    @torch.no_grad()
    def _rendered(self, net: Renderer, clips: Clips, unseen: dict[str, Plan], ids: np.ndarray, share: bool, rng) -> list[tuple]:
        """per clip: index, reference on the time line of the rendering, hand seen, items, signer to tell, rendering, hand lost"""
        B, texts = clips.batch(ids, rng, stretch=0.0), [clips.texts[i] for i in ids]
        plans = [unseen[t] if t in unseen and rng.random() < self.hparams["renderer"]["predicted_plans"] else ([q[0] for q in clips.items[i][1:-1]], []) for i, t in zip(ids, texts)]
        plans = [(g, [1.0] * len(g)) for g, _ in plans]
        who = [(torch.full_like(B["signer"], k), w) for k, w in self._styles("share")] if share else [(B["signer"], 1.0)]
        x, gone, (a, e, *_), *_ = self._render(net, plans, texts, B["frames"], who, self.hparams["decode"])
        y, told = to_time_line(self._joints, x, B), torch.full_like(B["signer"], net.hidden) if share else B["signer"]
        a, e, n = a.tolist(), e.tolist(), B["frames"].tolist()
        ref, ok, told, x, gone = (v.cpu() for v in (y["x"], y["ok"], told, x, gone))  # a large corpus does not fit twice on the GPU
        return [(i, ref[b, : n[b]], ok[b, : n[b]], list(zip(g, a[b][1:], e[b][1:])), told[b], x[b, : n[b]], gone[b, : n[b]]) for b, (i, (g, _)) in enumerate(zip(ids, plans))]

    def _train_refiner(self, clips: Clips, unseen: dict[str, Plan]) -> Refiner | Transport:
        hp, pairs = self.hparams["refiner"], self._renderings(clips, unseen)
        self.sigma = spread(pairs.more["base"], pairs.x, pairs.ok)
        rng = np.random.default_rng(self.ctx.seed + 1)
        net, ema = self._network(True), self._network(True)
        if hp["kind"] == "sample":
            mine = net.state_dict()
            net.load_state_dict({k: v for k, v in self.renderer.state_dict().items() if k in mine and v.shape == mine[k].shape and not k.startswith("post.3")}, strict=False)
        ema.load_state_dict(net.state_dict())
        parts = net.streams if hp["kind"] == "transport" else [net]
        steps, t0, seen, one = [self._optimiser(q, hp) for q in parts], time.time(), [], self._carried if hp["kind"] == "transport" else self._sampled
        for it, ids in zip(range(1, hp["steps"] + 1), buckets(pairs, hp["batch"], rng)):
            B = pairs.batch(ids, rng)
            start = B["base"] + hp["start"] * self.sigma * torch.randn_like(B["base"])
            for k, (step, L) in enumerate(zip(steps, one(net, pairs, B, ids, start, it))):
                step(sum(hp["weights"][q] * v for q, v in L.items()), it)
                seen.append({q if not k else f"{q}_fingers": v.detach() for q, v in L.items()})
            ema_update(ema, net, it)
            if it % 250 == 0 or it == hp["steps"]:
                self.ctx.log_metrics({f"refine/{q}": float(torch.stack([d[q] for d in seen if q in d]).mean()) for q in {q for d in seen for q in d}} | {"refine/it_per_s": it / (time.time() - t0)}, step=it)
                seen = []
        return ema.eval().requires_grad_(False)

    def _carried(self, net: Transport, pairs: Clips, B: dict, ids, start: Tensor, it: int):
        """losses of both streams of the transport, each with the other part of the body taken from the reference"""
        hp, seen, x = self.hparams["refiner"], (B["gone"].round(), B["mask"]), B["x"]
        t = levels(len(x), x.shape[1] // 2, hp["second"], x.device)
        w = t.repeat_interleave(2, 1)[..., None]
        for s in net.streams:
            x1 = x.clone()
            with self._amp():
                x1[..., s.keep] = s((1 - w) * start + w * x, *seen, t).to(x.dtype)
            yield transport_losses(self._joints, x1, B, B["mask"], self.sigma)

    def _sampled(self, net: Refiner, pairs: Clips, B: dict, ids, start: Tensor, it: int):
        """losses of the flow that is told the rendering, the plan, the sentence and the signer (ablation)"""
        hp, x, item = self.hparams["refiner"], B["base"], B["item"]
        t = torch.rand(len(x), device=self.dev) if it % 2 else torch.sigmoid(torch.randn(len(x), device=self.dev))
        xt = torch.lerp(start, B["x"], t[:, None, None])
        s = torch.where(torch.rand(len(x), device=self.dev) < hp["hide_signer"], net.hidden, B["signer"])
        with self._amp():
            memory, meaning = self._read(net, [pairs.texts[i] for i in ids], [[q[0] for q in pairs.items[i][1:-1]] for i in ids], B["frames"])
            h, _ = net.encode(B["g"], item.float(), item, s, meaning)
            x1 = net(h, [B[k] for k in ("a", "e", "own", "mask")], s, xt, x, B["gone"].round(), t, memory)
        yield refine_losses(self._joints, x1, B, B["mask"], self.sigma)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, inputs) -> list[np.ndarray]:
        """text only; `decode.signer` = share averages all training signers, a signer name renders in that style"""
        texts = [x["text"] for x in inputs]
        frames, plans = self.length(self.words.summary(texts)), self._plans(texts)
        (self.ctx.run_dir / "plans.json").write_text(json.dumps([dict(name=x["name"], text=x["text"], signs=g, p=[round(z, 3) for z in q], frames=n) for x, (g, q), n in zip(inputs, plans, frames)], ensure_ascii=False))
        out = self._generate(plans, texts, frames, self.hparams["decode"])
        np.savez_compressed(self.ctx.run_dir / "predictions.npz", **{x["name"].replace("/", "__"): y for x, y in zip(inputs, out)})
        return out

    @torch.no_grad()
    def _generate(self, plans: list[Plan], texts: list[str], frames: list[int], hp: dict) -> list[np.ndarray]:
        out: list = [None] * len(texts)
        gen, order = torch.Generator(self.dev).manual_seed(int(hp["seed"])), np.argsort(frames)
        for s in range(0, len(order), hp["batch"]):
            ids = order[s : s + hp["batch"]]
            x, gone = self._decode([plans[i] for i in ids], [texts[i] for i in ids], [frames[i] for i in ids], hp, gen)
            for i, y in zip(ids, export(x, gone, [frames[i] for i in ids], self.flat)):
                out[i] = y
        return out

    def _plans(self, texts: list[str]) -> list[Plan]:
        if self.plan == "whole":
            return [([WHOLE], [1.0])] * len(texts)
        if self.plan != "words":
            if all(t in self.stored for t in texts):
                return [self.stored[t] for t in texts]
            plans = plan(self.planners, texts)
            return plans if self.plan == "gloss" else [self._resolved(t, q) for t, q in zip(texts, plans)]
        known, every = set(self.vocab), self.hparams["names"]["meaning"]  # with their meaning, unknown words can stay
        plans = [[w for w in content_words(t, self.lang) if every or w in known] for t in texts]
        return [(g or [""], [1.0] * max(1, len(g))) for g in plans]  # "" = unknown word

    def _styles(self, who: str) -> list[tuple[int, float]]:
        if who == "share":
            w = self.share ** self.hparams["decode"]["share_power"]
            return [(k, float(v)) for k, v in enumerate(w / w.sum())]
        return [(len(self.signers) if who == "hidden" else self.signers.index(who), 1.0)]

    def _render(self, nets: Renderer | list[Renderer], plans: list[Plan], texts: list[str], n: Tensor, who: list[tuple[Tensor, float]], hp: dict):
        """plans on n frames each, as the weighted mean of signers `who` (one index per sentence, weight) and of the networks,
        all on one time line
        -> pose [B,T,133], hand out of sight [B,T,2], time line, items, log-probability of the hand shapes [B,T,2,K]"""
        nets = nets if isinstance(nets, list) else [nets]
        g, p, item = self._fill(plans)
        if hp["certain"]:  # full commitment to the chosen signs
            p = item.float()
        weights = [w / len(nets) for _ in nets for _, w in who]
        with self._amp():
            read = [self._read(net, texts, [q for q, _ in plans], n) for net in nets]
            views = [(net, memory, s) for net, (memory, _) in zip(nets, read) for s, _ in who]
            H, D = zip(*(net.encode(g, p, item, s, meaning) for net, (_, meaning) in zip(nets, read) for s, _ in who))
            if self.plan != "whole":
                ld = sum(w * d.float() for w, d in zip(weights, D))
            else:
                ld = torch.stack((torch.ones_like(n), n - 2, torch.ones_like(n)), 1).float().log()
            line = layout(ld, item, n, (int(n.max()) + 3) // 4 * 4)
            Y, C = zip(*(net.split(net(h, *line, s, memory).float()) for h, (net, memory, s) in zip(H, views)))
        y = restore(list(Y), weights, line[3], hp["gain"])
        score = sum(w * c.softmax(-1) for w, c in zip(weights, C)).clamp_min(1e-6).log() if nets[0].shapes else None
        x, gone = settle(y, line[3], self.flat, hp["cut"])
        return x, gone, line, (g, p, item), score

    def _formed(self, x: Tensor, score: Tensor | None, seen: Tensor, hp: dict) -> Tensor:
        """x with the fingers of the hands that are seen [B,T,2] moved towards the likeliest real hand shape, by the share
        hp["shape"] of the way"""
        if score is None or not hp["shape"]:
            return x
        f, share = self.shapes.fingers(score, seen), hp["shape"] * seen.float().repeat_interleave(45, -1)
        return torch.cat((x[..., :30], torch.lerp(x[..., 30:120], f, share), x[..., 120:]), -1)

    def _decode(self, plans: list[Plan], texts: list[str], frames: list[int], hp: dict, gen) -> tuple[Tensor, Tensor]:
        styles, n = self._styles(hp["signer"]), torch.tensor(frames, device=self.dev)
        who = [(torch.full((len(plans),), k, device=self.dev), w) for k, w in styles]
        x, gone, line, (g, p, item), score = self._render([self.renderer, *self.more], plans, texts, n, who, hp)
        slow = np.broadcast_to(hp["slow"], 3).tolist()
        flow, seen = self.refiner if hp["refine_steps"] else None, line[3][..., None] & (gone < 0.5)
        if isinstance(flow, Refiner):  # before the hand shapes, which it could exchange
            s = torch.full((len(plans),), flow.hidden if len(styles) > 1 else styles[0][0], device=self.dev)
            with self._amp():
                memory, meaning = self._read(flow, texts, [q for q, _ in plans], n)
                h, _ = flow.encode(g, p, item, s, meaning)
                x = sample(flow, h, line, s, x, gone, self.sigma, hp["tau"], hp["refine_steps"], gen, memory, slow, hp["fade"])
        x = self._formed(x, score, seen, hp)
        if isinstance(flow, Transport):
            with self._amp():
                x = carry(flow, x, gone, line[3], self.sigma, self.hparams["refiner"]["start"], hp["refine_steps"], gen, slow, self._joints, hp["meet"], hp["fade"])
        return x, gone

    # ------------------------------------------------------------------ checkpoints
    def save(self) -> None:
        d = dict(renderer=self.renderer.state_dict(), refiner=self.refiner.state_dict() if self.refiner else None, sigma=self.sigma,
                 vocab=self.vocab, signers=self.signers, share=self.share, corpus=self.corpus, plan=self.plan, length=vars(self.length),
                 more=[net.state_dict() for net in self.more])
        d["shapes"] = self.shapes.state() if self.shapes else None
        if self.plan == "self":
            d["asks"] = self.words.asks
        if self.hparams["save_planner"]:
            d["planner_signs"] = self.planners[0].signs if self.planners else []
            for k, net in enumerate(self.planners):
                torch.save(net.state_dict(), self.ctx.ckpt_dir / f"planner{k}.pt")
        torch.save(d, self.ctx.ckpt_dir / "model.pt")

    def load(self, ckpt_dir, refiner: bool = True) -> None:
        """everything, or all but the refiner; without stored planners (`save_planner`) only the plans of the run's own
        plans.json are at hand"""
        d = torch.load(Path(ckpt_dir) / "model.pt", map_location="cpu", weights_only=False)
        self._setup(d["corpus"])
        self.plan, self.vocab, self.signers, self.share, self.planners = d["plan"], d["vocab"], d["signers"], d["share"], []
        self.words.asks, self.length = d.get("asks", {}), ClipLength()
        vars(self.length).update(d["length"])
        for f in sorted(Path(ckpt_dir).glob("planner*.pt")):
            net = Planner(self.hparams["language_model"], self.lang, d["planner_signs"]).to(self.dev)
            net.load_state_dict(torch.load(f, map_location="cpu"))
            self.planners.append((net.half() if torch.device(self.dev).type == "cuda" else net).eval())
        stored = Path(ckpt_dir).parent / "plans.json"
        self.stored = {r["text"]: (r["signs"], r["p"]) for r in json.loads(stored.read_text()) if "text" in r} if stored.exists() else {}
        self.sigma = d["sigma"].to(self.dev) if d["sigma"] is not None else None
        self.shapes = HandShapes(self._joints, state=d["shapes"], device=self.dev) if d.get("shapes") else None
        w = d["refiner"] if refiner else None
        self.renderer, self.refiner = self._network(), self._network(True) if w else None
        self.more = [self._network() for _ in d.get("more", [])]
        for net, w in ((self.renderer, d["renderer"]), (self.refiner, w), *zip(self.more, d.get("more", []))):
            if net is not None:
                net.load_state_dict(w)
                net.eval().requires_grad_(False)


def plan_kind(setting: str, texts: list[str]) -> str:
    """auto: names from the data themselves need sentences that several people signed, so that one clip confirms another"""
    return setting if setting != "auto" else "self" if len(texts) >= 2 * len(set(texts)) else "words"


def restore(outputs: list[Tensor], weights: list[float], mask: Tensor, gain: float) -> Tensor:
    """weighted mean of the renderings (signers, networks), stretched around its clip mean to the amplitude of a single one"""
    m = mask[..., None].float()
    n = m.sum(1, keepdim=True)

    def stat(y):
        c = (y * m).sum(1, keepdim=True) / n
        return c, ((y - c) ** 2 * m).sum(1, keepdim=True) / n

    y = sum(w * z for w, z in zip(weights, outputs))
    if not gain or len(outputs) < 2:
        return y
    c, v = stat(y)
    one = sum(w * stat(z)[1] for w, z in zip(weights, outputs))
    x = c + (y - c) * (one.sqrt() / v.sqrt().clamp_min(1e-3)).clamp(1, 2) ** gain
    return torch.cat((x[..., :POSE], y[..., POSE : POSE + 2], x[..., POSE + 2 :]), -1)
