"""Decide, average, transport: sentence -> planned signs -> rendering -> motion.

A sentence leaves much of its signing open. Each open question gets the treatment that costs least and keeps the motion real:
how clearly the signs are signed is asked for, the signers are averaged, hand shape and arms at rest are decided, and the fast
movement, lost in the mean, is given back by a flow that is told nothing about the sentence.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from slp import config
from slp.data import Split
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.smplx_fk import soke_stats
from slp.method import BaseMethod
from slp.paths import PROJECT_ROOT
from slp.planning import LANGUAGE, SignPlanner
from slp.planning.sentence import Sentences
from slp.skeleton_fk import SkeletonFK
from torch import Tensor, nn
from torch.nn import functional as F

from .clips import END, START, Clips, buckets, signers
from .hands import HandShapes, prices, settled
from .layers import ema_update
from .length import ClipLength
from .losses import render_losses, transport_losses
from .renderer import POSE, Renderer, export, layout, relatives, restore, settle
from .transport import Transport, carry, levels, meeting, spread, to_time_line


def clearness(z):
    """evidence that a sign is signed (log-odds of slp.planning.evidence) -> (0, 1] in even steps"""
    return np.clip((np.asarray(z, np.float32) + 2) / 8, 0.02, 1.0)


class Method(BaseMethod):
    renderer: Renderer | None = None
    transport: Transport | None = None
    vocab: list[str] | None = None
    shapes: HandShapes | None = None
    length: ClipLength | None = None
    law: dict[str, Tensor] = {}  # see `_law`
    folds: list[Renderer] = []  # renderers that have not seen a part of the training sentences; only the training of the transport needs them
    others: list[Method] = []  # further corpora that learn in the same network (`together`), each with its own signs, signers and lengths

    # ------------------------------------------------------------------ set-up
    def _setup(self, corpus: str) -> None:
        hp = self.hparams
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if hp["device"] == "auto" else hp["device"]
        self.corpus, self.log = corpus, self.ctx.logger.info
        self.fk = SkeletonFK().to(self.dev).eval().requires_grad_(False)
        mean, std = (torch.from_numpy(v).to(self.dev) for v in soke_stats())
        self.unnormalise = lambda x: x * std + mean
        self.flat = -mean / std  # raw zeros: the pose that the references hold where no hand was found
        self.words = Sentences(hp["language_model"], LANGUAGE[corpus], self.dev)
        self.folder = PROJECT_ROOT / hp["plans"].format(corpus=corpus)
        self.words.asks = json.loads((self.folder / "sign_planner.json").read_text())["asks"]
        self.planner: SignPlanner | None = None
        self.plans: dict[str, list[str]] = {}  # name of a clip -> its planned signs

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
        """`val` gives only the names that its stored plans belong to; they were made from the sentences alone"""
        hp, corpus = self.hparams, self.cfg["data"]["source"]
        if hp["renderer"]["draw"] and hp["transport"]:
            raise ValueError("a motion that is drawn is the result: set method.transport to null")
        if hp["trained"]:
            self.load(PROJECT_ROOT / hp["trained"] / "checkpoints")
            self.log(f"networks of {hp['trained']}")
        else:
            self._setup(corpus)
        if hp["again"] or not hp["trained"]:
            torch.backends.cuda.matmul.allow_tf32 = True
            self._train(train)
        self.plans = dict(zip([x["name"] for x in val.inputs], json.loads((self.folder / "plans.json").read_text())["val"], strict=True))

    def _train(self, train: Split) -> None:
        """everything, or only the transport if there is a renderer already"""
        hp, clips = self.hparams, self._prepare(train)
        family = [(self, clips)]
        if not self.renderer:
            family += [(m, m._prepare(split)) for m, split in self._companions()]
            for (m, _), net in zip(family, self._train_renderers(family)):
                m.renderer = net
        if hp["transport"]:
            self._train_folds(family)
        if not hp["renderer"]["draw"]:
            for m, c in family:
                m._law(c, m._strangers(c, np.random.default_rng(self.ctx.seed + 1)))
        if hp["transport"]:
            self._train_transport(self._pairs(clips))

    def _companions(self):
        """the other corpora of `together`, each a method of its own that will share the network, and their training clips"""
        for name in self.hparams["together"] or ():
            data = config.compose(self.cfg["method_name"], name)["data"]
            m = type(self)(self.cfg | dict(data=data), self.ctx)
            m._setup(data["source"])
            m.words.net = self.words.net  # one language model for all
            self.others = [*self.others, m]
            yield m, load_sign_smplx_split(m.cfg, "train")

    def _prepare(self, train: Split) -> Clips:
        """training clips with their signs, how clearly these are signed, signers and hand shapes; the clip length is learned here, too"""
        hp = self.hparams
        n = min(len(train), hp["debug_limit"] or len(train))
        names, texts = ([train.inputs[i][k] for i in range(n)] for k in ("name", "text"))
        who = signers(self.corpus, names, PROJECT_ROOT / self.cfg["data"]["root"]) if hp["told"]["signer"] else ["?"] * n
        clips = Clips([train.targets[i] for i in range(n)], texts, who, self._joints, self.unnormalise, self.dev)
        self.signers, self.share = clips.signers, clips.share
        self.length = self.length or ClipLength().fit(self.words.summary(texts), clips.len.astype(float), texts)
        plans = json.loads((self.folder / "plans.json").read_text())
        self.unseen = plans["unseen"]
        windows = [[(g, round(a * k), max(round(a * k) + 1, round(e * k))) for g, a, e in plans["train"][name]] for name, k in zip(names, clips.len // 4 * 4)]
        clear = self._evidence(names, windows) if hp["told"]["evidence"] else None
        clips.set_items(windows, clear, hp["renderer"]["least"], self.vocab)
        self.vocab = clips.vocab
        self.shapes = self.shapes or HandShapes(self._joints, hp["renderer"]["shapes"]).fit(clips.x, clips.ok, self.ctx.seed)
        clips.shape = self.shapes.classes(clips.x)
        return clips

    def _evidence(self, names: list[str], windows: list) -> list[list[float]]:
        """how clearly every sign of the training clips is signed. Kept for use: how clearly every name is signed where it is signed at
        all (z > 2; names with few such places are drawn to the mean of all), and how clearly it is on average"""
        z = json.loads((self.folder / "evidence.json").read_text())
        z, seen = [z[n] for n in names], {}
        for q, w in zip(z, windows):
            for (g, *_), v in zip(w, q, strict=True):
                seen.setdefault(g, []).append(v)
        self.levels = {}
        for kind, least in (("signed", 2.0), ("usual", -math.inf)):
            found = {g: [x for x in v if x > least] for g, v in seen.items()}
            mean = float(np.mean([x for v in found.values() for x in v]))
            self.levels[kind] = {g: float(clearness((sum(v) + 5 * mean) / (len(v) + 5))) for g, v in found.items() if v} | {None: float(clearness(mean))}
        self.log(f"clear signs are asked for: {self.levels['signed'][None]:.2f} on average, {self.levels['usual'][None]:.2f} is usual in the training clips")
        return [clearness(q).tolist() for q in z]

    def _fill(self, plans: list[list[str]], size: int = 0) -> tuple[Tensor, Tensor, Tensor]:
        """plans -> sign indices, how clearly to sign them, mask, with the still parts at both ends added"""
        index, unknown = {g: k for k, g in enumerate(self.vocab)}, len(self.vocab)
        level = self.levels["signed" if self.hparams["decode"]["clear"] else "usual"] if self.hparams["told"]["evidence"] else {None: 1.0}
        size = max(size, max(map(len, plans)) + 2)
        i, c, m = np.full((len(plans), size), unknown), np.zeros((len(plans), size), np.float32), np.zeros((len(plans), size), bool)
        for b, g in enumerate(plans):
            i[b, : len(g) + 2] = [index[START], *(index.get(z, unknown) for z in g), index[END]]
            c[b, : len(g) + 2], m[b, : len(g) + 2] = [1.0, *(level.get(z, level[None]) for z in g), 1.0], True
        return tuple(torch.from_numpy(z).to(self.dev) for z in (i, c, m))

    def _inputs(self, clips: Clips, ids, rng) -> dict:
        """a batch with true or predicted plans on the training clips' own time lines, parts of what is known hidden"""
        hp, B = self.hparams["renderer"], clips.batch(ids, rng)
        texts = [clips.texts[i] for i in ids]
        guess = [bool(self.unseen.get(t)) and rng.random() < hp["predicted_plans"] for t in texts]
        plans = [self.unseen[t] if u else [q[0] for q in clips.items[i][1:-1]] for i, t, u in zip(ids, texts, guess)]
        g, asked, item = self._fill(plans, B["g"].shape[1])
        guess, e = torch.tensor(guess, device=self.dev), g.shape[1] - B["g"].shape[1]
        clear = torch.where(guess[:, None], asked, F.pad(B["clear"], (0, e)))
        g = torch.where(torch.rand(g.shape, device=self.dev) < hp["hide_name"], len(self.vocab), g)
        who = torch.where(torch.rand(len(g), device=self.dev) < hp["hide_signer"], len(self.signers), B["signer"])
        return B | dict(texts=texts, plans=plans, g=g, clear=clear, item=item, guess=guess, signer=who, a=F.pad(B["a"], (0, e)), e=F.pad(B["e"], (0, e)))

    def _time_line(self, ld: Tensor, B: dict):
        """clips with a predicted plan use the predicted durations, the others their own sign borders"""
        a, e, i, _ = layout(ld.detach(), B["item"], B["frames"], B["own"].shape[1])
        return [torch.where(B["guess"][:, None], u, v) for u, v in ((a, B["a"]), (e, B["e"]), (i, B["own"]))] + [B["mask"]]

    def _optimiser(self, net: nn.Module, hp: dict, steps: int):
        """the learning rate stays as it is if the weights of the last steps are averaged (`average`), else it falls to nothing"""
        opt = torch.optim.AdamW(net.parameters(), hp["lr"], betas=(0.9, 0.99), weight_decay=0.01)

        def step(loss: Tensor, it: int) -> None:
            fall = 1.0 if hp.get("average") else 0.5 * (1 + math.cos(math.pi * it / steps)) + 1e-3
            for q in opt.param_groups:
                q["lr"] = hp["lr"] * min(1, it / hp["warmup"]) * fall
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        return step

    def _network(self) -> Renderer:
        hp = self.hparams["renderer"]
        return Renderer(len(self.vocab), self.words.width, len(self.signers), hp["width"], hp["layers"], hp["heads"], hp["dropout"], hp["shapes"], hp["read"], hp["draw"]).to(self.dev)

    def _read(self, net: Renderer, texts: list[str], plans: list[list[str]], frames: Tensor, hide: float = 0.0):
        t, m, own = self.words(texts, plans)
        if hide:
            m = m & ((torch.rand(m.shape, device=self.dev) >= hide) | (torch.arange(m.shape[1], device=self.dev) == 0))
        return net.read(t, m, frames, own)

    def _train_renderers(self, family: list[tuple[Method, Clips]], ids: list[np.ndarray] | None = None, part: float = 1.0, name: str = "render") -> list[Renderer]:
        """one renderer per corpus of the family; they share all layers and have their own signs and signers. On all clips, or on the
        clips `ids` of every corpus with this part of the steps -> the mean of the weights of the last steps"""
        hp, rng, ids = self.hparams["renderer"], np.random.default_rng(self.ctx.seed), ids or [c.keep for _, c in family]
        steps = round(part * max(hp["steps"], hp["passes"] * sum(len(c.keep) for _, c in family) / hp["batch"]))
        net, ema = (relatives([m._network() for m, _ in family]) for _ in range(2))
        ema.load_state_dict(net.state_dict())
        step, w, t0, seen = self._optimiser(net, hp, steps), hp["weights"], time.time(), []
        size = np.array([len(i) for i in ids]) / sum(map(len, ids))
        draw = [buckets(c, hp["batch"], rng, i) for (_, c), i in zip(family, ids)]
        for it in range(1, steps + 1):
            k = int(rng.choice(len(size), p=size)) if len(size) > 1 else 0  # a batch is of one corpus
            m, clips = family[k]
            L = m._renderer_losses(net[k], clips, next(draw[k]), rng)
            step(sum(w[q] * v for q, v in L.items()), it)
            ema_update(ema, net, it, last=it - round((1 - hp["average"]) * steps))
            seen.append(torch.stack([v.detach() for v in L.values()]))
            if it % 250 == 0 or it == steps:
                self.ctx.log_metrics({f"{name}/{q}": v for q, v in zip(L, torch.stack(seen).mean(0).tolist())} | {f"{name}/it_per_s": it / (time.time() - t0)}, step=it)
                seen = []
        return list(ema.eval().requires_grad_(False))

    def _renderer_losses(self, net: Renderer, clips: Clips, ids: np.ndarray, rng) -> dict[str, Tensor]:
        hp, B = self.hparams["renderer"], self._inputs(clips, ids, rng)
        with self._amp():
            memory, meaning = self._read(net, B["texts"], B["plans"], B["frames"], hp["hide_word"])
            h, ld = net.encode(B["g"], B["clear"], B["guess"].float()[:, None].expand_as(B["clear"]), B["item"], B["signer"], meaning)
            line = self._time_line(ld, B)
            if hp["draw"]:
                x, y = self._one_step(net, h, line, memory, B)
            else:
                y, shape = net.split(net(h, *line, B["signer"], memory))
        if hp["draw"]:
            L = transport_losses(self._joints, y[..., :POSE], B, B["mask"], 1.0) | dict(state=((y - x)[..., POSE:] ** 2)[B["mask"]].mean())
        else:
            L = render_losses(self._joints, y, B, self.flat, shape)
        real = (B["item"] & ~B["guess"][:, None]).float()
        L["duration"] = (F.smooth_l1_loss(ld.float(), (B["e"] - B["a"]).clamp_min(1).float().log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
        return L

    def _one_step(self, net: Renderer, h: Tensor, line, memory, B: dict) -> tuple[Tensor, Tensor]:
        """ablation `draw`: real motion with the state of the hands (1 out of sight, -1 seen) [B,T,135], and what the network makes of a
        point on the way to it. One clip in ten is not told what is signed, for guidance"""
        x, t = torch.cat((B["x"], 1 - 2 * B["ok"].to(B["x"].dtype)), -1), torch.rand(len(h), device=self.dev)
        w, told = t[:, None, None], (torch.rand(len(h), 1, 1, device=self.dev) >= 0.1).float()
        who = torch.where(told[:, 0, 0] > 0, B["signer"], net.hidden)
        return x, net(h * told, *line, who, (memory[0] * told, *memory[1:]), (1 - w) * torch.randn_like(x) + w * x, t)[..., : POSE + 2].float()

    def _parts(self, clips: Clips, rng) -> np.ndarray:
        """the part of the training sentences that every clip belongs to"""
        names = sorted(set(clips.texts))
        part = dict(zip(names, rng.permutation(len(names)) % self.hparams["transport"]["folds"]))
        return np.array([part[clips.texts[i]] for i in clips.keep])

    def _strangers(self, clips: Clips, rng) -> list[tuple[Renderer, np.ndarray]]:
        """renderers, each with the clips whose sentences it has not seen; without folds only the renderer itself with all it has seen"""
        if not self.folds:
            return [(self.renderer, clips.keep)]
        part = self._parts(clips, rng)
        return [(net, clips.keep[part == k]) for k, net in enumerate(self.folds)]

    def _train_folds(self, family: list[tuple[Method, Clips]]) -> None:
        """renderers without one part of the sentences of every corpus each"""
        if self.folds:
            return
        folds, part = self.hparams["transport"]["folds"], [m._parts(c, np.random.default_rng(self.ctx.seed + 1)) for m, c in family]
        for k in range(folds):
            nets = self._train_renderers(family, [c.keep[p != k] for (_, c), p in zip(family, part)], 1 - 1 / folds, f"fold{k + 1}")
            for (m, _), net in zip(family, nets):
                m.folds = [*m.folds, net]

    def _pairs(self, clips: Clips) -> Clips:
        """every training clip as a renderer shows it that has not seen its sentence, and the reference on the time line of this rendering.
        The reference is taken without the shaking of the pose tracker, which the transport would learn to imitate."""
        hp, rng, rows = self.hparams["transport"], np.random.default_rng(self.ctx.seed + 1), []
        calm = clips.steady(hp["steady"])
        for net, ids in self._strangers(clips, rng):
            ids = ids[np.argsort(clips.len[ids])]
            for s in range(0, len(ids), hp["batch"]):
                rows += self._pair(net, calm, ids[s : s + hp["batch"]], rng)
        ids, x, ok, base, gone = zip(*rows)
        pairs = clips.moved(ids, x, ok, base=base, gone=gone)
        base, seen, k = pairs.more["base"], pairs.ok & (pairs.more["gone"] < 0.5), self.shapes.classes(pairs.x)
        for a, b in zip(pairs.off[:-1], pairs.off[1:]):  # the shape is decided before the transport, which must keep it: here, the right one
            q = settled(k[a:b], seen[a:b], hp["shape_window"], self.shapes.k)
            base[a:b] = self._formed(base[None, a:b], q[None], seen[None, a:b])[0]
        return pairs

    @torch.no_grad()
    def _law(self, clips: Clips, nets: list[tuple[Renderer, np.ndarray]], size: int = 3000) -> None:
        """what is decided must come up as often as in real signing: from renderings of training clips, a threshold per hand for being
        out of sight, and a price for every hand shape"""
        rng, P, C = np.random.default_rng(self.ctx.seed + 2), [], []
        for net, ids in nets:
            ids = rng.permutation(ids)[: size // len(nets)]
            ids = ids[np.argsort(clips.len[ids])]
            for q in np.array_split(ids, math.ceil(len(ids) / self.hparams["decode"]["batch"])):
                y, (*_, mask), p = self._drawn(net, [self._planned(clips, i, rng) for i in q], [clips.texts[i] for i in q], torch.as_tensor(clips.len[q], device=self.dev))
                P.append(y[mask][::4, POSE : POSE + 2].sigmoid()), C.append(p[mask][::4])
        p, gain, gone = torch.cat(P), torch.cat(C), 1 - clips.ok.float().mean(0)
        cut = torch.stack([torch.quantile(p[torch.linspace(0, len(p) - 1, min(len(p), 10**6)).long(), s], 1 - gone[s]) for s in (0, 1)])
        real = [torch.bincount(clips.shape[clips.ok[:, s], s], minlength=self.shapes.k).float() / clips.ok[:, s].sum() for s in (0, 1)]
        seen = p <= cut
        self.law = dict(cut=cut, price=torch.stack([prices(gain[seen[:, s], s], real[s]) for s in (0, 1)]))
        off = lambda k, s: f"{(torch.bincount(k[seen[:, s], s], minlength=self.shapes.k) / seen[:, s].sum() - real[s]).abs().sum() / 2:.1%}"  # noqa: E731
        first, fair = gain.argmax(-1), (gain - self.law["price"]).argmax(-1)
        self.log(f"a hand is out of sight above {cut[0]:.2f} (left) and {cut[1]:.2f} (right); of the likeliest shapes {off(first, 0)} and {off(first, 1)} are too many of a kind, with prices {off(fair, 0)} and {off(fair, 1)}")

    def _planned(self, clips: Clips, i: int, rng) -> list[str]:
        """the plan of a training clip: that of a planner that has not seen it for some, if there is one"""
        t = clips.texts[i]
        return self.unseen[t] if self.unseen.get(t) and rng.random() < self.hparams["renderer"]["predicted_plans"] else [q[0] for q in clips.items[i][1:-1]]

    @torch.no_grad()
    def _pair(self, net: Renderer, clips: Clips, ids: np.ndarray, rng) -> list[tuple]:
        """per clip: index, reference on the time line of the rendering, hand seen, rendering, hand lost"""
        B, texts = clips.batch(ids, rng, stretch=0.0), [clips.texts[i] for i in ids]
        x, gone, *_ = self._render(net, [self._planned(clips, i, rng) for i in ids], texts, B["frames"])
        y, n = to_time_line(self._joints, x, B), B["frames"].tolist()
        ref, ok, x, gone = (v.cpu() for v in (y["x"], y["ok"], x, gone))  # a large corpus does not fit twice on the GPU
        return [(i, ref[b, : n[b]], ok[b, : n[b]], x[b, : n[b]], gone[b, : n[b]]) for b, i in enumerate(ids)]

    def _new_transport(self) -> Transport:
        hp = self.hparams["transport"]
        return Transport(hp["width"], hp["layers"], hp["heads"], hp["window"], self.hparams["renderer"]["dropout"], hp["told"]).to(self.dev)

    def _start(self, base: Tensor, gen=None) -> Tensor:
        """noise at the start of the transport; a flow that is told the rendering (ablation) starts from nothing else"""
        noise = torch.randn(base.shape, device=self.dev, generator=gen)
        return noise if self.hparams["transport"]["told"] else self.hparams["transport"]["start"] * self.sigma * noise

    def _train_transport(self, pairs: Clips) -> None:
        hp, rng = self.hparams["transport"], np.random.default_rng(self.ctx.seed + 1)
        self.sigma = spread(pairs.more["base"], pairs.x, pairs.ok)
        net, ema = self._new_transport(), self._new_transport()
        ema.load_state_dict(net.state_dict())
        steps, t0, seen = [self._optimiser(s, hp, hp["steps"]) for s in net.streams], time.time(), []
        for it, ids in zip(range(1, hp["steps"] + 1), buckets(pairs, hp["batch"], rng)):
            B = pairs.batch(ids, rng)
            x, base = B["x"], B["base"]
            start = self._start(base) + (0 if hp["told"] else base)
            t = levels(len(x), x.shape[1] // 2, hp["second"], x.device)
            w = t.repeat_interleave(2, 1)[..., None]
            for k, (s, step) in enumerate(zip(net.streams, steps)):  # each with the other part of the body taken from the reference
                x1 = x.clone()
                with self._amp():
                    x1[..., s.keep] = s((1 - w) * start + w * x, B["gone"].round(), B["mask"], t, base if hp["told"] else None).to(x.dtype)
                L = transport_losses(self._joints, x1, B, B["mask"], self.sigma)
                step(sum(hp["weights"][q] * v for q, v in L.items()), it)
                seen.append({f"{q}_fingers" if k else q: v.detach() for q, v in L.items()})
            ema_update(ema, net, it)
            if it % 250 == 0 or it == hp["steps"]:
                self.ctx.log_metrics({f"transport/{q}": float(torch.stack([d[q] for d in seen if q in d]).mean()) for q in {q for d in seen for q in d}} | {"transport/it_per_s": it / (time.time() - t0)}, step=it)
                seen = []
        self.transport = ema.eval().requires_grad_(False)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, inputs: list[dict]) -> list[np.ndarray]:
        texts, plans = [x["text"] for x in inputs], self._plan(inputs)
        frames = self.length(self.words.summary(texts))
        out = self.generate(plans, texts, frames)
        (self.ctx.run_dir / "plans.json").write_text(json.dumps([dict(name=x["name"], text=x["text"], signs=g, frames=n) for x, g, n in zip(inputs, plans, frames)], ensure_ascii=False))
        np.savez_compressed(self.ctx.run_dir / "predictions.npz", **{x["name"].replace("/", "__"): y for x, y in zip(inputs, out)})
        return out

    def _plan(self, inputs: list[dict]) -> list[list[str]]:
        """signs of every sentence, from the sentence alone; those of the validation sentences were stored when the planner was made"""
        missing = [x for x in inputs if x["name"] not in self.plans]
        if missing:
            self.planner = self.planner or SignPlanner.load(self.folder, self.dev, self.log)
            self.plans |= {x["name"]: q for x, q in zip(missing, self.planner([x["text"] for x in missing]))}
        return [self.plans[x["name"]] or [""] for x in inputs]  # "" = a sign that nobody knows

    @torch.no_grad()
    def generate(self, plans: list[list[str]], texts: list[str], frames: list[int]) -> list[np.ndarray]:
        """plans, sentences and clip lengths -> motion [n,133] each"""
        hp, out = self.hparams["decode"], [None] * len(texts)
        gen, order = torch.Generator(self.dev).manual_seed(int(hp["seed"])), np.argsort(frames, kind="stable")
        for s in range(0, len(order), hp["batch"]):
            ids = order[s : s + hp["batch"]]
            n = [frames[i] for i in ids]
            told = [plans[i] for i in ids], [texts[i] for i in ids], torch.tensor(n, device=self.dev), gen
            if self.hparams["renderer"]["draw"]:
                x, gone = self._sampled(self.renderer, *told)
            else:
                x, gone, (*_, sign, mask), p = self._render(self.renderer, *told)
                x = self._formed(x, self._chosen(p, sign, gen), mask[..., None] & (gone < 0.5))
                if self.transport and hp["steps"]:
                    x = self._carried(x, gone, mask, gen)
            for i, y in zip(ids, export(x, gone, n, self.flat)):
                out[i] = y
        return out

    def _render(self, net: Renderer, plans: list[list[str]], texts: list[str], n: Tensor, gen=None):
        """plans on n frames each -> pose [B,T,133] with the arms at rest decided, hand out of sight [B,T,2], time line, probabilities of
        the hand shapes [B,T,2,K]"""
        y, line, p = self._drawn(net, plans, texts, n, gen)
        cut = self.hparams["decode"]["cut"]
        x, gone = settle(y, line[3], self.flat, self.law["cut"] if cut == "law" else cut)
        return x, gone, line, p

    def _drawn(self, net: Renderer, plans: list[list[str]], texts: list[str], n: Tensor, gen=None):
        """clear signs by the mean signer -> output of the network, time line (see `layout`), probabilities of the hand shapes"""
        (g, clear, item), size, w = self._fill(plans), len(plans), torch.tensor(self.share**0.5, dtype=torch.float32)
        if self.hparams["decode"]["signer"] == "mean" or gen is None:  # one after the other, on one time line; rare signers count more than their clips
            who, w = [torch.full((size,), k, device=self.dev) for k in range(len(w))], (w / w.sum()).tolist()
        else:  # one signer for every sentence
            who, w = [torch.multinomial(w.to(self.dev), size, replacement=True, generator=gen)], [1.0]
        with self._amp():
            memory, meaning = self._read(net, texts, plans, n)
            h, ld = zip(*(net.encode(g, clear, torch.zeros_like(clear), item, k, meaning) for k in who))
            line = layout(sum(a * d.float() for a, d in zip(w, ld)), item, n, (int(n.max()) + 3) // 4 * 4)
            y, score = zip(*(net.split(net(q, *line, k, memory).float()) for q, k in zip(h, who)))
        return restore(list(y), w, line[3]), line, sum(a * q.softmax(-1) for a, q in zip(w, score))

    def _sampled(self, net: Renderer, plans: list[list[str]], texts: list[str], n: Tensor, gen) -> tuple[Tensor, Tensor]:
        """ablation `draw`: one motion [B,T,133] of every sentence from noise, and where the hands are out of sight. The signer is not told"""
        (g, clear, item), who, w = self._fill(plans), torch.full((len(plans),), net.hidden, device=self.dev), self.hparams["decode"]["guide"]
        with self._amp():
            memory, meaning = self._read(net, texts, plans, n)
            h, ld = net.encode(g, clear, torch.zeros_like(clear), item, who, meaning)
            line = layout(ld, item, n, (int(n.max()) + 3) // 4 * 4)

            def end(x, gone, mask, t, base):
                y = net(h, *line, who, memory, x, t)[..., : POSE + 2].float()
                if w == 1:
                    return y
                blind = net(h * 0, *line, who, (memory[0] * 0, *memory[1:]), x, t)[..., : POSE + 2].float()
                return blind + w * (y - blind)

            noise = torch.randn((*line[3].shape, POSE + 2), device=self.dev, generator=gen)
            x = carry(end, torch.zeros_like(noise), noise[..., :2] * 0, line[3], noise, self.hparams["decode"]["steps"])
        return x[..., :POSE], (x[..., POSE:] > 0).float()

    def _chosen(self, p: Tensor, sign: Tensor, gen) -> Tensor:
        """probabilities of the hand shapes [B,T,2,K], index of the sign of every frame [B,T] -> one shape per frame and hand"""
        how = self.hparams["decode"]["choose"]
        if how == "draw":  # as often as it is probable, with one stroke of luck per sign and hand
            u = torch.rand(len(p), int(sign.max()) + 1, 2, self.shapes.k, device=self.dev, generator=gen).clamp(1e-9, 1 - 1e-6)
            return (p.clamp_min(1e-9).log() - (-u.log()).log()[torch.arange(len(p), device=self.dev)[:, None], sign]).argmax(-1)
        return (p - self.law["price"][None, None] if how == "law" else p).argmax(-1)

    def _formed(self, x: Tensor, shape: Tensor, seen: Tensor) -> Tensor:
        """x with the fingers of the hands that are seen [B,T,2] moved towards these real hand shapes [B,T,2]"""
        w = self.hparams["decode"]["shape"] * seen.float().repeat_interleave(45, -1)
        return torch.cat((x[..., :30], torch.lerp(x[..., 30:120], self.shapes.fingers(shape, seen), w), x[..., 120:]), -1)

    def _carried(self, x: Tensor, gone: Tensor, mask: Tensor, gen) -> Tensor:
        hp, free = self.hparams["decode"], None
        noise = self._start(x, gen)
        with self._amp():
            if hp["meet"] and hp["hold"]:  # do the hands meet if only the mean posture is held?
                free = meeting(self._joints, carry(self.transport, x, gone, mask, noise, hp["steps"], 0.0), mask, *hp["meet"])
            return carry(self.transport, x, gone, mask, noise, hp["steps"], hp["hold"], free)

    # ------------------------------------------------------------------ checkpoints
    def save(self) -> None:
        """corpora that have learned together get a folder each, with the shared layers in every one"""
        for m in (self, *self.others):
            f = self.ctx.ckpt_dir / m.corpus if self.others else self.ctx.ckpt_dir
            f.mkdir(exist_ok=True)
            torch.save(dict(renderer=m.renderer.state_dict(), transport=m.transport.state_dict() if m.transport else None, sigma=m.sigma if m.transport else None,
                            vocab=m.vocab, signers=m.signers, share=m.share, levels=getattr(m, "levels", None), law={k: v.cpu() for k, v in m.law.items()}, corpus=m.corpus, length=vars(m.length), shapes=m.shapes.state(), folder=str(m.folder.relative_to(PROJECT_ROOT))),
                       f / "model.pt")
            if m.folds:  # to learn another transport for the same renderer (`again`)
                torch.save([net.state_dict() for net in m.folds], f / "folds.pt")

    def load(self, ckpt_dir) -> None:
        own = Path(ckpt_dir) / self.cfg["data"]["source"]
        ckpt_dir = own if own.exists() else Path(ckpt_dir)
        d = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
        self._setup(d["corpus"])
        self.vocab, self.signers, self.share, self.levels, self.length = d["vocab"], d["signers"], d["share"], d["levels"], ClipLength()
        self.law = {k: v.to(self.dev) for k, v in d["law"].items()}
        vars(self.length).update(d["length"])
        self.shapes = HandShapes(self._joints, state=d["shapes"], device=self.dev)
        self.renderer = self._network().eval().requires_grad_(False)
        self.renderer.load_state_dict(d["renderer"])
        if d["transport"] and not self.hparams["again"]:  # one that is learned again may have another shape
            self.transport, self.sigma = self._new_transport().eval().requires_grad_(False), d["sigma"].to(self.dev)
            self.transport.load_state_dict(d["transport"])
        if self.hparams["again"] and (ckpt_dir / "folds.pt").exists():
            for w in torch.load(ckpt_dir / "folds.pt", map_location="cpu"):
                self.folds = [*self.folds, self._network().eval().requires_grad_(False)]
                self.folds[-1].load_state_dict(w)
