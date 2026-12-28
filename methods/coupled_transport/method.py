"""Coupled Transport: Calibrated Kinematic Rendering + Coupled No-Leak Posterior-Mean Transport."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from slp.data import Split
from slp.evaluation.smplx_fk import soke_stats
from slp.method import BaseMethod
from slp.paths import PROJECT_ROOT
from slp.planning import LANGUAGE, SignPlanner
from slp.planning.sentence import Sentences
from slp.skeleton_fk import SkeletonFK
from torch import Tensor, nn
from torch.nn import functional as F

from .clips import END, START, Clips, buckets, signers
from .hands import HandShapes, gate_weight, prices
from .layers import ema_update
from .length import ClipLength
from .losses import render_losses, transport_losses
from .renderer import POSE, PoseCodec, Renderer, export, layout, restore, settle, to_soke_pack
from .transport import CoupledTransport, carry, levels, meeting, smooth_noise, spread, to_time_line

WRIST_SMPLX = (20, 21)


def clearness(z):
    return np.clip((np.asarray(z, np.float32) + 2) / 8, 0.02, 1.0)


class Method(BaseMethod):
    renderer: Renderer | None = None
    transport: CoupledTransport | None = None
    vocab: list[str] | None = None
    shapes: HandShapes | None = None
    length: ClipLength | None = None
    codec: PoseCodec | None = None
    law: dict[str, Tensor] = {}
    folds: list[Renderer] = []

    def _setup(self, corpus: str) -> None:
        hp = self.hparams
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if hp["device"] == "auto" else hp["device"]
        self.corpus, self.log = corpus, self.ctx.logger.info
        self.fk = SkeletonFK().to(self.dev).eval().requires_grad_(False)
        mean, std = (torch.from_numpy(v).to(self.dev) for v in soke_stats())
        self.unnormalise = lambda x: x * std + mean
        self.flat = -mean / std
        self.codec = PoseCodec(mean, std, self.fk.hand_mean).to(self.dev) if hp["renderer"]["repr"] == "6d" else None
        self.words = Sentences(hp["language_model"], LANGUAGE[corpus], self.dev)
        self.folder = PROJECT_ROOT / hp["plans"].format(corpus=corpus)
        self.words.asks = json.loads((self.folder / "sign_planner.json").read_text())["asks"]
        self.planner: SignPlanner | None = None
        self.plans: dict[str, list[str]] = {}

    def _kinematics(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """SOKE [...,133] -> body [...,12,3], hands [...,2,21,3], global wrist rotmats [...,2,3,3]."""
        with torch.autocast(torch.device(self.dev).type, enabled=False):
            raw = x.float() * self.fk.feat_std + self.fk.feat_mean
            aa = raw[..., :123].reshape(*raw.shape[:-1], 41, 3) + self.fk.hand_mean
            from slp import geometry as G
            p = self.fk(G.aa_to_matrix(aa), raw[..., 123:133], return_transforms=True)
        hands = torch.stack([p[k] - p[k][..., :1, :] for k in ("lhand", "rhand")], -3)
        wrists = p["joint_rotations"][..., WRIST_SMPLX, :, :]
        return p["body"] - p["pelvis"][..., None, :], hands, wrists

    def _kinematics_rot(self, rotmats: Tensor, raw_expr: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Physical rotmats [...,41,3,3] + raw expr [...,10] -> body, hands, global wrist rotmats."""
        with torch.autocast(torch.device(self.dev).type, enabled=False):
            p = self.fk(rotmats.float(), raw_expr.float(), return_transforms=True)
        hands = torch.stack([p[k] - p[k][..., :1, :] for k in ("lhand", "rhand")], -3)
        wrists = p["joint_rotations"][..., WRIST_SMPLX, :, :]
        return p["body"] - p["pelvis"][..., None, :], hands, wrists

    def _joints(self, x: Tensor) -> tuple[Tensor, Tensor]:
        b, h, _ = self._kinematics(x)
        return b, h

    def _amp(self):
        return torch.autocast(torch.device(self.dev).type, torch.bfloat16, enabled=torch.device(self.dev).type == "cuda")

    # ------------------------------------------------------------------ training
    def fit(self, train: Split, val: Split) -> None:
        hp, corpus = self.hparams, self.cfg["data"]["source"]
        if hp["renderer"]["draw"] and hp["transport"]:
            raise ValueError("a motion that is drawn is the result: set method.transport to null")
        if hp["trained"]:
            self.load(PROJECT_ROOT / hp["trained"] / "checkpoints")
            self.log(f"networks of {hp['trained']}")
        elif hp["init_renderer"]:
            self._load_renderer_only(PROJECT_ROOT / hp["init_renderer"] / "checkpoints")
            self.log(f"frozen renderer + folds of {hp['init_renderer']}")
        else:
            self._setup(corpus)
        if hp["again"] or (not hp["trained"]):
            torch.backends.cuda.matmul.allow_tf32 = True
            self._train(train)
        self.plans = dict(zip([x["name"] for x in val.inputs], json.loads((self.folder / "plans.json").read_text())["val"], strict=True))

    def _train(self, train: Split) -> None:
        hp, clips = self.hparams, self._prepare(train)
        if not self.renderer:
            self.renderer = self._train_renderer(clips)
        if hp["transport"]:
            self._train_folds(clips)
        if not hp["renderer"]["draw"] and not self.law:
            self._law(clips, self._strangers(clips, np.random.default_rng(self.ctx.seed + 1)))
        if hp["transport"]:
            self._train_transport(self._pairs(clips))

    def _prepare(self, train: Split) -> Clips:
        hp = self.hparams
        n = min(len(train), hp["debug_limit"] or len(train))
        names, texts = ([train.inputs[i][k] for i in range(n)] for k in ("name", "text"))
        who = signers(self.corpus, names, PROJECT_ROOT / self.cfg["data"]["root"]) if hp["told"]["signer"] else ["?"] * n
        clips = Clips([train.targets[i] for i in range(n)], texts, who, self._kinematics, self.unnormalise, self.dev)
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
        z = json.loads((self.folder / "evidence.json").read_text())
        z, seen = [z[n] for n in names], {}
        for q, w in zip(z, windows):
            for (g, *_), v in zip(w, q, strict=True):
                seen.setdefault(g, []).append(v)
        if not getattr(self, "levels", None):
            self.levels = {}
            for kind, least in (("signed", 2.0), ("usual", -math.inf)):
                found = {g: [x for x in v if x > least] for g, v in seen.items()}
                mean = float(np.mean([x for v in found.values() for x in v]))
                self.levels[kind] = {g: float(clearness((sum(v) + 5 * mean) / (len(v) + 5))) for g, v in found.items() if v} | {None: float(clearness(mean))}
            self.log(f"clear signs are asked for: {self.levels['signed'][None]:.2f} on average, {self.levels['usual'][None]:.2f} is usual")
        return [clearness(q).tolist() for q in z]

    def _fill(self, plans: list[list[str]], size: int = 0) -> tuple[Tensor, Tensor, Tensor]:
        index, unknown = {g: k for k, g in enumerate(self.vocab)}, len(self.vocab)
        level = self.levels["signed" if self.hparams["decode"]["clear"] else "usual"] if self.hparams["told"]["evidence"] else {None: 1.0}
        size = max(size, max(map(len, plans)) + 2)
        i, c, m = np.full((len(plans), size), unknown), np.zeros((len(plans), size), np.float32), np.zeros((len(plans), size), bool)
        for b, g in enumerate(plans):
            i[b, : len(g) + 2] = [index[START], *(index.get(z, unknown) for z in g), index[END]]
            c[b, : len(g) + 2], m[b, : len(g) + 2] = [1.0, *(level.get(z, level[None]) for z in g), 1.0], True
        return tuple(torch.from_numpy(z).to(self.dev) for z in (i, c, m))

    def _inputs(self, clips: Clips, ids, rng) -> dict:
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
        a, e, i, _ = layout(ld.detach(), B["item"], B["frames"], B["own"].shape[1])
        return [torch.where(B["guess"][:, None], u, v) for u, v in ((a, B["a"]), (e, B["e"]), (i, B["own"]))] + [B["mask"]]

    def _optimiser(self, net: nn.Module, hp: dict, steps: int):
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
        return Renderer(
            len(self.vocab), self.words.width, len(self.signers), hp["width"], hp["layers"], hp["heads"],
            hp["dropout"], hp["shapes"], hp["read"], hp["draw"], hp["repr"], hp["factored_head"],
        ).to(self.dev)

    def _read(self, net: Renderer, texts: list[str], plans: list[list[str]], frames: Tensor, hide: float = 0.0):
        t, m, own = self.words(texts, plans)
        if hide:
            m = m & ((torch.rand(m.shape, device=self.dev) >= hide) | (torch.arange(m.shape[1], device=self.dev) == 0))
        return net.read(t, m, frames, own)

    def _train_renderer(self, clips: Clips, ids: np.ndarray | None = None, part: float = 1.0, name: str = "render") -> Renderer:
        hp, rng, ids = self.hparams["renderer"], np.random.default_rng(self.ctx.seed), clips.keep if ids is None else ids
        steps = round(part * max(hp["steps"], hp["passes"] * len(clips.keep) / hp["batch"]))
        net, ema = self._network(), self._network()
        ema.load_state_dict(net.state_dict())
        step, w, t0, seen = self._optimiser(net, hp, steps), hp["weights"], time.time(), []
        draw = buckets(clips, hp["batch"], rng, ids)
        for it in range(1, steps + 1):
            L = self._renderer_losses(net, clips, next(draw), rng)
            step(sum(w.get(q, 0.0) * v for q, v in L.items()), it)
            ema_update(ema, net, it, last=it - round((1 - hp["average"]) * steps))
            seen.append(torch.stack([v.detach() for v in L.values()]))
            if it % 250 == 0 or it == steps:
                self.ctx.log_metrics({f"{name}/{q}": v for q, v in zip(L, torch.stack(seen).mean(0).tolist())} | {f"{name}/it_per_s": it / (time.time() - t0)}, step=it)
                seen = []
        return ema.eval().requires_grad_(False)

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
            L = transport_losses(self._kinematics, y[..., :POSE], B, B["mask"], 1.0) | dict(state=((y - x)[..., POSE:] ** 2)[B["mask"]].mean())
        else:
            L = render_losses(self._kinematics, y, B, self.flat, shape, self.codec, self._kinematics_rot, hp["hand_joint_weight"])
        real = (B["item"] & ~B["guess"][:, None]).float()
        L["duration"] = (F.smooth_l1_loss(ld.float(), (B["e"] - B["a"]).clamp_min(1).float().log(), reduction="none") * real).sum() / real.sum().clamp_min(1)
        return L

    def _one_step(self, net: Renderer, h: Tensor, line, memory, B: dict) -> tuple[Tensor, Tensor]:
        x, t = torch.cat((B["x"], 1 - 2 * B["ok"].to(B["x"].dtype)), -1), torch.rand(len(h), device=self.dev)
        w, told = t[:, None, None], (torch.rand(len(h), 1, 1, device=self.dev) >= 0.1).float()
        who = torch.where(told[:, 0, 0] > 0, B["signer"], net.hidden)
        return x, net(h * told, *line, who, (memory[0] * told, *memory[1:]), (1 - w) * torch.randn_like(x) + w * x, t)[..., : POSE + 2].float()

    def _parts(self, clips: Clips, rng) -> np.ndarray:
        names = sorted(set(clips.texts))
        part = dict(zip(names, rng.permutation(len(names)) % self.hparams["transport"]["folds"]))
        return np.array([part[clips.texts[i]] for i in clips.keep])

    def _strangers(self, clips: Clips, rng) -> list[tuple[Renderer, np.ndarray]]:
        if not self.folds:
            return [(self.renderer, clips.keep)]
        part = self._parts(clips, rng)
        return [(net, clips.keep[part == k]) for k, net in enumerate(self.folds)]

    def _train_folds(self, clips: Clips) -> None:
        if self.folds:
            return
        folds = self.hparams["transport"]["folds"]
        part = self._parts(clips, np.random.default_rng(self.ctx.seed + 1))
        for k in range(folds):
            self.folds = [*self.folds, self._train_renderer(clips, clips.keep[part != k], 1 - 1 / folds, f"fold{k + 1}")]

    @torch.no_grad()
    def _law(self, clips: Clips, nets: list[tuple[Renderer, np.ndarray]], size: int = 3000) -> None:
        rng, P, C = np.random.default_rng(self.ctx.seed + 2), [], []
        for net, ids in nets:
            ids = rng.permutation(ids)[: size // len(nets)]
            ids = ids[np.argsort(clips.len[ids])]
            for q in np.array_split(ids, math.ceil(len(ids) / self.hparams["decode"]["batch"])):
                y_soke, (*_, mask), p = self._drawn(net, [self._planned(clips, i, rng) for i in q], [clips.texts[i] for i in q], torch.as_tensor(clips.len[q], device=self.dev))
                P.append(y_soke[mask][::4, POSE : POSE + 2].sigmoid()), C.append(p[mask][::4])
        p, gain, gone = torch.cat(P), torch.cat(C), 1 - clips.ok.float().mean(0)
        cut = torch.stack([torch.quantile(p[torch.linspace(0, len(p) - 1, min(len(p), 10**6)).long(), s], 1 - gone[s]) for s in (0, 1)])
        real = [torch.bincount(clips.shape[clips.ok[:, s], s], minlength=self.shapes.k).float() / clips.ok[:, s].sum() for s in (0, 1)]
        seen = p <= cut
        self.law = dict(cut=cut, price=torch.stack([prices(gain[seen[:, s], s], real[s]) for s in (0, 1)]))
        off = lambda k, s: f"{(torch.bincount(k[seen[:, s], s], minlength=self.shapes.k) / seen[:, s].sum() - real[s]).abs().sum() / 2:.1%}"  # noqa: E731
        first, fair = gain.argmax(-1), (gain - self.law["price"]).argmax(-1)
        self.log(f"OOF law: cut L={cut[0]:.2f} R={cut[1]:.2f}; TV(top)={off(first, 0)}/{off(first, 1)}, TV(prices)={off(fair, 0)}/{off(fair, 1)}")

    def _planned(self, clips: Clips, i: int, rng) -> list[str]:
        t = clips.texts[i]
        return self.unseen[t] if self.unseen.get(t) and rng.random() < self.hparams["renderer"]["predicted_plans"] else [q[0] for q in clips.items[i][1:-1]]

    @torch.no_grad()
    def _pair(self, net: Renderer, clips: Clips, ids: np.ndarray, rng, gen: torch.Generator) -> list[tuple]:
        """OOF rendering (with OOF confidence-gated shape decision unless `gt_leak=true`) + warped real clip."""
        B, texts = clips.batch(ids, rng, stretch=0.0), [clips.texts[i] for i in ids]
        x, gone, (*_, sign, mask), p = self._render(net, [self._planned(clips, i, rng) for i in ids], texts, B["frames"])
        if not self.hparams["transport"]["gt_leak"]:
            x = self._formed(x, self._chosen(p, sign, gen), mask[..., None] & (gone < 0.5), p)
        y, n = to_time_line(self._kinematics, x, B), B["frames"].tolist()
        ref, ok, x, gone = (v.cpu() for v in (y["x"], y["ok"], x, gone))
        return [(i, ref[b, : n[b]], ok[b, : n[b]], x[b, : n[b]], gone[b, : n[b]]) for b, i in enumerate(ids)]

    def _pairs(self, clips: Clips) -> Clips:
        hp, rng = self.hparams["transport"], np.random.default_rng(self.ctx.seed + 1)
        gen = torch.Generator(self.dev).manual_seed(self.ctx.seed + 3)
        calm, rows = clips.steady(hp["steady"]), []
        for net, ids in self._strangers(clips, rng):
            ids = ids[np.argsort(clips.len[ids])]
            for s in range(0, len(ids), hp["batch"]):
                rows += self._pair(net, calm, ids[s : s + hp["batch"]], rng, gen)
        ids, x, ok, base, gone = zip(*rows)
        pairs = clips.moved(ids, x, ok, base=base, gone=gone)
        if hp["gt_leak"]:  # ablation control only: DAT's oracle GT-shape injection
            base, seen, k = pairs.more["base"], pairs.ok & (pairs.more["gone"] < 0.5), self.shapes.classes(pairs.x)
            for a, b in zip(pairs.off[:-1], pairs.off[1:]):
                base[a:b] = self._formed(base[None, a:b], k[None, a:b], seen[None, a:b], None)[0]
        return pairs

    def _new_transport(self) -> CoupledTransport:
        hp = self.hparams["transport"]
        return CoupledTransport(hp["width"], hp["layers"], hp["heads"], hp["window"], self.hparams["renderer"]["dropout"], hp["told"], hp["coupled"]).to(self.dev)

    def _start(self, base: Tensor, gen=None) -> Tensor:
        hp = self.hparams["transport"]
        noise = smooth_noise(base.shape, hp["noise_smooth"], self.dev, gen)
        return noise if hp["told"] else hp["start"] * self.sigma * noise

    def _train_transport(self, pairs: Clips) -> None:
        hp, rng = self.hparams["transport"], np.random.default_rng(self.ctx.seed + 1)
        self.sigma = spread(pairs.more["base"], pairs.x, pairs.ok)
        net, ema = self._new_transport(), self._new_transport()
        ema.load_state_dict(net.state_dict())
        step, w_loss, t0, seen = self._optimiser(net, hp, hp["steps"]), hp["weights"], time.time(), []
        for it, ids in zip(range(1, hp["steps"] + 1), buckets(pairs, hp["batch"], rng)):
            B = pairs.batch(ids, rng)
            x, base = B["x"], B["base"]
            start = self._start(base) + (0 if hp["told"] else base)
            t = levels(len(x), x.shape[1] // 2, hp["second"], x.device)
            w = t.repeat_interleave(2, 1)[..., None]
            with self._amp():
                x1 = net((1 - w) * start + w * x, B["gone"], B["mask"], t, base if hp["told"] else None).to(x.dtype)
            L = transport_losses(self._kinematics, x1, B, B["mask"], self.sigma)
            step(sum(w_loss.get(q, 0.0) * v for q, v in L.items()), it)
            ema_update(ema, net, it)
            seen.append(torch.stack([v.detach() for v in L.values()]))
            if it % 250 == 0 or it == hp["steps"]:
                self.ctx.log_metrics({f"transport/{q}": v for q, v in zip(L, torch.stack(seen).mean(0).tolist())} | {"transport/it_per_s": it / (time.time() - t0)}, step=it)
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
        missing = [x for x in inputs if x["name"] not in self.plans]
        if missing:
            self.planner = self.planner or SignPlanner.load(self.folder, self.dev, self.log)
            self.plans |= {x["name"]: q for x, q in zip(missing, self.planner([x["text"] for x in missing]))}
        return [self.plans[x["name"]] or [""] for x in inputs]

    @torch.no_grad()
    def generate(self, plans: list[list[str]], texts: list[str], frames: list[int]) -> list[np.ndarray]:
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
                x = self._formed(x, self._chosen(p, sign, gen), mask[..., None] & (gone < 0.5), p)
                if self.transport and hp["steps"]:
                    x = self._carried(x, gone, mask, gen)
            for i, y in zip(ids, export(x, gone, n, self.flat)):
                out[i] = y
        return out

    def _render(self, net: Renderer, plans: list[list[str]], texts: list[str], n: Tensor, gen=None):
        y_soke, line, p = self._drawn(net, plans, texts, n, gen)
        cut = self.hparams["decode"]["cut"]
        x, gone = settle(y_soke, line[3], self.flat, self.law["cut"] if cut == "law" else cut)
        return x, gone, line, p

    def _drawn(self, net: Renderer, plans: list[list[str]], texts: list[str], n: Tensor, gen=None):
        (g, clear, item), size, w = self._fill(plans), len(plans), torch.tensor(self.share**0.5, dtype=torch.float32)
        if self.hparams["decode"]["signer"] == "mean" or gen is None:
            who, w = [torch.full((size,), k, device=self.dev) for k in range(len(w))], (w / w.sum()).tolist()
        else:
            who, w = [torch.multinomial(w.to(self.dev), size, replacement=True, generator=gen)], [1.0]
        with self._amp():
            memory, meaning = self._read(net, texts, plans, n)
            h, ld = zip(*(net.encode(g, clear, torch.zeros_like(clear), item, k, meaning) for k in who))
            line = layout(sum(a * d.float() for a, d in zip(w, ld)), item, n, (int(n.max()) + 3) // 4 * 4)
            y, score = zip(*(net.split(net(q, *line, k, memory).float()) for q, k in zip(h, who)))
        # Average across signers in 6D space (if repr == 6d) before projecting onto SO(3)
        y_restored = restore(list(y), w, line[3], pose_dim=net.pose_dim)
        return to_soke_pack(y_restored, self.codec), line, sum(a * q.softmax(-1) for a, q in zip(w, score))

    def _sampled(self, net: Renderer, plans: list[list[str]], texts: list[str], n: Tensor, gen) -> tuple[Tensor, Tensor]:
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
        how = self.hparams["decode"]["choose"]
        if how == "draw":
            u = torch.rand(len(p), int(sign.max()) + 1, 2, self.shapes.k, device=self.dev, generator=gen).clamp(1e-9, 1 - 1e-6)
            return (p.clamp_min(1e-9).log() - (-u.log()).log()[torch.arange(len(p), device=self.dev)[:, None], sign]).argmax(-1)
        return (p - self.law["price"][None, None] if how == "law" else p).argmax(-1)

    def _formed(self, x: Tensor, shape: Tensor, seen: Tensor, p: Tensor | None = None) -> Tensor:
        hp = self.hparams["decode"]
        w = gate_weight(p, seen, hp["gate"], hp["shape"], hp["shape_scale"], hp["shape_max"])
        w = w.repeat_interleave(45, -1)
        return torch.cat((x[..., :30], torch.lerp(x[..., 30:120], self.shapes.fingers(shape, seen, hp["shape_smooth"]), w), x[..., 120:]), -1)

    def _carried(self, x: Tensor, gone: Tensor, mask: Tensor, gen) -> Tensor:
        hp, free = self.hparams["decode"], None
        noise = self._start(x, gen)
        with self._amp():
            if hp["meet"] and hp["hold"]:
                free = meeting(self._kinematics, carry(self.transport, x, gone, mask, noise, hp["steps"], 0.0), mask, *hp["meet"])
            return carry(self.transport, x, gone, mask, noise, hp["steps"], hp["hold"], free)

    # ------------------------------------------------------------------ checkpoints
    def save(self) -> None:
        # Storage hygiene: decode-only runs reuse an existing checkpoint and never duplicate weights on disk.
        if self.hparams["trained"] and not self.hparams["again"]:
            (self.ctx.ckpt_dir / "checkpoint_ref.txt").write_text(f"{self.hparams['trained']}\n")
            return
        self.ctx.ckpt_dir.mkdir(exist_ok=True)
        torch.save(
            dict(
                renderer=self.renderer.state_dict(),
                transport=self.transport.state_dict() if self.transport else None,
                sigma=self.sigma if self.transport else None,
                vocab=self.vocab, signers=self.signers, share=self.share,
                levels=getattr(self, "levels", None),
                law={k: v.cpu() for k, v in self.law.items()},
                corpus=self.corpus, length=vars(self.length),
                shapes=self.shapes.state(),
                folder=str(self.folder.relative_to(PROJECT_ROOT)),
                renderer_cfg=dict(repr=self.hparams["renderer"]["repr"], factored_head=self.hparams["renderer"]["factored_head"]),
            ),
            self.ctx.ckpt_dir / "model.pt",
        )
        # Only save folds.pt if we trained them fresh (never duplicate folds.pt when initialized from another run).
        if self.folds and not self.hparams["init_renderer"] and not self.hparams["trained"]:
            torch.save([net.state_dict() for net in self.folds], self.ctx.ckpt_dir / "folds.pt")

    def _load_renderer_only(self, ckpt_dir: Path) -> None:
        """Load frozen renderer + OOF folds from a compatible checkpoint to isolate Stage-2 transport."""
        own = ckpt_dir / self.cfg["data"]["source"]
        ckpt_dir = own if own.exists() else ckpt_dir
        d = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
        rcfg = d.get("renderer_cfg", dict(repr="aa", factored_head=False))
        self.hparams["renderer"]["repr"] = rcfg["repr"]
        self.hparams["renderer"]["factored_head"] = rcfg["factored_head"]
        self._setup(d["corpus"])
        self.vocab, self.signers, self.share, self.levels, self.length = d["vocab"], d["signers"], d["share"], d["levels"], ClipLength()
        self.law = {k: v.to(self.dev) for k, v in d["law"].items()}
        vars(self.length).update(d["length"])
        self.shapes = HandShapes(self._joints, state=d["shapes"], device=self.dev)
        self.renderer = self._network().eval().requires_grad_(False)
        self.renderer.load_state_dict(d["renderer"])
        if (ckpt_dir / "folds.pt").exists():
            self.folds = []
            for w in torch.load(ckpt_dir / "folds.pt", map_location="cpu"):
                net = self._network().eval().requires_grad_(False)
                net.load_state_dict(w)
                self.folds.append(net)

    def load(self, ckpt_dir) -> None:
        ckpt_dir = Path(ckpt_dir)
        ref = ckpt_dir / "checkpoint_ref.txt"
        if ref.exists() and not (ckpt_dir / "model.pt").exists():
            ckpt_dir = PROJECT_ROOT / ref.read_text().strip() / "checkpoints"
        own = ckpt_dir / self.cfg["data"]["source"]
        ckpt_dir = own if own.exists() else ckpt_dir
        d = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
        rcfg = d.get("renderer_cfg", dict(repr="aa", factored_head=False))
        self.hparams["renderer"]["repr"] = rcfg["repr"]
        self.hparams["renderer"]["factored_head"] = rcfg["factored_head"]
        self._setup(d["corpus"])
        self.vocab, self.signers, self.share, self.levels, self.length = d["vocab"], d["signers"], d["share"], d["levels"], ClipLength()
        self.law = {k: v.to(self.dev) for k, v in d["law"].items()}
        vars(self.length).update(d["length"])
        self.shapes = HandShapes(self._joints, state=d["shapes"], device=self.dev)
        self.renderer = self._network().eval().requires_grad_(False)
        self.renderer.load_state_dict(d["renderer"])
        if d["transport"]:
            self.transport, self.sigma = self._new_transport().eval().requires_grad_(False), d["sigma"].to(self.dev)
            self.transport.load_state_dict(d["transport"])
        if self.hparams["again"] and (ckpt_dir / "folds.pt").exists():
            self.folds = []
            for w in torch.load(ckpt_dir / "folds.pt", map_location="cpu"):
                net = self._network().eval().requires_grad_(False)
                net.load_state_dict(w)
                self.folds.append(net)
