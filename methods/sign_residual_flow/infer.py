"""Sentence and plan -> motion, for a checkpoint of train.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .cascade import CascadeFlow
from .codec import KinemaCheremeCodec, LatentStandardizer
from .geometry import KinemaSMPLX
from .language import (
    DEFAULT_QWEN_PATH,
    Qwen3TokenizerAdapter,
    make_proprio_feedback_fn,
    sample_smooth_gp_noise,
    stable_seed,
)
from .model import SignAnchorFlow, layout, sign_levels
from .plans import SignBook
from .train import CORPORA, ROOT


class Generator:
    def __init__(self, path: str | Path, device: str = "cuda"):
        self.dev = torch.device(device)
        s = torch.load(path, map_location="cpu", weights_only=True)
        store = torch.load(ROOT / "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
        self.corpus, self.planned = s["corpus"], s["planned"]
        self.fk = KinemaSMPLX().to(self.dev).eval()
        self.codec = KinemaCheremeCodec(**store["codec_cfg"]).to(self.dev).eval()
        self.codec.load_state_dict(store["codec"])
        self.scale = LatentStandardizer(dim=self.codec.latent_dim).to(self.dev).eval()
        self.scale.load_state_dict(store["standardizer"])
        self.tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
        self.book = SignBook(s["names"], self.tok)
        self.share, self.sign_levels = s.get("share", []), s.get("sign_levels", False)
        if s.get("cascade"):
            net = CascadeFlow(len(self.book), order=s["cascade"], spread=s["spread"], blind=s.get("blind", False))
        else:
            net = SignAnchorFlow(len(self.book), signers=len(self.share), phases=s.get("phases", 0))
        self.net = net.to(self.dev).eval()
        lost = self.net.load_state_dict(s["net"], strict=False)
        assert not lost.unexpected_keys and all("embed_tokens" in k for k in lost.missing_keys)
        self.spread = s.get("spread", 1.0) if self.net.proto is not None else 1.0
        self.feel_prototype = s.get("feel_prototype", False)
        self.residual = s.get("residual", False)
        self.feel = make_proprio_feedback_fn(self.codec, self.scale, self.fk)

    @torch.no_grad()
    def __call__(self, inputs: list[dict], plans: list[list[str]] | None = None, borders: list[np.ndarray] | None = None, frames: list[int] | None = None,
                 noise: float = 1.0, batch: int = 32, crowd: int = 0, together: int = 6, bare: bool = False, stretch: float = 1.0) -> list[np.ndarray]:
        """plans: signs per sentence; borders: their fractions of the clip (default: told by the network); frames: given lengths;
        crowd: show the mean of the so many signers with most training clips (0 = nobody in particular);
        together: they share only so many first steps, the others are those of nobody in particular;
        stretch: factor on the clip lengths that the network tells, not on given `frames`;
        bare (cascade: the draft of the language model): show the prototypes themselves, without the flow"""
        out: list = [None] * len(inputs)
        most = [k + 1 for k in sorted(range(len(self.share)), key=lambda k: -self.share[k])[:crowd]]
        if crowd and together < 6:
            most = [0, *most]
        crowd = len(most)
        batch = max(1, batch // max(1, crowd))
        lang = CORPORA[self.corpus][1]
        for s in range(0, len(inputs), batch):
            ids = [i for i in range(s, min(s + batch, len(inputs))) for _ in range(max(1, crowd))]
            text, mask = self.tok.encode_batch([inputs[i]["text"] for i in ids], device=self.dev)
            lg = torch.full((len(ids),), lang, device=self.dev)
            by = torch.tensor(most * (len(ids) // crowd), device=self.dev) if crowd else torch.zeros_like(lg) if self.share else None
            with torch.autocast(self.dev.type, torch.bfloat16, enabled=self.dev.type == "cuda"):
                P = self.book.batch([plans[i] for i in ids], borders and [borders[i] for i in ids], self.dev) if self.planned else {}
                R = self.net.read(text, mask, lg, *(P[z] for z in ("sign", "pieces", "item") if self.planned), who=by)
                if crowd:  # one time line for all signers
                    for q in ("units", "log_len"):
                        if q in R:
                            R[q] = R[q].float().unflatten(0, (-1, crowd)).mean(1).repeat_interleave(crowd, 0)
                n = (stretch * R["units"].float()).round().long().clamp(10, 100) if frames is None else torch.tensor([round(frames[i] / 4) for i in ids], device=self.dev)
                tm = torch.arange(int(n.max()), device=self.dev)[None] < n[:, None]
                anchor = level = src = None
                if self.planned:
                    a, e = (P["cut"] * n[:, None, None]).unbind(-1) if borders else layout(R["log_len"], P["item"], tm)
                    anchor = self.net.anchors(R["state"], a, e, P["item"], tm)
                    level = sign_levels(a, e, P["item"], tm) if self.sign_levels else None
                    if self.net.proto is not None:
                        src = self.net.source(self.net.proto[P["sign"]], a, e, P["item"], tm)
                z = []
                for i, k in zip(ids, n.tolist()):
                    g = torch.Generator(self.dev).manual_seed(stable_seed(f"{self.corpus}:{inputs[i]['name']}"))
                    z.append(noise * sample_smooth_gp_noise((1, k, self.net.latent_dim), device=self.dev, ell=self.net.gp_ell, generator=g)[0])
                z = pad_sequence(z, batch_first=True)
                z = z if src is None else src + self.spread * z
                y = (src if src is not None else self.net.draft(text, mask, lg, tm, anchor)[1]) if bare else self.net.rollout(text, mask, lg, tm, z, anchor, self.feel, by, max(1, crowd), together, level, self.feel(src, tm) if self.feel_prototype else None, src if self.residual else None)
                x = self.codec.decode(self.scale.inverse(y, tm), tm, self.fk).pose_133.float().cpu().numpy()
            for i, q, k in zip(ids, x, n.tolist()):
                out[i] = q[: 4 * k].copy()
        return out
