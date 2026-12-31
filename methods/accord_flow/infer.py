"""Sentence and plan -> motion, for a checkpoint of train.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .codec import KinemaCheremeCodec, LatentStandardizer
from .data import CORPORA
from .geometry import KinemaSMPLX
from .language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter, make_proprio_feedback_fn, sample_smooth_gp_noise, stable_seed
from .model import AccordNetwork, layout
from .plans import SignBook
from .train import ROOT


class Generator:
    def __init__(self, path: str | Path, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = torch.load(path, map_location="cpu", weights_only=True)
        store = torch.load(ROOT / "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
        self.corpus = s["corpus"]
        self.fk = KinemaSMPLX().to(self.dev).eval()
        self.codec = KinemaCheremeCodec(**store["codec_cfg"]).to(self.dev).eval()
        self.codec.load_state_dict(store["codec"])
        self.scale = LatentStandardizer(dim=self.codec.latent_dim).to(self.dev).eval()
        self.scale.load_state_dict(store["standardizer"])
        self.tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
        self.book = SignBook(s["names"], self.tok)
        self.net = AccordNetwork(len(self.book), readings=s["readings"], phases=s["phases"]).to(self.dev).eval()
        lost = self.net.load_state_dict(s["net"], strict=False)
        assert not lost.unexpected_keys and all("embed_tokens" in k for k in lost.missing_keys)
        self.spread = s["spread"]
        self.feel = make_proprio_feedback_fn(self.codec, self.scale, self.fk)

    @torch.no_grad()
    def __call__(self, inputs: list[dict], plans: list[list[str]], frames: list[int] | None = None, batch: int = 32, stretch: float = 1.0,
                 readings: list[str] | None = None, hz: float | None = 1.0, agree: str = "each", show: str = "plan") -> list[np.ndarray]:
        """plans: signs per sentence; stretch: factor on the clip lengths that the network tells, not on given `frames` (diagnosis only);
        readings: which take part (default: all that were trained); hz, agree: see AccordNetwork.generate; show: the one that is decoded"""
        out: list = [None] * len(inputs)
        for s in range(0, len(inputs), batch):
            ids = list(range(s, min(s + batch, len(inputs))))
            text, mask = self.tok.encode_batch([inputs[i]["text"] for i in ids], device=self.dev)
            lang = torch.full((len(ids),), CORPORA[self.corpus][1], device=self.dev)
            with torch.autocast(self.dev.type, torch.bfloat16, enabled=self.dev.type == "cuda"):
                P = self.book.batch([plans[i] for i in ids], None, self.dev)
                R = self.net.read(text, mask, lang, P["sign"], P["pieces"], P["item"])
                n = (stretch * R["units"].float()).round().long().clamp(10, 100) if frames is None else torch.tensor([round(frames[i] / 4) for i in ids], device=self.dev)
                tm = torch.arange(int(n.max()), device=self.dev)[None] < n[:, None]
                a, e = layout(R["log_len"], P["item"], tm)
                anchor, src = self.net.anchors(R["state"], a, e, P["item"], tm), self.net.source(self.net.proto[P["sign"]], a, e, P["item"], tm)
                z = []
                for i, k in zip(ids, n.tolist()):
                    g = torch.Generator(self.dev).manual_seed(stable_seed(f"{self.corpus}:{inputs[i]['name']}"))
                    z.append(sample_smooth_gp_noise((1, k, self.net.latent_dim), device=self.dev, ell=self.net.gp_ell, generator=g)[0])
                z = pad_sequence(z, batch_first=True)
                start = {r: src + self.spread * z if r == "plan" else z for r in readings or self.net.readings}
                y = self.net.generate(text, mask, lang, tm, start, anchor, self.feel, src, hz, agree)[show]
                x = self.codec.decode(self.scale.inverse(y, tm), tm, self.fk).pose_133.float().cpu().numpy()
            for i, q, k in zip(ids, x, n.tolist()):
                out[i] = q[: 4 * k].copy()
        return out
