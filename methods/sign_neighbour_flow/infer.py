"""Sentence and plan -> motion, for a checkpoint of train.py or of `sign_residual_flow`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .codec import KinemaCheremeCodec, LatentStandardizer
from .data import CORPORA
from .geometry import KinemaSMPLX
from .language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter, make_proprio_feedback_fn, sample_smooth_gp_noise, stable_seed
from .model import SignNetwork, layout, owners
from .plans import END, START, SignBook
from .train import ROOT


class Generator:
    def __init__(self, path: str | Path, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = torch.load(path, map_location="cpu", weights_only=True)
        store = torch.load(ROOT / "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
        if s.get("cascade") or s.get("signers") or s.get("sign_levels") or s.get("feel_prototype") or not s["planned"]:
            raise ValueError("a checkpoint of another family")
        self.corpus = s["corpus"]
        self.fk = KinemaSMPLX().to(self.dev).eval()
        self.codec = KinemaCheremeCodec(**store["codec_cfg"]).to(self.dev).eval()
        self.codec.load_state_dict(store["codec"])
        self.scale = LatentStandardizer(dim=self.codec.latent_dim).to(self.dev).eval()
        self.scale.load_state_dict(store["standardizer"])
        self.tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
        self.book = SignBook(s["names"], self.tok)
        self.net = SignNetwork(len(self.book), estimator=s.get("estimator", "flow"), steps=s.get("steps", 6), phases=s["phases"], writes=s.get("writes", False), clarity=s.get("clarity", False), even=s.get("even", False), reach=s.get("reach")).to(self.dev).eval()
        lost = self.net.load_state_dict(s["net"], strict=False)
        assert not lost.unexpected_keys and all("embed_tokens" in k for k in lost.missing_keys)
        self.spread, self.residual = s["spread"] if s["phases"] else 1.0, s["residual"]
        self.feel = make_proprio_feedback_fn(self.codec, self.scale, self.fk)

    @torch.no_grad()
    def __call__(self, inputs: list[dict], plans: list[list[str]], frames: list[int] | None = None, batch: int = 32, stretch: float = 1.0, passes: int | None = None,
                 clear: float | str | None = "signed", calm: bool = True) -> list[np.ndarray]:
        """plans: signs per sentence; stretch: factor on the clip lengths that the network tells, not on given `frames` (diagnosis only);
        passes: stop `refine` after so many; 0 = the prototypes as laid out;
        clear (networks that know evidence): signed = every sign as clear as where it is really signed | usual = as it is on average | a
        number z | None = nothing is said; calm: only arms and hands are asked for it, trunk, neck and head for the usual clearness"""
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

                def told(ask):
                    """anchors and laid out forms for signs as clear as that"""
                    z = None
                    if self.net.clear is not None and ask is not None:
                        z = dict(usual=self.net.usual, signed=self.net.signed)[ask][P["sign"]] if isinstance(ask, str) else torch.full(P["sign"].shape, float(ask), device=self.dev)
                        z = z.masked_fill((P["sign"] == START) | (P["sign"] == END), float("nan"))
                    form = self.net.forms(P["sign"], P["pieces"], z)
                    return self.net.anchors(R["state"], a, e, P["item"], tm, z), None if form is None else self.net.source(form, a, e, P["item"], tm)

                (anchor, src), low = told(clear), None
                if self.net.clear is not None and calm:
                    low, quiet = told("usual")
                    src = src if src is None else torch.cat([quiet[..., :32], src[..., 32:]], -1)
                start = src
                if self.net.estimator == "flow":
                    z = []
                    for i, k in zip(ids, n.tolist()):
                        g = torch.Generator(self.dev).manual_seed(stable_seed(f"{self.corpus}:{inputs[i]['name']}"))
                        z.append(sample_smooth_gp_noise((1, k, self.net.latent_dim), device=self.dev, ell=self.net.gp_ell, generator=g)[0])
                    z = pad_sequence(z, batch_first=True)
                    start = z if src is None else src + self.spread * z
                y = src if passes == 0 else self.net.generate(text, mask, lang, tm, start, anchor, self.feel, src if self.residual else None, passes, low, own=owners(a, e, P["item"], tm)[0])
                x = self.codec.decode(self.scale.inverse(y, tm), tm, self.fk).pose_133.float().cpu().numpy()
            for i, q, k in zip(ids, x, n.tolist()):
                out[i] = q[: 4 * k].copy()
        return out
