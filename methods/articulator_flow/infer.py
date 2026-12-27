"""Sentence and plan -> motion, for a checkpoint of train.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .cascade import CascadeFlow, DraftFlow, over_signers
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
from .plans import END, GAP, START, SignBook
from .prototypes import bridge
from .train import CORPORA, ROOT
from .transport import Carrier, bands, carry


def clearness(ask: float | str, usual: torch.Tensor, signed: torch.Tensor | None = None) -> torch.Tensor:
    """evidence to ask for, given the average evidence of each sign in the training clips: a number for all signs; "usual"; "usual+1.3" =
    so much clearer than usual; "least2" = as usual, but no sign less clear than 2; "signed" = as each sign is where it is signed at all,
    since the plan has decided that it will be"""
    if ask == "signed":
        if signed is None or not signed.any():
            raise ValueError("this network does not know how clear its signs are where they are signed")
        return signed
    if str(ask).startswith("usual"):
        return usual + float(ask[5:] or 0)
    if str(ask).startswith("least"):
        return usual.clamp_min(float(ask[5:]))
    return torch.full_like(usual, float(ask))


class Generator:
    def __init__(self, path: str | Path, device: str | None = None, corpus: str | None = None):
        """device: the graphics card if there is one; corpus: only for a network of all corpora"""
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = torch.load(path, map_location="cpu", weights_only=True)
        store = torch.load(ROOT / "v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
        self.corpus, self.planned = s["corpus"] if s["corpus"] in CORPORA else corpus, s["planned"]
        if self.corpus not in CORPORA or corpus not in (None, self.corpus):
            raise ValueError(f"a network of {s['corpus']}, asked for {corpus}")
        self.fk = KinemaSMPLX().to(self.dev).eval()
        self.codec = KinemaCheremeCodec(**store["codec_cfg"]).to(self.dev).eval()
        self.codec.load_state_dict(store["codec"])
        self.scale = LatentStandardizer(dim=self.codec.latent_dim).to(self.dev).eval()
        self.scale.load_state_dict(store["standardizer"])
        self.tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
        self.book = SignBook(s["names"], self.tok)
        self.share, self.sign_levels = s.get("share", []), s.get("sign_levels", False)
        self.drafts = bool(s.get("cascade"))
        knows = dict(signers=len(self.share), phases=s.get("phases", 0), surety=s.get("surety", False), writes=s.get("writes", False), tongues=s.get("tongues", 0), beside=s.get("beside", 0))
        if s.get("cascade") == "draft":
            net = DraftFlow(len(self.book), **knows)
        elif self.drafts:
            net = CascadeFlow(len(self.book), order=s["cascade"], spread=s["spread"], blind=s.get("blind", False), **knows)
        else:
            net = SignAnchorFlow(len(self.book), **knows)
        self.net = net.to(self.dev).eval()
        lost = self.net.load_state_dict(s["net"], strict=False)
        assert not lost.unexpected_keys and all("embed_tokens" in k or k == "signed" for k in lost.missing_keys)  # older ones do not know "signed"
        self.spread = s.get("spread", 1.0) if s.get("phases", 0) else 1.0
        self.feel_prototype = s.get("feel_prototype", False)
        self.residual = s.get("residual", False)
        self.feel = make_proprio_feedback_fn(self.codec, self.scale, self.fk)
        self.carrier, c = None, s.get("carrier")
        if c:
            self.carrier = Carrier(**c["shape"]).to(self.dev).eval()
            self.carrier.load_state_dict(c["net"])
            self.start, self.slow, self.hold = c["spread"], tuple(c["slow"]), c.get("hold", False)

    @torch.no_grad()
    def __call__(self, inputs: list[dict], plans: list[list[str]] | None = None, borders: list[np.ndarray] | None = None, frames: list[int] | None = None,
                 noise: float = 1.0, batch: int = 32, crowd: int = 0, together: int = 6, bare: bool = False, stretch: float = 1.0, sure: float | str | None = 3.0, calm: bool = False,
                 carried: bool = True, slow: tuple[float, float, float] | None = None, hold: bool | None = None, latents: bool = False) -> list[np.ndarray] | list[torch.Tensor]:
        """plans: signs per sentence; borders: their fractions of the clip (default: told by the network); frames: given lengths;
        crowd: show the mean of the so many signers with most training clips (0 = nobody in particular); the drafts of a cascade are
        averaged with the share of every signer in the training clips, before the flow, the others at every step and evenly;
        together: not for a cascade: they share only so many first steps, the others are those of nobody in particular;
        stretch: factor on the clip lengths that the network tells, not on given `frames`;
        sure (networks that know evidence): ask for signs as clear as this, see `clearness`; None = say nothing; calm: trunk, neck and head are asked for the usual evidence, only the arms for `sure`;
        bare (cascade: the draft of the language model): show the prototypes themselves, without the flow;
        carried (networks with a transport): False = show the estimate; slow: other borders in Hz than the stored ones, see transport.bands; hold: keep to that of trunk and arms on the whole way, not only at its end (default: as stored);
        latents: the estimates as latents [M,D] on the processor"""
        out: list = [None] * len(inputs)
        most = [k + 1 for k in sorted(range(len(self.share)), key=lambda k: -self.share[k])[:crowd]]
        if crowd and together < 6:
            most = [0, *most]
        crowd = len(most)
        share = torch.tensor([float(self.share[k - 1]) for k in most], device=self.dev) if crowd and self.drafts else None
        share = None if share is None else share / share.sum()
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
                            R[q] = (R[q].float().unflatten(0, (-1, crowd)).mean(1) if share is None else over_signers(R[q].float(), share)).repeat_interleave(crowd, 0)
                n = (stretch * R["units"].float()).round().long().clamp(10, 100) if frames is None else torch.tensor([round(frames[i] / 4) for i in ids], device=self.dev)
                tm = torch.arange(int(n.max()), device=self.dev)[None] < n[:, None]
                anchor = level = src = low = None
                if self.planned:
                    a, e = (P["cut"] * n[:, None, None]).unbind(-1) if borders else layout(R["log_len"], P["item"], tm)
                    knows = getattr(self.net, "sure", None) is not None

                    def asked(ask, P=P):
                        """evidence of every sign to ask for"""
                        if not knows or ask is None:
                            return None
                        return clearness(ask, self.net.usual[P["sign"]], self.net.signed[P["sign"]]).masked_fill((P["sign"] == START) | (P["sign"] == END) | (P["sign"] == self.book.index.get(GAP, -1)), float("nan"))

                    def told(ask, R=R, P=P, a=a, e=e, tm=tm):
                        """anchors and start of the flow for signs as clear as that"""
                        z = asked(ask)
                        proto = self.net.prototypes(P["sign"], P["pieces"], z, lg, a, e, P["item"])
                        return self.net.anchors(R["state"], a, e, P["item"], tm, z), None if proto is None else self.net.source(bridge(proto, P["sign"], self.book.index.get(GAP)), a, e, P["item"], tm)

                    anchor, src = told(sure)
                    if knows and calm:
                        low, quiet = told("usual")
                        if src is not None:
                            src[..., : self.codec.latent_dims[0]] = quiet[..., : self.codec.latent_dims[0]]
                    level = sign_levels(a, e, P["item"], tm) if self.sign_levels else None
                z = []
                for i, k in zip(ids, n.tolist()):
                    g = torch.Generator(self.dev).manual_seed(stable_seed(f"{self.corpus}:{inputs[i]['name']}"))
                    z.append(noise * sample_smooth_gp_noise((1, k, self.net.latent_dim), device=self.dev, ell=self.net.gp_ell, generator=g)[0])
                z = pad_sequence(z, batch_first=True)
                z = z if src is None or self.drafts else src + self.spread * z
                shares = {} if share is None else dict(share=share)
                y = (self.net.draft(text, mask, lg, tm, anchor, by, src)[1] if self.drafts else src) if bare else self.net.rollout(text, mask, lg, tm, z, anchor, self.feel, by, max(1, crowd), together, level, self.feel(src, tm) if self.feel_prototype else None, src if self.residual else None, **shares, **({} if low is None else dict(calm=low, trunk=self.codec.latent_dims[0])))
                if shares:  # one motion per sentence is left
                    y = over_signers(y, share) if bare else y
                    ids, n, tm = ids[::crowd], n[::crowd], tm[::crowd]
                if latents:
                    for i, q, k in zip(ids, y.float().cpu(), n.tolist()):
                        out[i] = q[:k].clone()
                    continue
                show = lambda y: self.codec.decode(self.scale.inverse(y, tm), tm, self.fk).pose_133.float()  # noqa: B023
                x = show(y)
                if self.carrier is not None and carried and not bare:
                    seeds = [torch.Generator(self.dev).manual_seed(stable_seed(f"carry:{self.corpus}:{inputs[i]['name']}")) for i in ids]
                    z = pad_sequence([sample_smooth_gp_noise((1, k, y.shape[-1]), device=self.dev, ell=1.15, generator=g)[0] for g, k in zip(seeds, n.tolist())], batch_first=True)
                    x = bands(x, show(carry(self.carrier, y.float(), tm, self.start * z, hold=(slow or self.slow)[0] if (self.hold if hold is None else hold) else 0.0)), tm.repeat_interleave(4, 1), slow or self.slow)
            for i, q, k in zip(ids, x.cpu().numpy(), n.tolist()):
                out[i] = q[: 4 * k].copy()
        return out
