"""Sign plans without glosses: which signs a sentence asks for, and where every sign of a training clip lies.

words   the content words of the sentence, as spoken. For corpora in which nearly every sentence was signed once.
self    names that the data write themselves (names.py), for sentences that were signed at least twice on average, so that one
        clip confirms another. A language model then learns sentence -> names on K folds: every training sentence also gets the plan
        of a network that has not seen it, with the errors that a method meets at inference.

Training clips and their sentences are used, nothing else. A new sentence is planned from its text alone.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .names import resolve, write_names
from .planner import Planner, cross_fit, plan
from .reader import align, reader_features, train_reader
from .sentence import Sentences
from .words import content_words

DISCOVER = dict(rounds=3, folds=3, epochs=16, apart=2, strong=0.6, weak=0.3, near=0.35)
LEARN = dict(folds=5, epochs=12, batch=32, lr=3.0e-5, label_smoothing=0.2)
READER = dict(epochs=40, batch=32)


def plan_kind(setting: str, texts: list[str]) -> str:
    """auto: names from the data themselves need sentences that several people signed, so that one clip confirms another"""
    return setting if setting != "auto" else "self" if len(texts) >= 2 * len(set(texts)) else "words"


@torch.no_grad()
def features(motions, device: str = "cuda") -> list[Tensor]:
    """normalised SOKE vectors [T,133] of every clip -> what the sign reader sees [T,81], on `device`"""
    from slp.skeleton_fk import SkeletonFK

    fk, out = SkeletonFK().to(device).eval().requires_grad_(False), []
    for y in motions:
        p = fk.from_features(torch.from_numpy(np.asarray(y, np.float32)).to(device))
        hands = torch.stack([p[k] - p[k][..., :1, :] for k in ("lhand", "rhand")], -3)
        out.append(reader_features(p["body"] - p["pelvis"][..., None, :], hands))
    return out


class SignPlanner:
    def __init__(self, lang: str, device: str = "cuda", kind: str = "auto", language_model: str = "facebook/mbart-large-cc25", least: int = 5,
                 discover: dict | None = None, learn: dict | None = None, reader: dict | None = None, log: Callable[[str], None] = print):
        """lang = language code of mBART; least: names of fewer training clips share one class of the reader"""
        self.lang, self.device, self.kind, self.language_model, self.least, self.log = lang, device, kind, language_model, least, log
        self.discover, self.learn, self.reader = {**DISCOVER, **(discover or {})}, {**LEARN, **(learn or {})}, {**READER, **(reader or {})}
        self.asks: dict[str, dict[str, float]] = {}  # word -> names of signs it asks for
        self.nets: list[Planner] = []
        self.unseen: dict[str, list[str]] = {}  # training sentence -> plan of the network that has not seen it
        self.windows: list[list[tuple[str, int, int]]] = []  # signs of every training clip with first frame and end

    def fit(self, texts: list[str], clips: list[Tensor]) -> SignPlanner:
        """texts and reader features (see `features`) of the training clips"""
        said = names = [content_words(t, self.lang) for t in texts]
        self.kind = plan_kind(self.kind, texts)
        if self.kind == "self":
            states = Sentences(self.language_model, self.lang, self.device).vectors(texts)
            names, self.asks, rounds = write_names(clips, texts, said, states, least=self.least, log=self.log, **self.discover)
            if not rounds:
                self.kind, names, self.asks = "words", said, {}
                self.log("the motion found no better names than the words of the sentences")
        self.log(f"plans: {self.kind} ({len(texts) / len(set(texts)):.2f} clips per sentence)")
        if self.kind == "self":
            signs = sorted({g for q in names for g in q})
            pairs = [(t, g.split()) for t, g in sorted({(t, " ".join(g)) for t, g in zip(texts, names) if g})]
            self.nets, unseen = cross_fit(self.language_model, self.lang, signs, pairs, device=self.device, log=self.log, **self.learn)
            self.unseen = {t: self._worded(t, g) for t, (g, _) in unseen.items()}
            names = [resolve(g, w, self.asks) for g, w in zip(names, said)]
        self.windows = self._find(clips, names)
        return self

    def _worded(self, text: str, signs: list[str]) -> list[str]:
        """a planned sign without a name becomes the word of the sentence that stands behind it"""
        return resolve(signs, content_words(text, self.lang), self.asks) or [""]

    def _find(self, clips: list[Tensor], names: list[list[str]]) -> list[list[tuple[str, int, int]]]:
        """where every sign lies: a reader of motion learns the names, then the known order is aligned to every clip"""
        count = Counter(g for q in names for g in q)
        signs = sorted(g for g, k in count.items() if k >= self.least)
        index = {g: k + 1 for k, g in enumerate(signs)}
        labels = [[index.get(g, len(signs) + 1) for g in q] for q in names]
        net = train_reader(clips, labels, len(signs) + 1, log=self.log, **self.reader)
        found = [[(g, a, b) for g, (_, a, b) in zip(q, r) if b - a >= 4] for q, r in zip(names, align(net, clips, labels))]
        self.log(f"found {sum(map(len, found))} of {sum(map(len, names))} signs in {sum(map(bool, found))} of {len(found)} clips")
        return found

    def __call__(self, texts: list[str]) -> list[list[str]]:
        """signs of new sentences, in signing order"""
        if self.kind == "words":
            return [content_words(t, self.lang) for t in texts]
        return [self._worded(t, g) for t, (g, _) in zip(texts, plan(self.nets, texts))]

    def training_plans(self, names: list[str], frames: list[int]) -> dict:
        """for a method: `train` = {clip: [[sign, start, end], ...]} with borders as fractions of the clip, `unseen` as above"""
        out = {}
        for n, k, q in zip(names, frames, self.windows, strict=True):
            t = max(k // 4 * 4, q[-1][2] if q else 0)
            out[n] = [[g, round(a / t, 4), round(e / t, 4)] for g, a, e in q]
        return dict(train=out, unseen=self.unseen)

    def save(self, folder: str | Path) -> None:
        """what new sentences need"""
        d = Path(folder)
        d.mkdir(parents=True, exist_ok=True)
        about = dict(lang=self.lang, kind=self.kind, language_model=self.language_model, asks=self.asks, signs=self.nets[0].signs if self.nets else [], nets=len(self.nets))
        (d / "sign_planner.json").write_text(json.dumps(about, ensure_ascii=False))
        for k, net in enumerate(self.nets):
            torch.save(net.state_dict(), d / f"planner{k}.pt")

    @classmethod
    def load(cls, folder: str | Path, device: str = "cuda", log: Callable[[str], None] = print) -> SignPlanner:
        d = Path(folder)
        s = json.loads((d / "sign_planner.json").read_text())
        out = cls(s["lang"], device, s["kind"], s["language_model"], log=log)
        out.asks = s["asks"]
        for k in range(s["nets"]):
            net = Planner(s["language_model"], s["lang"], s["signs"]).to(device)
            net.load_state_dict(torch.load(d / f"planner{k}.pt", map_location="cpu", weights_only=True))
            out.nets.append((net.half() if torch.device(device).type == "cuda" else net).eval())
        return out
