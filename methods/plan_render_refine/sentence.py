"""Frozen language-model states of the sentence: input of the renderer and of the clip-length predictor."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch
from torch import Tensor

from .content import content_spans, content_words
from .planner import language_model


class Sentences:
    def __init__(self, name: str, lang: str, device: str):
        half = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        self.tok, net = language_model(name, lang, half)
        self.net, self.device, self.width, self.lang = net.model.encoder.to(device).eval(), device, net.config.d_model, lang
        self.asks: dict[str, dict[str, float]] = {}  # word -> names of signs it asks for (names.py)

    @torch.no_grad()
    def __call__(self, texts: list[str], plans: list[list[str]] | None = None) -> tuple[Tensor, Tensor, Tensor | None]:
        """states [B,L,D], token mask [B,L] and, for word plans, [B,K+2,L]: mean over the tokens of every planned word"""
        x = self.tok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=128, return_offsets_mapping=plans is not None)
        own = None if plans is None else self._tokens(texts, plans, x["offset_mapping"].tolist()).to(self.device)
        i, m = x["input_ids"].to(self.device), x["attention_mask"].to(self.device)
        return self.net(input_ids=i, attention_mask=m).last_hidden_state.float(), m.bool(), own

    def _tokens(self, texts: list[str], plans: list[list[str]], offsets: list) -> Tensor:
        """the first and the last row belong to the still parts of the clip; an item that is not written in the sentence gets
        the tokens of the word that asks for it most, or nothing"""
        own = torch.zeros(len(texts), max(map(len, plans)) + 2, len(offsets[0]))
        for b, (t, p) in enumerate(zip(texts, plans)):
            seen, where = Counter(), defaultdict(list)
            for w, i, j in content_spans(t, self.lang):
                where[w].append((i, j))
            for k, w in enumerate(p):
                if w not in where:
                    w = max((u for u in where if w in self.asks.get(u, ())), key=lambda u: self.asks[u][w], default=w)
                if w in where:
                    i, j = where[w][min(seen[w], len(where[w]) - 1)]
                    seen[w] += 1
                    hit = [r for r, (u, v) in enumerate(offsets[b]) if max(u, i) < min(v, j)]
                    own[b, k + 1, hit] = 1 / max(1, len(hit))
        return own

    def vectors(self, texts: list[str], batch: int = 64) -> dict[str, np.ndarray]:
        """mean state of every content word over its places in the sentences, centred, of unit length"""
        total, count, todo = {}, Counter(), sorted(set(texts), key=lambda t: (len(t), t))
        for s in range(0, len(todo), batch):
            plans = [content_words(t, self.lang) for t in todo[s : s + batch]]
            h, _, own = self(todo[s : s + batch], plans)
            for p, y in zip(plans, (own @ h).cpu().numpy()):
                for w, q in zip(p, y[1:]):
                    total[w] = total.get(w, 0) + q
                    count[w] += 1
        x = np.stack([total[w] / count[w] for w in total])
        x = x - x.mean(0)
        return dict(zip(total, x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)))

    def summary(self, texts: list[str], batch: int = 128) -> np.ndarray:
        """mean state and simple length counts of every sentence [N, D+5]"""
        out = []
        for s in range(0, len(texts), batch):
            h, m, _ = self(texts[s : s + batch])
            n = m.sum(1, keepdim=True).float()
            out.append(torch.cat(((h * m[..., None]).sum(1) / n, n), 1).cpu().numpy())
        x = np.concatenate(out).astype(np.float64)
        words = np.array([max(1, len(t.split()), sum("\u4e00" <= c <= "\u9fff" for c in t)) for t in texts], float)
        marks = np.array([sum(t.count(k) for k in ",.;?!，。？！；") for t in texts], float)
        count = np.stack((np.log(x[:, -1]), np.log(words), x[:, -1] / 20, words / 20, marks), 1)
        return np.concatenate((x[:, :-1], count), 1)


class ClipLength:
    """ridge regression of the log clip length; strength chosen by 5-fold cross-validation over sentences"""

    def fit(self, x: np.ndarray, frames: np.ndarray, texts: list[str]) -> "ClipLength":
        self.s = np.r_[x[:, :-5].std(0) + 1e-3, np.full(5, 1 / 6)]  # the counts are penalised less
        z, y = x / self.s, np.log(frames)
        fold = np.unique(texts, return_inverse=True)[1] * 7919 % 5

        def held_out(a):
            p = np.zeros(len(y))
            for k in range(5):
                if (fold == k).any() and (fold != k).any():
                    p[fold == k] = self._solve(z[fold != k], y[fold != k], a)(z[fold == k])
            return p

        best = min((np.abs(held_out(a) - y).mean(), a) for a in (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0))[1]
        self.scale = frames.sum() / np.exp(held_out(best)).sum()  # exp of a mean log is short: match the total length
        self.w, self.m, self.b = self._solve(z, y, best, raw=True)
        self.range = np.quantile(frames, [0.01, 0.99])
        return self

    @staticmethod
    def _solve(z, y, a, raw=False):
        m, b = z.mean(0), y.mean()
        c = z - m
        w = np.linalg.solve(c.T @ c + a * np.eye(c.shape[1]), c.T @ (y - b))
        return (w, m, b) if raw else lambda q: (q - m) @ w + b

    def __call__(self, x: np.ndarray) -> list[int]:
        p = np.exp((x / self.s - self.m) @ self.w + self.b) * self.scale
        return np.round(np.clip(p, *self.range)).astype(int).tolist()
