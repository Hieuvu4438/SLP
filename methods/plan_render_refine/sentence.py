"""Clip length from the frozen language-model states of the sentence (the states themselves: slp.planning.sentence)."""

from __future__ import annotations

import numpy as np

from slp.planning.sentence import Sentences

__all__ = ["ClipLength", "Sentences"]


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
