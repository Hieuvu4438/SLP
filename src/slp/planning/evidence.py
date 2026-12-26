"""How surely is a word of a sentence signed in its clip? Signers leave words out, so a plan made of words promises too much.

A small network links words and movements without an assumed order: a word looks over the whole clip and takes the moments that suit
it (softmax over time); a clip has to suit its own words better than the other clips of the batch do. K-fold cross-fitting: every
clip is judged by a network that has not seen it, nor any clip of its group (video, broadcast or sentence).

z = (how well the word suits its moment - mean of its best moments in clips without it) / the spread of those. Two words of one
sentence cannot be the same movement: their moments are chosen together and kept apart. `signed_share` compares z with that of the
words of other sentences and gives the share of the words that leave a trace at all.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .reader import collate


class Grounding(nn.Module):
    """motion [B,T,81] -> [B,T/4,E] (five convolutions, 33 frames in view); word -> [E] from its language-model vector and an
    embedding of its own"""

    def __init__(self, vectors: Tensor, d: int = 81, w: int = 512, e: int = 256):
        super().__init__()
        self.inp = nn.Linear(2 * d, w)
        self.a = nn.ModuleList([nn.Conv1d(w, w, 3, padding=1) for _ in range(5)])
        self.n = nn.ModuleList([nn.BatchNorm1d(w) for _ in range(5)])
        self.out = nn.Linear(w, e)
        self.register_buffer("vec", F.normalize(vectors, dim=-1))
        self.txt = nn.Sequential(nn.Linear(vectors.shape[1], w), nn.GELU(), nn.Dropout(0.1), nn.Linear(w, e))
        self.own = nn.Embedding(len(vectors), e)
        nn.init.normal_(self.own.weight, std=0.02)
        self.look, self.sharp = nn.Parameter(torch.tensor(2.3)), nn.Parameter(torch.tensor(2.7))  # log inverse temperatures

    def motion(self, x: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        dx = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))
        h, m = F.dropout(self.inp(torch.cat((x, 3 * dx), -1)), 0.1, self.training).transpose(1, 2), valid[:, None].float()
        for i, (c, n) in enumerate(zip(self.a, self.n)):
            h = F.dropout((h + F.gelu(n(c(h * m)))) * m, 0.2, self.training)
            if i in (1, 3):
                h, m = F.avg_pool1d(h, 2, ceil_mode=True), F.max_pool1d(m, 2, ceil_mode=True)
        return F.normalize(self.out(h.transpose(1, 2)), dim=-1), m[:, 0] > 0

    def word(self, i: Tensor) -> Tensor:
        o = self.own(i)
        if self.training:  # rare and new words must be understood from their meaning
            o = o * (torch.rand(len(i), 1, device=i.device) > 0.3)
        return F.normalize(self.txt(self.vec[i]) + o, dim=-1)

    def suits(self, q: Tensor, z: Tensor, m: Tensor) -> Tensor:
        """words [W,E], clips [B,T,E] -> [W,B]"""
        s = torch.einsum("we,bte->wbt", q, z)
        return ((s * self.look.exp()).masked_fill(~m[None], -1e4).softmax(-1) * s).sum(-1)


def learn(clips: list[Tensor], said: list[list[int]], vectors: Tensor, steps: int, batch: int, lr: float, seed: int, log: Callable[[str], None]) -> Grounding:
    """clips = reader features on their device, said = word numbers of every clip"""
    rng, dev = np.random.default_rng(seed), clips[0].device
    torch.manual_seed(seed)
    net = Grounding(vectors).to(dev)
    use = np.array([i for i, q in enumerate(said) if q and len(clips[i]) >= 16])
    size = np.array([len(c) for c in clips])
    batch = min(batch, len(use))
    plain = [p for n, p in net.named_parameters() if p.ndim < 2 or n == "own.weight"]
    opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if p.ndim > 1 and n != "own.weight"], weight_decay=0.05), dict(params=plain, weight_decay=0.0)], lr)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    todo, seen = [], []
    for step in range(steps):
        if not todo:  # clips of about the same length side by side
            o = use[np.argsort(size[use] + rng.uniform(-40, 40, len(use)))]
            b = [o[s : s + batch] for s in range(0, len(o) - batch + 1, batch)]
            todo = [b[k] for k in rng.permutation(len(b))]
        ids = todo.pop().tolist()
        words = sorted({w for i in ids for w in said[i]})
        at, own = {w: k for k, w in enumerate(words)}, torch.zeros(len(ids), len(words), dtype=torch.bool, device=dev)
        for r, i in enumerate(ids):
            own[r, [at[w] for w in said[i]]] = True
        net.train()
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h, m = net.motion(*collate([clips[i] for i in ids], rng))
            q = net.word(torch.tensor(words, device=dev))
        S = net.suits(q.float(), h.float(), m) * net.sharp.exp()
        off = S.masked_fill(own.T, -1e4).logsumexp(1, keepdim=True)
        word = (torch.logaddexp(S, off) - S)[own.T].mean()  # each clip that has the word against all clips without it
        P, goal = (own.float() @ S) / own.sum(1, keepdim=True), torch.arange(len(ids), device=dev)
        loss = word + 0.5 * (F.cross_entropy(P, goal) + F.cross_entropy(P.T, goal))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        plan.step()
        seen.append(float(word.detach()))
        if (step + 1) % 500 == 0 or step + 1 == steps:
            log(f"grounding step {step + 1}: word loss {np.mean(seen[-500:]):.3f}")
    return net.eval()


def place(fit: np.ndarray, clash: float = 4.0, near: int = 3) -> list[int]:
    """fit [words, moments] -> a moment for every word, all words together: neighbours in the sentence keep their order and stay
    `near` moments apart where that costs less than `clash`"""
    n = fit.shape[1]
    t = np.arange(n)
    cost = 99.0 * (t[:, None] > t[None]) + clash * np.clip(1 - np.abs(t[:, None] - t[None]) / near, 0, 1)
    best, back = fit[0].copy(), []
    for row in fit[1:]:
        total = best[:, None] - cost
        back.append(total.argmax(0))
        best = total.max(0) + row
    out = [int(best.argmax())]
    for b in reversed(back):
        out.append(int(b[out[-1]]))
    return out[::-1]


class Judge:
    """a trained network with what is usual for every word in clips without it"""

    def __init__(self, net: Grounding, clips: list[Tensor], said: list[list[int]], sample: int = 1500, seed: int = 0):
        self.net, n = net, len(clips)
        ids = np.random.default_rng(seed).choice(n, min(sample, n), replace=False).tolist()
        q = self._words()
        peak = torch.stack([_smooth(q @ h.T).amax(1) for h in self._moments([clips[i] for i in ids])])
        free = torch.ones_like(peak)
        for r, i in enumerate(ids):
            free[r, said[i]] = 0
        self.mean = (peak * free).sum(0) / free.sum(0).clamp_min(1)
        self.sd = (((peak - self.mean) ** 2 * free).sum(0) / free.sum(0).clamp_min(1)).sqrt().clamp_min(1e-3)

    @torch.no_grad()
    def _words(self) -> Tensor:
        return self.net.word(torch.arange(len(self.net.vec), device=self.net.vec.device))

    @torch.no_grad()
    def _moments(self, clips: list[Tensor]) -> list[Tensor]:
        out = []
        for s in range(0, len(clips), 64):
            h, m = self.net.motion(*collate(clips[s : s + 64]))
            out += [a[b] for a, b in zip(h, m)]
        return out

    def __call__(self, clips: list[Tensor], said: list[list[int]]) -> list[list[float]]:
        """z of every word of every clip"""
        q, fit = self._words(), []
        for h, w in zip(self._moments(clips), said):
            fit.append((q[w] @ h.T).float() if w else None)
        unit = np.mean([float(f.std(1).mean()) for f in fit if f is not None and f.shape[1] > 1] or [1.0])
        out = []
        for f, w in zip(fit, said):
            if f is None:
                out.append([])
                continue
            s = _smooth(f)
            t = place(((s - s.mean(1, keepdim=True)) / unit).cpu().numpy())
            out.append(((s[torch.arange(len(w)), t] - self.mean[w]) / self.sd[w]).tolist())
        return out


def _smooth(s: Tensor) -> Tensor:
    """mean over three moments [W,T]"""
    return F.avg_pool1d(s[None], 3, 1, 1, count_include_pad=False)[0]


def evidence(clips: list[Tensor], said: list[list[str]], groups: list[str], vectors: dict[str, np.ndarray], folds: int = 4, steps: int = 3000,
             batch: int = 192, lr: float = 1e-3, seed: int = 0, log: Callable[[str], None] = print) -> tuple[list[list[float]], float]:
    """z of every word of every clip, and the share of all words that are signed. A word without a vector is known by its use alone"""
    names = sorted({w for q in said for w in q})
    index, width = {w: k for k, w in enumerate(names)}, len(next(iter(vectors.values())))
    x = torch.from_numpy(np.stack([vectors.get(w, np.zeros(width)) for w in names])).float()
    lab = [[index[w] for w in q] for q in said]
    part = {g: k for k, g in enumerate(sorted(set(groups)))}
    fold = np.random.default_rng(7).permutation(len(part)) % folds
    fold = np.array([fold[part[g]] for g in groups])
    out: list[list[float]] = [[] for _ in clips]
    own, other = [], []
    for k in range(folds):
        near, far = np.flatnonzero(fold != k).tolist(), np.flatnonzero(fold == k).tolist()
        judge = Judge(learn([clips[i] for i in near], [lab[i] for i in near], x, steps, batch, lr, seed + k, log), [clips[i] for i in near], [lab[i] for i in near])
        for i, z in zip(far, judge([clips[i] for i in far], [lab[i] for i in far])):
            out[i] = z
            own += z
        swap = np.argsort(np.random.default_rng(k).random(len(far)) + np.array([len(lab[i]) for i in far]))  # sentences of the same length
        wrong = [[w for w in lab[far[j]] if w not in lab[i]] for i, j in _pairs(far, swap)]
        other += [z for q in judge([clips[i] for i, _ in _pairs(far, swap)], wrong) for z in q]
        log(f"evidence, part {k + 1} of {folds}: {len(far)} clips, mean z {np.mean(own):.2f}, of other sentences {np.mean(other):.2f}, "
            f"a word has more in its own clip in {100 * more_often(np.array(own), np.array(other)):.1f} %")
    return out, signed_share(np.array(own), np.array(other))


def _pairs(ids: list[int], order: np.ndarray) -> list[tuple[int, int]]:
    """every clip with the place in `ids` of the clip that follows in the given order"""
    return [(ids[a], int(b)) for a, b in zip(order.tolist(), np.roll(order, -1).tolist())]


def more_often(a: np.ndarray, b: np.ndarray) -> float:
    """probability that a value of a is larger than one of b (area under the ROC curve)"""
    b = np.sort(b)
    return float((np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")).mean() / (2 * max(1, len(b))))


def signed_share(own: np.ndarray, other: np.ndarray, below: float = 0.0) -> float:
    """1 - share of true null hypotheses (Storey, 2002): words that are not signed have the z of words of other sentences"""
    return float(1 - min(1.0, (own < below).mean() / max((other < below).mean(), 1e-9)))
