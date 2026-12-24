"""Sign-level training loss: pull each generated sign towards a real training rendition of it.

Arms (all share windows, features, normalisation, weights and the calibrated weight lambda):
  set     nearest of up to K renditions of the gloss from TRAIN, plus the clip's own reference segment
  clean   as set, but only renditions verified to be closer to their own sign than to any other
          (leave-one-out, see `identity_rank`), and without the clip's own segment
  rel     relative loss: cross-entropy over all signs, each scored by its nearest verified rendition.
          Being close to everything, as an average pose is, earns nothing
  cleanrel  clean plus rel
  lda     relative loss in a learned linear metric: log-likelihood of the sign under Gaussian signs that
          share one full covariance (six phases x 48 dimensions) estimated within signs, see `SignModel`
  cleanlda  clean plus lda
  own     the clip's own reference segment only (same loss, no set)
  mean    the average rendition of the gloss
  shuffle nearest rendition of another gloss of similar frequency (negative control)
  ctc     frozen gloss reader, CTC on the whole generated clip
  ctcj    gloss reader learned jointly with the generator (as GEN-OBT and Focal-General do)
"""

import collections

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from ..geometry import unpack_chereme_state
from ..objectives import _fast_dtw_path, _pairwise_l2
from .reader import GlossReader, reader_features

STEPS = 12
TIPS = (4, 8, 12, 16, 20)
GROUPS = dict(place_L=(0, 3), place_R=(3, 6), rot_L=(6, 12), rot_R=(12, 18), shape_L=(18, 33), shape_R=(33, 48))
ARMS = ("set", "clean", "rel", "cleanrel", "lda", "cleanlda", "own", "mean", "shuffle", "ctc", "ctcj")


def sign_features(st: dict[str, Tensor]) -> Tensor:
    """[B, S, 48]: wrists relative to the neck, two palm axes, five fingertips in the palm frame."""
    b, s = st["landmarks"].shape[:2]
    tips = torch.stack((st["lhand_c"].float(), st["rhand_c"].float()), 2)[:, :, :, list(TIPS)]
    return torch.cat(
        (
            st["landmarks"].float()[:, :, 2:4].reshape(b, s, 6) / 0.12,
            st["palm_rot"].float()[..., :2].reshape(b, s, 12) / 0.6,
            tips.reshape(b, s, 30) / 0.03,
        ),
        -1,
    )


def resample(x: Tensor, row: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    """Linear samples at STEPS times spread over frames lo..hi-1 of x[row]; returns [N, STEPS, D]."""
    u = torch.linspace(0, 1, STEPS, device=x.device)
    t = lo[:, None] + u[None] * (hi - 1 - lo).clamp_min(0)[:, None]
    a = t.floor().long().clamp(0, x.shape[1] - 1)
    b = torch.minimum(a + 1, (hi - 1).long().clamp_min(0)[:, None].expand_as(a)).clamp(0, x.shape[1] - 1)
    b = torch.maximum(a, b)
    w = (t - a).clamp(0, 1)[..., None]
    return (1 - w) * x[row[:, None], a] + w * x[row[:, None], b]


def hand_seen(act: Tensor) -> Tensor:
    """[N, STEPS, 2] sampled activity -> [N, 6] usable articulator groups. Zero-filled hands have activity 0."""
    ok = (act > 0).float().mean(1) >= 0.5
    one = torch.ones_like(ok[:, 0])
    return torch.stack((one, one, ok[:, 0], ok[:, 1], ok[:, 0], ok[:, 1]), 1)


def group_distance(x: Tensor, e: Tensor, ok: Tensor, var: Tensor) -> Tensor:
    """Mean over six groups of the within-sign-normalised squared error. x [..., STEPS, 48], ok [..., 6].

    A group whose hand was not observed in the rendition adds the constant 1, so missing hands
    give no gradient and do not make a rendition look closer.
    """
    d = (x - e).square().mean(-2)
    g = torch.stack([d[..., a:b].sum(-1) for a, b in GROUPS.values()], -1) / var
    return torch.where(ok, g, torch.ones_like(g)).mean(-1)


def set_distance(x: Tensor, e: Tensor, ok: Tensor, var: Tensor) -> Tensor:
    """[N, C] `group_distance` from every x [N, STEPS, 48] to the nearest of K renditions e [C, K, STEPS, 48]."""
    c, k = e.shape[:2]
    d = x.new_zeros(len(x), c * k)
    for i, (a, b) in enumerate(GROUPS.values()):
        p, q = x[..., a:b].flatten(1), e[..., a:b].reshape(c * k, -1)
        sq = p.square().sum(1)[:, None] + q.square().sum(1)[None] - 2 * p @ q.T
        d = d + torch.where(ok[..., i].reshape(1, -1), sq.clamp_min(0) / STEPS / var[i], 1.0) / len(GROUPS)
    return d.view(len(x), c, k).amin(-1)


def identity_rank(seg: Tensor, lab: Tensor, mean: Tensor, count: Tensor, var: Tensor, least: int = 3) -> Tensor:
    """[N] number of other glosses whose mean is closer to a rendition than the mean of its own gloss.

    The rendition itself is removed from its own mean. Glosses with fewer than `least` renditions have
    no usable mean: they are neither competitors nor ranked (rank 0).
    """
    w = torch.cat([(1 / var[i]).expand(b - a) for i, (a, b) in enumerate(GROUPS.values())]).sqrt()
    known = count >= least
    m = (mean * w).flatten(1)
    out = torch.zeros(len(seg), dtype=torch.long, device=seg.device)
    for s in range(0, len(seg), 4096):
        x, g = seg[s : s + 4096], lab[s : s + 4096]
        n = count[g].float()[:, None, None]
        loo = (mean[g] * n - x) / (n - 1).clamp_min(1)
        own = ((x - loo) * w).flatten(1).norm(dim=1)
        d = torch.cdist((x * w).flatten(1), m)
        d[:, ~known] = float("inf")
        d.scatter_(1, g[:, None], float("inf"))
        out[s : s + 4096] = torch.where(known[g], (d < own[:, None]).sum(1), 0)
    return out


class SignModel:
    """Which deviations change the sign and which are only how somebody signs it.

    Renditions of one sign differ by signer, speed and context. Their pooled covariance says how much every
    combination of place, palm direction and handshape may vary without changing the sign. Whitening with it
    makes a small error in a stable combination cost more than a large one in a free combination.
    """

    PHASES = 6

    def __init__(self, seg, lab, count, least=12, shrink=0.1, temperature=None):
        x, known = self.phases(seg), count >= least
        self.place = torch.full((len(count),), -1, device=seg.device)
        self.place[known] = torch.arange(int(known.sum()), device=seg.device)
        y = self.place[lab]
        x, y = x[y >= 0], y[y >= 0]
        c = int(known.sum())
        n = torch.bincount(y, minlength=c).float()[:, None]
        mean = torch.zeros(c, x.shape[1], device=x.device).index_add_(0, y, x) / n
        r = (x - mean[y]).double()
        w = r.T @ r / (len(x) - c)
        w = (1 - shrink) * w + shrink * torch.diag(torch.diagonal(w))
        e, v = torch.linalg.eigh(w)
        self.map = (v * e.clamp_min(1e-6 * float(e.max())).rsqrt()).float()
        self.mean = mean @ self.map
        self.temperature = temperature or self._fit_temperature(x @ self.map, y, n)

    def phases(self, x):
        return x.reshape(len(x), self.PHASES, STEPS // self.PHASES, x.shape[-1]).mean(2).flatten(1)

    def _fit_temperature(self, z, y, n, most=20000):
        """Leave-one-out likelihood on the training renditions themselves."""
        p = torch.randperm(len(z), generator=torch.Generator().manual_seed(0))[:most].to(z.device)
        z, y = z[p], y[p]
        d = torch.cdist(z, self.mean).square()
        own = (z - self.mean[y]).square().sum(1) * (n[y, 0] / (n[y, 0] - 1)).square()
        d = d.scatter(1, y[:, None], own[:, None])
        grid = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]
        return min(grid, key=lambda t: float(F.cross_entropy(-0.5 * d / t, y)))

    def logits(self, x):
        """[N, signs] for segments [N, STEPS, 48]."""
        return -0.5 * torch.cdist(self.phases(x) @ self.map, self.mean).square() / self.temperature


class SignLoss:
    def __init__(self, arm, cache, windows, dev, k=32, ratio=0.15, reader=None, seed=0, calibrate=8, tau=0.15, balance=0.5):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        if windows["names"] != cache["names"]:
            raise ValueError("windows and cache list different clips")
        self.arm, self.dev, self.ratio, self.calibrate, self.tau = arm, dev, float(ratio), int(calibrate), float(tau)
        self.rng = np.random.default_rng(seed + 12345)  # own stream: other arms see identical batches
        self.lam, self._ratios, self.log = None, [], {}
        self.win = windows["windows"]
        self.gloss = windows["gloss"]
        n = collections.Counter(g for r in self.win for g, _, _ in r)
        self.vocab = sorted(n)
        self.ix = {g: i for i, g in enumerate(self.vocab)}
        self.count = np.array([n[g] for g in self.vocab])
        # balance 0.5: a sign used 100 times as often weighs 10 times less per use. 0: every use weighs the same
        self.weight = np.minimum(4.0, (self.count / np.median(self.count[self.count > 0])) ** -float(balance)).astype(np.float32)
        self._bank(cache, windows["signer"], k)
        self.rivals = torch.tensor(np.flatnonzero(self.count >= 3), device=dev)
        self.place = torch.full((len(self.vocab),), -1, device=dev)
        self.place[self.rivals] = torch.arange(len(self.rivals), device=dev)
        order = np.argsort(self.count, kind="stable")
        shift = np.random.default_rng(seed).choice([-3, -2, -1, 1, 2, 3], len(order))
        self.other = np.empty(len(order), int)
        self.other[order] = order[(np.arange(len(order)) + shift) % len(order)]
        self.reader = self.opt = None
        if arm in ("ctc", "ctcj"):
            d = torch.load(reader, map_location="cpu", weights_only=False)
            self.rix = {g: i for i, g in enumerate(d["vocab"])}
            self.reader = GlossReader(81, len(self.rix)).to(dev)
            if arm == "ctc":
                self.reader.load_state_dict(d["state"])
                self.reader.eval().requires_grad_(False)
            else:
                self.opt = torch.optim.AdamW(self.reader.parameters(), 1e-3, weight_decay=1e-3)

    @torch.no_grad()
    def _bank(self, cache, signer, k):
        g, who, seg, act = [], [], [], []
        for s in range(0, len(self.win), 512):
            ids = [i for i in range(s, min(s + 512, len(self.win))) if self.win[i]]
            if not ids:
                continue
            raw = torch.nn.utils.rnn.pad_sequence([cache["state3d"][i].float() for i in ids], batch_first=True).to(self.dev)
            st = unpack_chereme_state(raw)
            f = torch.cat((sign_features(st), st["activity"]), -1)
            row, lo, hi, lab = self._rows(ids, [len(cache["state3d"][i]) for i in ids])
            x = resample(f, row, lo, hi)
            seg.append(x[..., :48])
            act.append(hand_seen(x[..., 48:]))
            g += lab
            who += [signer[ids[r]] for r in row.tolist()]
        g, who, seg, ok = np.array(g), np.array(who), torch.cat(seg), torch.cat(act)
        lab = torch.tensor(g, device=self.dev)
        c = len(self.vocab)
        m = ok.float()
        wide = torch.cat([m[:, i : i + 1].expand(-1, b - a) for i, (a, b) in enumerate(GROUPS.values())], 1)[:, None]
        tot = torch.zeros(c, STEPS, 48, device=self.dev).index_add_(0, lab, seg * wide)
        num = torch.zeros(c, 1, 48, device=self.dev).index_add_(0, lab, wide)
        self.mean = tot / num.clamp_min(1)
        self.mean_ok = torch.zeros(c, 6, device=self.dev).index_add_(0, lab, m) >= 3
        if not (self.count >= 12).any():
            raise ValueError("no gloss has 12 renditions, within-sign variance cannot be estimated")
        rich = torch.tensor(self.count >= 12, device=self.dev)[lab]
        dev2 = ((seg - self.mean[lab]).square() * wide).mean(1)
        self.var = torch.stack([(dev2[rich, a:b].sum(-1)).sum() / m[rich, i].sum() for i, (a, b) in enumerate(GROUPS.values())])
        rank = None
        grand = (seg * wide).sum((0, 1)) / (wide.sum((0, 1)) * STEPS).clamp_min(1)
        seen = torch.where(wide > 0, seg, grand)  # an unobserved hand says nothing about identity
        if self.arm in ("lda", "cleanlda"):
            self.model = SignModel(seen, lab, torch.tensor(self.count, device=self.dev))
        if self.arm in ("clean", "rel", "cleanrel", "cleanlda"):
            rank = identity_rank(seen, lab, self.mean, torch.tensor(self.count, device=self.dev), self.var).cpu().numpy()
            self.log["clean_share"] = float((rank == 0).mean())
        rng = np.random.default_rng(0)
        pick = np.zeros((c, k), int)
        for q, rows in enumerate(np.split(np.argsort(g, kind="stable"), np.cumsum(np.bincount(g, minlength=c))[:-1])):
            rows = rng.permutation(rows)
            if rank is not None:  # verified renditions, or the four best when there are fewer
                rows = rows[np.argsort(rank[rows], kind="stable")]
                rows = rows[: max(int((rank[rows] == 0).sum()), min(4, len(rows)))]
            # spread over signers: first rendition of every signer, then the second, and so on
            seen = collections.Counter()
            turn = []
            for r in rows:
                turn.append(seen[who[r]])
                seen[who[r]] += 1
            rows = rows[np.argsort(turn, kind="stable")]
            pick[q] = rows[:k] if len(rows) >= k else rows[np.arange(k) % len(rows)]
        self.bank, self.bank_ok = seg[torch.tensor(pick, device=self.dev)], ok[torch.tensor(pick, device=self.dev)]

    def _rows(self, ids, lengths):
        row, lo, hi, lab = [], [], [], []
        for k, (i, n) in enumerate(zip(ids, lengths)):
            for g, a, b in self.win[i]:
                u = min(int(round(a * n)), n - 2)
                v = min(max(int(round(b * n)), u + 2), n)
                row.append(k), lo.append(u), hi.append(v), lab.append(self.ix[g])
        t = lambda z: torch.tensor(z, device=self.dev)
        return t(row), t(lo), t(hi), lab

    @torch.no_grad()
    def _match(self, st, gst, lengths, row, lo, hi):
        """Reference windows -> windows in the rollout, along the body DTW path (no gradient)."""
        cost = _pairwise_l2(st["body"].float(), gst["body"].float()).float().cpu().numpy()
        paths = [_fast_dtw_path(np.ascontiguousarray(cost[b, :n, :n])) for b, n in enumerate(lengths)]
        row_, lo_, hi_ = row.tolist(), lo.tolist(), hi.tolist()
        a, b = [], []
        for r, u, v in zip(row_, lo_, hi_):
            p, t = paths[r]
            m = p[(t >= u) & (t < v)]
            n = lengths[r]
            s, e = int(m.min()) + int(self.rng.integers(-1, 2)), int(m.max()) + 1 + int(self.rng.integers(-1, 2))
            s = min(max(s, 0), n - 2)
            a.append(s), b.append(min(max(e, s + 2), n))
        return torch.tensor(a, device=self.dev), torch.tensor(b, device=self.dev)

    def raw(self, st, gst, mask, ids):
        """Unweighted loss. st holds M rollouts of the batch `ids` stacked on dim 0, gst the same references."""
        reps = st["body"].shape[0] // len(ids)
        lengths = mask.sum(1).tolist()
        if self.reader is not None:
            return self._ctc(st, mask, ids, reps)
        row, lo, hi, lab = self._rows(ids * reps, lengths)
        if not len(row):
            return st["body"].sum() * 0
        a, b = self._match(st, gst, lengths, row, lo, hi)
        x = resample(sign_features(st), row, a, b)
        lab = np.array(lab)
        w = torch.tensor(self.weight[lab], device=self.dev)
        g = torch.tensor(self.other[lab] if self.arm == "shuffle" else lab, device=self.dev)
        with torch.no_grad():
            own = resample(torch.cat((sign_features(gst), gst["activity"].float()), -1), row, lo, hi)
            own, own_ok = own[..., :48], hand_seen(own[..., 48:])
        if self.arm == "own":
            d = group_distance(x, own, own_ok, self.var)
        elif self.arm == "mean":
            d = group_distance(x, self.mean[g], self.mean_ok[g], self.var)
        else:
            e, ok = self.bank[g], self.bank_ok[g]
            if self.arm == "set":
                e, ok = torch.cat((e, own[:, None]), 1), torch.cat((ok, own_ok[:, None]), 1)
            d, k = group_distance(x[:, None], e, ok, self.var).min(1)
            if self.arm == "set":
                self.log["own_share"] = float((k == e.shape[1] - 1).float().mean())
        l = 0.0 if self.arm in ("rel", "lda") else (w * d).sum() / w.sum()
        if self.arm in ("lda", "cleanlda"):
            at = self.model.place[g]
            use = at >= 0
            if use.any():
                z = self.model.logits(x[use])
                ce = F.cross_entropy(z, at[use], reduction="none")
                l = l + (w[use] * ce).sum() / w[use].sum()
                self.log["own_first"] = float((z.argmax(1) == at[use]).float().mean())
            elif self.arm == "lda":
                l = x.sum() * 0
        if self.arm in ("rel", "cleanrel"):
            at = self.place[g]  # signs with enough renditions compete, the others are left out
            use = at >= 0
            if use.any():
                D = set_distance(x[use], self.bank[self.rivals], self.bank_ok[self.rivals], self.var)
                ce = F.cross_entropy(-D / self.tau, at[use], reduction="none")
                l = l + (w[use] * ce).sum() / w[use].sum()
                self.log["own_first"] = float((D.argmin(1) == at[use]).float().mean())
            elif self.arm == "rel":
                l = x.sum() * 0
        return l

    def _ctc(self, st, mask, ids, reps):
        def run(s, m):
            f = reader_features(s).transpose(1, 2)
            f = F.interpolate(f, scale_factor=2, mode="linear", align_corners=False).transpose(1, 2)
            lp, n = self.reader(f, m.repeat_interleave(2, 1))
            y = [torch.tensor([self.rix[g] for g in self.gloss[i]]) for i in ids * (len(f) // len(ids))]
            return F.ctc_loss(lp.transpose(0, 1), torch.cat(y).to(self.dev), n.cpu(), torch.tensor([len(q) for q in y]), zero_infinity=True)

        if self.arm == "ctcj":
            self.reader.train()
        return run(st, mask)

    def __call__(self, st, gst, mask, ids, latent, l_ref):
        """Returns lambda * loss; lambda is fixed from the gradient norms of the first few steps."""
        with torch.amp.autocast("cuda", enabled=False):
            l = self.raw(st, gst, mask, ids)
        self.log["sign"] = float(l.detach())
        if len(self._ratios) < self.calibrate:
            g = [torch.autograd.grad(v, latent, retain_graph=True)[0].float().norm() for v in (l_ref, l)]
            self._ratios.append(float(g[0] / g[1].clamp_min(1e-8)))
            self.lam = self.ratio * float(np.mean(self._ratios))
        self.log["lam"] = self.lam
        return self.lam * l

    def step(self):
        if self.opt is not None:
            torch.nn.utils.clip_grad_norm_(self.reader.parameters(), 5.0)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
