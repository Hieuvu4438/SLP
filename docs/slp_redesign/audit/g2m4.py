"""Plan-to-motion pilot, third version: the plan is a distribution over signs at every position.

  --plan NAME   planner output: plan/<corpus>_NAME.json (validation) and _train.json (cross-fitted, for --pmix)
  --pmix P      share of training clips that use the plan predicted by the planner that has not seen the sentence
  --sep         one DTW path per stream (body, left hand, right hand), as in the SOKE metric
  --hard        ignore the alternatives and use the chosen sign only
  --init NAME   start from another pilot checkpoint
  --splice P    share of training clips whose tail comes from another clip of the same signer (cut between signs)
  --sdrop P     how often the signer id is hidden in training; it is always hidden at test time
Two extra outputs say per frame whether the reference has no fitted hand (left / right). The pose is always trained on
fitted hands only; where a hand is predicted as missing, the exported 133-D vector holds the constant pose that the
references use for it. Without this, the hand score punishes a natural resting hand (18 % of the left-hand frames on
PHOENIX and 31 % on CSL-Daily have no fit).
usage: g2m4.py <corpus> <name> [options]
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from g2m import Data, Plan2Motion
from kit import DEV, ROOT, Scorer, fk_model, frames, joints, pack, save
from torch import nn
from torch.nn import functional as F

from methods.chereme_anchor_flow.objectives import _fast_dtw_path

POOL = ThreadPoolExecutor(6)


class Net(Plan2Motion):
    """adds the confidence of the translation model as an input of every plan item"""

    extra = 2  # 2: missing-hand logits; 26: arm-state logits + rest pose of both arms
    items = None  # [B,K,d] what the sentence says about every plan item (t2m.TextNet.state)
    mode = "soft"  # soft: mixture of the five candidates | hard: first candidate + its probability | plain: first candidate only

    def __init__(self, n_gloss, n_signer, d=512, layers=8, flow=False, drop=0.1, dim=133):
        super().__init__(n_gloss, n_signer, d, layers, flow, drop, dim + self.extra)
        self.conf = nn.Sequential(nn.Linear(2, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        nn.init.zeros_(self.conf[-1].weight)
        nn.init.zeros_(self.conf[-1].bias)

    def encode(self, g, gm, s, w):
        """g, w: five candidate signs and their probabilities per position [B,K,5]; the rest of the mass is `unknown`"""
        U, c = self.emb.num_embeddings - 1, w[..., 0]
        if self.mode == "soft":
            rest = (1 - w.sum(-1, keepdim=True)).clamp_min(0)
            h = (self.emb(g) * w[..., None]).sum(2) + rest * self.emb.weight[U]
        else:  # the planner's sign at full strength; "hard" also tells the network how sure the planner is
            h = self.emb(torch.where(c > 0, g[..., 0], U))
            c = c if self.mode == "hard" else (c > 0).to(c.dtype)
        h = h + self.sig(s)[:, None] + self.conf(torch.stack((c, c.clamp_min(1e-3).log() / 3), -1))
        if self.items is not None:
            h = h + F.pad(self.items, (0, 0, 0, h.shape[1] - self.items.shape[1]))
        pos = torch.arange(g.shape[1], device=g.device)[None].expand(len(g), -1)
        for b in self.enc:
            h = b(h, gm, pos)
        return h, self.dur(h)[..., 0]


def layout(ld, gm, n, T):
    """predicted log-durations scaled to n frames -> window starts, ends and the window of every frame"""
    d = ld.float().exp() * gm
    e = (d.cumsum(1) / d.sum(1, keepdim=True) * n[:, None]).round().long()
    a = torch.cat((torch.zeros_like(e[:, :1]), e[:, :-1]), 1)
    e = torch.maximum(e, a + 1)
    fr = torch.arange(T, device=ld.device)[None].expand(len(n), -1).contiguous()
    idx = torch.searchsorted(a.masked_fill(~gm, 10**6).contiguous(), fr, right=True) - 1
    return a, e, torch.minimum(idx.clamp_min(0), gm.sum(1, keepdim=True) - 1), fr < n[:, None]


def paths(cost, n, m):
    c = cost.float().cpu().numpy().astype(np.float64)
    r = list(POOL.map(lambda b: _fast_dtw_path(np.ascontiguousarray(c[b, : n[b], : m[b]])), range(len(c))))
    k = max(len(p) for p, _ in r)
    i, j, w = np.zeros((len(r), k), np.int64), np.zeros((len(r), k), np.int64), np.zeros((len(r), k), np.float32)
    for b, (p, q) in enumerate(r):
        i[b, : len(p)], j[b, : len(q)], w[b, : len(p)] = p, q, 1
    return [torch.from_numpy(z).to(DEV) for z in (i, j, w)]


def pick(x, i):
    return x.gather(1, i.view(*i.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))


def costs(body, hands, B):
    """frame-to-frame joint distances of body, left hand, right hand (hand frames without a fit cost nothing)"""
    out = []
    with torch.no_grad():
        for s, (x, y) in enumerate(((body, B["body"]), (hands[:, :, 0], B["hands"][:, :, 0]), (hands[:, :, 1], B["hands"][:, :, 1]))):
            q = torch.stack([torch.cdist(x[:, :, k].float(), y[:, :, k].float()) for k in range(x.shape[2])]).mean(0)
            out.append(q if s == 0 else q * B["ok"][:, None, :, s - 1].float())
    return out


def match(body, hands, B):
    """DTW path between generated and reference frames on body + mean of the hands"""
    b, lh, rh = costs(body, hands, B)
    n = B["fm"].sum(1).tolist()
    return paths(b + 0.5 * lh + 0.5 * rh, n, n)


def losses(fk, y, B, sep):
    """pose, joint, velocity and hand-missing errors along the DTW path(s) between generated and reference frames"""
    y, miss = y[..., :133], y[..., 133:]
    body, hands = joints(fk, y)
    T = B["fm"].float().sum(1)
    n = B["fm"].sum(1).tolist()
    P = [paths(c, n, n) for c in costs(body, hands, B)] if sep else [match(body, hands, B)] * 3

    def d(z):
        return F.pad(z[:, 1:] - z[:, :-1], (0, 0) * (z.dim() - 2) + (0, 1))

    pose = geo = vel = gone = 0
    okv = B["ok"].float() * F.pad(B["ok"][:, 1:].float(), (0, 0, 0, 1))
    for k, (i, j, w) in enumerate(P):
        w = w / T[:, None] / len(y)  # every clip counts the same; longer paths cost more, as in the metric
        wv = w * (j < (T[:, None] - 1))
        if k == 0:
            dx = F.smooth_l1_loss(pick(y, i), pick(B["x"], j), beta=0.5, reduction="none")
            pose = pose + ((dx[..., :30].mean(-1) + 0.3 * dx[..., 120:].mean(-1)) * w).sum()
            geo = geo + 10 * ((pick(body, i) - pick(B["body"], j)).norm(dim=-1).mean(-1) * w).sum()
            vel = vel + 10 * ((pick(d(body), i) - pick(d(B["body"]), j)).norm(dim=-1).mean(-1) * wv).sum()
        else:
            u = slice(30 + 45 * (k - 1), 30 + 45 * k)
            ok = pick(B["ok"][:, :, k - 1].float(), j)
            dx = F.smooth_l1_loss(pick(y[..., u], i), pick(B["x"][..., u], j), beta=0.5, reduction="none").mean(-1)
            h, r = hands[:, :, k - 1], B["hands"][:, :, k - 1]
            pose = pose + 0.5 * (dx * ok * w).sum()
            geo = geo + 5 * ((pick(h, i) - pick(r, j)).norm(dim=-1).mean(-1) * ok * w).sum()
            vel = vel + 5 * ((pick(d(h), i) - pick(d(r), j)).norm(dim=-1).mean(-1) * pick(okv[:, :, k - 1], j) * wv).sum()
            gone = gone + 0.5 * (F.binary_cross_entropy_with_logits(pick(miss[..., k - 1], i), 1 - ok, reduction="none") * w).sum()
    return pose, geo, vel, gone


def gated(fk, y, B):
    """As losses(), but the missing-hand output is trained by its own effect on the metric.

    The reference stores one constant hand pose where the tracker found no hand. A generated frame shows that pose with
    probability p, so the hand cost is (1 - p) * d(hand, reference) + p * d(constant, reference), for the path and the loss.
    The generated hand itself never learns the constant pose.
    """
    y, miss = y[..., :133], y[..., 133:]
    p = miss.float().sigmoid()
    body, hands = joints(fk, y)
    _, flat = joints(fk, torch.cat((y[..., :30], zero()[30:120].expand(*y.shape[:2], 90), y[..., 120:]), -1))
    T, n = B["fm"].float().sum(1), B["fm"].sum(1).tolist()

    def dist(a, b):
        return torch.stack([torch.cdist(a[:, :, k].float(), b[:, :, k].float()) for k in range(a.shape[2])]).mean(0)

    with torch.no_grad():
        C = [dist(body, B["body"])]
        for s in (0, 1):
            C.append((1 - p[:, :, None, s]) * dist(hands[:, :, s], B["hands"][:, :, s]) + p[:, :, None, s] * dist(flat[:, :, s], B["hands"][:, :, s]))
        P = [paths(c, n, n) for c in C]

    def d(z):
        return F.pad(z[:, 1:] - z[:, :-1], (0, 0) * (z.dim() - 2) + (0, 1))

    pose = geo = vel = gone = 0
    okv = B["ok"].float() * F.pad(B["ok"][:, 1:].float(), (0, 0, 0, 1))
    for k, (i, j, w) in enumerate(P):
        w = w / T[:, None] / len(y)
        wv = w * (j < (T[:, None] - 1))
        if k == 0:
            dx = F.smooth_l1_loss(pick(y, i), pick(B["x"], j), beta=0.5, reduction="none")
            pose = pose + ((dx[..., :30].mean(-1) + 0.3 * dx[..., 120:].mean(-1)) * w).sum()
            geo = geo + 10 * ((pick(body, i) - pick(B["body"], j)).norm(dim=-1).mean(-1) * w).sum()
            vel = vel + 10 * ((pick(d(body), i) - pick(d(B["body"]), j)).norm(dim=-1).mean(-1) * wv).sum()
            continue
        u, s = slice(30 + 45 * (k - 1), 30 + 45 * k), k - 1
        ok, h, r, q = pick(B["ok"][:, :, s].float(), j), hands[:, :, s], B["hands"][:, :, s], pick(p[..., s], i)
        dx = F.smooth_l1_loss(pick(y[..., u], i), pick(B["x"][..., u], j), beta=0.5, reduction="none").mean(-1)
        pose = pose + 0.5 * (dx * ok * w).sum()
        d1, d0 = (pick(h, i) - pick(r, j)).norm(dim=-1).mean(-1), (pick(flat[:, :, s], i) - pick(r, j)).norm(dim=-1).mean(-1)
        d1, d0 = ok * d1 + (1 - ok) * d1.detach(), (1 - ok) * d0 + ok * d0.detach()
        geo = geo + 5 * (((1 - q) * d1 + q * d0) * w).sum()
        vel = vel + 5 * ((pick(d(h), i) - pick(d(r), j)).norm(dim=-1).mean(-1) * pick(okv[:, :, s], j) * wv).sum()
        gone = gone + 0.5 * (F.binary_cross_entropy_with_logits(pick(miss[..., s], i), 1 - ok, reduction="none") * w).sum()
    return pose, geo, vel, gone


ARM = [[3 * j + k for j in (1, 4, 6, 8) for k in range(3)], [3 * j + k for j in (2, 5, 7, 9) for k in range(3)]]  # collar, shoulder, elbow, wrist
JOINT = [[1, 3, 5], [2, 4, 6]]  # shoulder, elbow, wrist among the 12 body joints


def rested(y):
    """[..., 159] -> [..., 133]: both arms in the predicted rest pose, both hands in the references' constant pose"""
    x = y[..., :133].clone()
    x[..., 30:120] = zero()[30:120].to(x.dtype)
    for s in (0, 1):
        x[..., ARM[s]] = y[..., 135 + 12 * s : 147 + 12 * s].to(x.dtype)
    return x


def two_state(fk, y, B):
    """Every arm is either signing or at rest (no hand found in the reference), as voiced / unvoiced in speech.

    The network gives one pose per state and the probability of rest. Each pose learns only from reference frames of its
    own state, so their average (an arm half way up) is never a target; the probability is trained by the expected cost
    of the choice along the DTW path, plus a cross-entropy.
    """
    a, r, logit = y[..., :133], rested(y), y[..., 133:135]
    q = logit.float().sigmoid()
    (ba, ha), (br, hr) = joints(fk, a), joints(fk, r)
    T, n = B["fm"].float().sum(1), B["fm"].sum(1).tolist()

    def cd(u, v):
        return torch.cdist(u.float(), v.float())

    with torch.no_grad():
        C = [cd(ba[:, :, k], B["body"][:, :, k]) for k in range(12)]
        for s in (0, 1):
            for k in JOINT[s]:
                C[k] = (1 - q[:, :, None, s]) * C[k] + q[:, :, None, s] * cd(br[:, :, k], B["body"][:, :, k])
        P = [paths(torch.stack(C).mean(0), n, n)]
        for s in (0, 1):
            c1, c0 = (torch.stack([cd(h[:, :, s, k], B["hands"][:, :, s, k]) for k in range(21)]).mean(0) for h in (ha, hr))
            P.append(paths((1 - q[:, :, None, s]) * c1 + q[:, :, None, s] * c0, n, n))

    def d(z):
        return F.pad(z[:, 1:] - z[:, :-1], (0, 0) * (z.dim() - 2) + (0, 1))

    ok = B["ok"].float()
    okv = ok * F.pad(ok[:, 1:], (0, 0, 0, 1))
    side = torch.full((12,), -1, device=y.device)
    for s in (0, 1):
        side[JOINT[s]] = s
    own = side >= 0
    pside = torch.full((133,), -1, device=y.device)
    for s in (0, 1):
        pside[ARM[s]] = s
    pown = pside >= 0
    # body
    i, j, w = P[0]
    w = w / T[:, None] / len(y)
    wv = w * (j < (T[:, None] - 1))
    okj, okvj, qi = pick(ok, j), pick(okv, j), pick(q, i)
    use = torch.where(own, okj[..., side.clamp_min(0)], 1.0)  # 1: the signing pose explains this joint, 0: the rest pose
    da, dr = (pick(ba, i) - pick(B["body"], j)).norm(dim=-1), (pick(br, i) - pick(B["body"], j)).norm(dim=-1)
    geo = 10 * ((use * da + (1 - use) * dr).mean(-1) * w).sum()
    g = qi[..., side.clamp_min(0)] * own
    gate = 10 * (((1 - g) * da.detach() + g * dr.detach()).mean(-1) * w).sum()
    puse = torch.where(pown, okj[..., pside.clamp_min(0)], 1.0)
    xa, xr, xg = pick(a, i), pick(r, i), pick(B["x"], j)
    dx = puse * F.smooth_l1_loss(xa, xg, beta=0.5, reduction="none") + (1 - puse) * F.smooth_l1_loss(xr, xg, beta=0.5, reduction="none")
    pose = ((dx[..., :30].mean(-1) + 0.3 * dx[..., 120:].mean(-1)) * w).sum()
    uv = torch.where(own, okvj[..., side.clamp_min(0)], 1.0)
    rv = torch.where(own, pick((1 - ok) * F.pad(1 - ok[:, 1:], (0, 0, 0, 1)), j)[..., side.clamp_min(0)], 0.0)
    va, vr = (pick(d(ba), i) - pick(d(B["body"]), j)).norm(dim=-1), (pick(d(br), i) - pick(d(B["body"]), j)).norm(dim=-1)
    vel = 10 * ((uv * va + rv * vr).mean(-1) * wv).sum()
    gone = 0
    for s in (0, 1):
        i, j, w = P[s + 1]
        w = w / T[:, None] / len(y)
        wv = w * (j < (T[:, None] - 1))
        u, o, p1 = slice(30 + 45 * s, 75 + 45 * s), pick(ok[..., s], j), pick(q[..., s], i)
        pose = pose + 0.5 * (F.smooth_l1_loss(pick(a[..., u], i), pick(B["x"][..., u], j), beta=0.5, reduction="none").mean(-1) * o * w).sum()
        ref = pick(B["hands"][:, :, s], j)
        d1, d0 = (pick(ha[:, :, s], i) - ref).norm(dim=-1).mean(-1), (pick(hr[:, :, s], i) - ref).norm(dim=-1).mean(-1)
        geo = geo + 5 * ((o * d1 + (1 - o) * d0) * w).sum()
        gate = gate + 5 * (((1 - p1) * d1.detach() + p1 * d0.detach()) * w).sum()
        vel = vel + 5 * ((pick(d(ha[:, :, s]), i) - pick(d(B["hands"][:, :, s]), j)).norm(dim=-1).mean(-1) * pick(okv[..., s], j) * wv).sum()
        gone = gone + 0.5 * (F.binary_cross_entropy_with_logits(pick(logit[..., s], i), 1 - o, reduction="none") * w).sum()
    return pose, geo + gate, vel, gone


def smooth(v, m, width=9):
    """moving average over the valid frames; v [B,T,S], m [B,T]"""
    if width < 2:
        return v * m[..., None]
    k = m[:, None].float()

    def pool(z):
        return F.avg_pool1d(z, width, 1, width // 2, count_include_pad=False)

    return (pool(v.transpose(1, 2) * k) / pool(k).clamp_min(1e-6)).transpose(1, 2) * m[..., None]


def early(hard, fm, move=5):
    """0/1 state [B,T,2] -> weight of the rest pose: 1 wherever the hand is gone, falling to 0 over the frames around"""
    k = move // 2
    return smooth(F.max_pool1d(hard.transpose(1, 2), 2 * k + 1, 1, k).transpose(1, 2), fm, move) if k else hard


def settle(x, fm, cut=0.2, decide=1, move=5):
    """[B,T,159] -> [B,T,135]: every arm follows the pose of its predicted state

    Rest is decided frame by frame where its probability is above `cut` (`decide` > 1: after a moving average). The arm
    is already down when the hand goes and comes up after it is back, over `move` frames (scan in rest_smooth.py). The two
    last channels keep the decision as logits. Hands stay as generated; export() puts in the constant pose.
    cut None: both poses are mixed by the predicted probability instead of deciding.
    """
    r, p = rested(x), smooth(x[..., 133:135].float().sigmoid(), fm, decide)
    hard, y = p if cut is None else (p > cut).float(), x[..., :133].clone()
    soft = hard if cut is None else early(hard, fm, move)
    for s in (0, 1):
        y[..., ARM[s]] = (1 - soft[..., s, None]) * y[..., ARM[s]] + soft[..., s, None] * r[..., ARM[s]]
    return torch.cat((y, torch.logit(hard.clamp(3e-4, 1 - 3e-4))), -1)


_ZERO = {}


def zero():
    """the constant pose that the references hold where a hand was not found"""
    if "z" not in _ZERO:
        _ZERO["z"] = _ZERO.setdefault("fk", fk_model()).normalize(torch.zeros(1, 133, device=DEV))[0]
    return _ZERO["z"]


def export(x, n, cut=0.2, decide=1):
    """[B,T,135] -> list of [n,133]: frames whose hand is predicted as missing hold the references' constant pose

    cut None: the hand is mixed with the constant pose by the predicted probability (the hand relaxes gradually).
    """
    fm = torch.arange(x.shape[1], device=x.device)[None] < torch.tensor(list(n), device=x.device)[:, None]
    if x.shape[-1] == 159:
        x, cut, decide = settle(x, fm, cut, decide), None if cut is None else 0.5, 1  # decided already
    x, p = x[..., :133].clone(), smooth(x[..., 133:].float().sigmoid(), fm, decide)
    m = p if cut is None else (p > cut).float()
    for s in (0, 1):
        u = slice(30 + 45 * s, 75 + 45 * s)
        x[..., u] = (1 - m[..., s, None]) * x[..., u] + m[..., s, None] * zero()[u].to(x.dtype)
    return [x[b, :k].cpu().numpy() for b, k in enumerate(n)]


def fill(plans, data, K=0, hard=False):
    """list of (signs, top-5 per position or None) -> candidate ids, probabilities, mask"""
    U = len(data.vocab)
    K = max(K, max(len(p) for p, _ in plans) + 2)
    g = np.full((len(plans), K, 5), U)
    w, m = np.zeros((len(plans), K, 5), np.float32), np.zeros((len(plans), K), bool)
    for b, (p, top) in enumerate(plans):
        n = len(p) + 2
        g[b, 0, 0], g[b, n - 1, 0], w[b, 0, 0], w[b, n - 1, 0], m[b, :n] = data.ix["<s>"], data.ix["</s>"], 1, 1, True
        for k, q in enumerate(p):
            c = [(q, 1.0)]
            if top is not None:
                own = dict(map(tuple, top[k])).get(q, 0.0)
                c = [(q, own)] + ([] if hard else [z for z in map(tuple, top[k]) if z[0] != q][:4])
            for r, (z, pr) in enumerate(c):
                g[b, k + 1, r], w[b, k + 1, r] = data.ix.get(z, U), pr
    return tuple(torch.from_numpy(z).to(DEV) for z in (g, w, m))


@torch.no_grad()
def generate(net, data, plans, totals, signer=None, bs=64, hard=False):
    net.eval()
    out = []
    for q in range(0, len(plans), bs):
        P, N = plans[q : q + bs], totals[q : q + bs]
        g, w, gm = fill(P, data, hard=hard)
        n = torch.tensor(N, device=DEV)
        with torch.autocast("cuda", torch.bfloat16):
            x = marginal(net, data, g, gm, w, n, (max(N) + 3) // 4 * 4, signer)
        out += export(x, N)
    net.train()
    return out


def marginal(net, data, g, gm, w, n, T, signer=None, ld=None, both=False):
    """signer None: hidden-signer token; an index: that signer; "share": every training signer renders the same plan on
    one time line and the poses are averaged with the signers' shares of the training clips"""
    V = len(data.signers)
    if signer == "share":
        r = np.array([data.d["signer"].count(k) for k in data.signers], float)
        mix = [(k, float(v)) for k, v in enumerate(r / r.sum())]
    else:
        mix = [(V if signer is None else signer, 1.0)]
    enc = [(v, torch.full((len(g),), k, device=g.device)) for k, v in mix]
    enc = [(v, s, *net.encode(g, gm, s, w)) for v, s in enc]
    ld = sum(v * e.float() for v, _, _, e in enc) if ld is None else ld
    L = layout(ld, gm, n, T)
    x = sum(v * net(h, *L, s).float() for v, s, h, _ in enc)
    return (x, ld) if both else x


def oracle_signer(f, c, data):
    from signer_text import val_signers

    norm = {str(k).lstrip("0") or "0": i for i, k in enumerate(data.signers)}
    sig = [data.si.get(k, norm.get(str(k).lstrip("0") or "0")) for k in val_signers(c, pack(c, "val")["names"])]
    out = [None] * len(sig)
    for k in sorted({q for q in sig if q is not None}) + [None]:
        i = [q for q in range(len(sig)) if sig[q] == k]
        for a, x in zip(i, f(i, k) if i else ()):
            out[a] = x
    return out


def load_plan(c, name):
    q = json.load(open(ROOT / "plan" / f"{c}_{name}.json"))
    return [tuple(q[str(i)]) for i in range(len(q))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--every", type=int, default=2000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--vel", type=float, default=1.0)
    p.add_argument("--pose", type=float, default=1.0)
    p.add_argument("--unk", type=float, default=0.05)
    p.add_argument("--sep", action="store_true")
    p.add_argument("--hard", action="store_true")
    p.add_argument("--pmix", type=float, default=0.5)
    p.add_argument("--init", default=None)
    p.add_argument("--plan", default="plan")
    p.add_argument("--splice", type=float, default=0.0)
    p.add_argument("--sdrop", type=float, default=0.15)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--raw", action="store_true", help="treat the constant pose of lost hands as ordinary motion (what V23 does)")
    p.add_argument("--arms", action="store_true", help="two-state arms: signing pose, rest pose, probability of rest")
    p.add_argument("--mode", default="soft", choices=("soft", "hard", "plain"))
    p.add_argument("--gate", type=float, default=-1.0, help=">= 0: expected-cost training of the missing-hand output; value = weight of the extra BCE")
    A = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(0)
    data, fk = Data(A.corpus), fk_model()
    Net.extra = 26 if A.arms else 2
    data.splice = A.splice
    if A.raw:
        data.ok[:] = True
    U, V = len(data.vocab), len(data.signers)
    net, ema = (Net(U, V, A.d, A.layers, False, A.drop).to(DEV) for _ in range(2))
    if A.init:
        st = torch.load(ROOT / "ckpt" / f"{A.corpus}_{A.init}.pt", weights_only=False, map_location=DEV)
        assert st["vocab"] == data.vocab
        print("missing", net.load_state_dict(st["state"], strict=False).missing_keys)
    ema.load_state_dict(net.state_dict())
    net.mode = ema.mode = A.mode
    opt = torch.optim.AdamW(net.parameters(), A.lr, betas=(0.9, 0.99), weight_decay=A.wd, fused=True)
    S, total = Scorer(A.corpus, fk), frames(A.corpus)
    cv = load_plan(A.corpus, A.plan + "_train") if A.pmix else None
    plans = dict(gt=[(g, None) for g in S.gloss], pred=load_plan(A.corpus, A.plan))
    keep, t0, log, pool = np.array(data.keep), time.time(), [], []
    for it in range(1, A.steps + 1):
        for q in opt.param_groups:
            q["lr"] = A.lr * min(1, it / 500) * (0.5 * (1 + math.cos(math.pi * it / A.steps)) + 1e-3)
        if not pool:
            o = rng.permutation(keep)
            o = o[np.argsort(data.len[o] + rng.uniform(-12, 12, len(o)))]
            pool = [o[s : s + A.bs] for s in range(0, len(o) - A.bs + 1, A.bs)]
            pool = [pool[k] for k in rng.permutation(len(pool))]
        ids = pool.pop()
        B = data.batch(ids, rng)
        use = [bool(A.pmix and rng.random() < A.pmix and cv[i][0]) and b not in B["cut"] for b, i in enumerate(ids)]
        P = [cv[i] if u else ([], None) for i, u in zip(ids, use)]
        g, w, gm = fill(P, data, B["g"].shape[1], A.hard)
        real = F.pad(B["gm"], (0, g.shape[1] - B["g"].shape[1])) & ~torch.tensor(use, device=DEV)[:, None]
        g[..., 0] = torch.where(real, F.pad(B["g"], (0, g.shape[1] - B["g"].shape[1]), value=U), g[..., 0])
        own0 = torch.tensor(use, device=DEV)[:, None]
        w[..., 0], gm = torch.where(own0, w[..., 0], real.float()), torch.where(own0, gm, real)
        e = g.shape[1] - B["g"].shape[1]
        a, z, own = F.pad(B["a"], (0, e)), F.pad(B["e"], (0, e)), torch.tensor(use, device=DEV)
        w = w * (torch.rand(w.shape[:2], device=DEV) >= A.unk)[..., None]
        s = torch.where(torch.rand(len(g), device=DEV) < A.sdrop, V, B["s"])
        with torch.autocast("cuda", torch.bfloat16):
            h, ld = net.encode(g, gm, s, w)
            a1, z1, i1, _ = layout(ld.detach(), gm, B["fm"].sum(1), B["idx"].shape[1])
            L = [torch.where(own[:, None], u, v) for u, v in ((a1, a), (z1, z), (i1, B["idx"]))]
            y = net(h, *L, B["fm"], s)
        pose, geo, vel, gone = two_state(fk, y.float(), B) if A.arms else losses(fk, y.float(), B, A.sep) if A.gate < 0 else gated(fk, y.float(), B)
        gmf = (gm & ~own[:, None]).float()
        dur = (F.smooth_l1_loss(ld.float(), (z - a).clamp_min(1).float().log(), reduction="none") * gmf).sum() / gmf.sum().clamp_min(1)
        loss = A.pose * pose + geo + A.vel * vel + 0.2 * dur + (0.2 if A.gate < 0 else A.gate) * gone
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            r = min(0.999, (1 + it) / (10 + it))
            for u, v in zip(ema.parameters(), net.parameters()):
                u.lerp_(v, 1 - r)
        log.append(torch.stack((pose, geo, vel, gone, dur, gn)).detach())
        if it % 500 == 0:
            print(it, "pose %.3f geo %.3f vel %.3f gone %.3f dur %.3f gn %.2f" % tuple(torch.stack(log).mean(0).tolist()), f"{it / (time.time() - t0):.1f} it/s", flush=True)
            log = []
        if it % A.every == 0 or it == A.steps:
            for k, who in (("gt", "share"), ("pred", "share"), ("pred", None)):
                q, tag = generate(ema, data, plans[k], total, signer=who, hard=A.hard), f"{A.name}_{k}" + ("" if who else "_hidden")
                S(tag, q, dict(step=it))
                save(f"{A.corpus}_{tag}", q)
    torch.save(dict(state=ema.state_dict(), vocab=data.vocab, signers=data.signers, args=vars(A)), ROOT / "ckpt" / f"{A.corpus}_{A.name}.pt")
    x = oracle_signer(lambda i, k: generate(ema, data, [plans["pred"][q] for q in i], [total[q] for q in i], signer=k), A.corpus, data)
    S(f"{A.name}_pred_signer", x)  # the true signer is not known to a text-only system; upper bound only
    save(f"{A.corpus}_{A.name}_pred_signer", x)


if __name__ == "__main__":
    main()
