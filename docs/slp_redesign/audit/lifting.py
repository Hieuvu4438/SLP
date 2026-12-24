"""How the method gave movement back to a rendering before it separated slow and fast movement; kept so that the experiments
of doc 03 can be repeated: the lift of frequency bands, and the mixture of the lifted rendering and the transported motion.
"""

import numpy as np
import torch

import methods.plan_render_refine.method as M
from methods.plan_render_refine.renderer import slower
from methods.plan_render_refine.transport import Transport, carry

GROUPS = [slice(0, 30), slice(120, 123), slice(123, 133)]  # trunk + arms, jaw, expression
BANDS = dict(band=[1, 3], band_face=[0, 3])


def between(y, mask, low, high):
    """movement of y [B,T,D] between two frequencies in Hz; low 0 = all but the mean of the clip. Half of the power is left at the
    borders, as at that time; `slower` leaves half of the amplitude, a quarter of the power"""
    return slower(y, mask, high * 2**0.5) - slower(y, mask, low * 2**0.5)


def added(y, mask, flat, cut, lift, band=(1, 3), band_face=(0, 3)):
    """movement that the lift adds to the settled rendering of y; lift = factor of trunk + arms, jaw, expression"""
    z, lift = y.clone(), np.broadcast_to(lift, 3).tolist()
    for u, k, b in zip(GROUPS, lift, (band, band_face, band_face)):
        if k != 1:
            z[..., u] += (k - 1) * between(y[..., u], mask, *b)
    return settle(z, mask, flat, cut)[0] - settle(y, mask, flat, cut)[0]


settle = M.settle


def rendered(m, *args, lift=1):
    """m._render(*args) and, as a sixth value, the movement that a lift adds"""
    seen = {}

    def spy(y, mask, flat, cut):
        seen.update(y=y, mask=mask, flat=flat, cut=cut)
        return settle(y, mask, flat, cut)

    M.settle = spy
    try:
        out = m._render(*args)
    finally:
        M.settle = settle
    return *out, added(**seen, lift=lift, **{k: args[-1].get(k, v) for k, v in BANDS.items()})


def decoder(m, lift):
    """decoding with hp["way"] = share of the way from the lifted rendering to the transported motion (one number, or trunk + arms,
    fingers, face). A flow that samples is not mixed; its output is lifted."""

    @torch.no_grad()
    def decode(plans, texts, frames, hp, gen):
        styles, n = m._styles(hp["signer"]), torch.tensor(frames, device=m.dev)
        who = [(torch.full((len(plans),), k, device=m.dev), w) for k, w in styles]
        *_, more = rendered(m, m.renderer, plans, texts, n, who, hp, lift=lift)
        way = np.broadcast_to(hp.get("way", 0), 3).tolist()
        kind = isinstance(m.refiner, Transport)
        x, gone = plain(plans, texts, frames, hp | dict(slow=0) | (dict(refine_steps=0) if kind else {}), gen)
        if not kind or not np.any(way) or not hp["refine_steps"]:
            return x + more, gone
        mask = torch.arange(x.shape[1], device=m.dev)[None] < n[:, None]
        with m._amp():
            y = carry(m.refiner, x, gone, mask, m.sigma, m.hparams["refiner"]["start"], hp["refine_steps"], gen)
        w = torch.tensor([way[0]] * 30 + [way[1]] * 90 + [way[2]] * 13, dtype=y.dtype, device=m.dev)
        return torch.lerp(x + more, y, w), gone

    plain = m._decode
    return decode


def factors(m, train, texts, most=2.0):
    """what training clips move more than the renderings of these sentences, per group, between 1 and `most`"""
    hp, rng = m.hparams["decode"], np.random.default_rng(0)
    clips = [train.targets[int(i)] for i in rng.choice(len(train), min(512, len(train)), replace=False)]
    texts = [texts[int(i)] for i in rng.choice(len(texts), min(256, len(texts)), replace=False)]
    x = m._generate(m._plans(texts), texts, m.length(m.words.summary(texts)), hp | dict(refine_steps=0))
    return [min(max(a / max(b, 1e-6), 1.0), most) for a, b in zip(moving(m, clips), moving(m, x))]


def moving(m, clips):
    """median over clips of the size of the movement: wrists, jaw, expression, each in its band, in the middle 80 % of a clip"""
    d, middle = [], lambda v: v[len(v) // 10 : max(len(v) - len(v) // 10, len(v) // 10 + 1)]
    for x in clips:
        x = torch.as_tensor(np.asarray(x, np.float32), device=m.dev)
        w, k = m._joints(x)[0][:, 5:7], torch.ones(1, len(x), device=x.device)
        b = between(w.flatten(1)[None], k, *BANDS["band"])[0].view_as(w)
        face = [middle(between(x[None, :, u], k, *BANDS["band_face"])[0]).square().sum(-1).mean().sqrt() for u in GROUPS[1:]]
        d.append(torch.stack((middle(b).square().sum(-1).mean(0).sqrt().mean(), *face)))
    return torch.stack(d).median(0).values.tolist()
