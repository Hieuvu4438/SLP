"""Oracle feasibility: if the intended sign and its rough time were known, which pull helps? (GPU)

Starts from V23 validation motion, edits only codec latents, decoder frozen. Targets are sign
statistics from TRAIN ground truth, never the reference clip. The sign label and its window come
from the validation annotation, so this bounds a method and is not one.

mean_cm    squared distance to the sign's mean segment, every point in centimetres
mean       same target, each articulator divided by its pooled within-sign variance
exemplar   same metric, target is the nearest single real training rendition of the sign
exemplar+c exemplar plus cross-entropy over all signs, each scored by its nearest rendition
reader     CTC loss of the frozen gloss reader (recog.py) on the whole clip, no geometric target
wrong      exemplar towards another sign with a similar training count (negative control)

`oracle_id.py proto` runs start, mean, exemplar plus two learned-prototype targets, an approximation
of SRPro (ACM MM 2026) written from its abstract only, not a reproduction:
proto      cosine distance to one learned prototype per gloss, in the space of an encoder trained
           on the same target-signer renditions the other arms use
proto+c    cross-entropy over the cosine similarities to all prototypes

`oracle_id.py budget` limits how far the latents may move, because a trained network moves little.
Arm `x@r` keeps the per-clip RMS change, in latent standard deviations, at or below r.
clean      as exemplar, but only renditions closer to their own sign than to any other (leave-one-out)
rel        cross-entropy over all signs, each scored by its nearest clean rendition, no absolute pull
clean+rel  both
lda        relative loss in the learned metric `SignModel`, estimated on the target signers only
clean+lda  clean plus lda
`oracle_id.py metric` is `budget` with only clean+rel, lda and clean+lda, printed next to `start`.
It also prints the RMS change that trained arms made to the same clips, to place the budgets.
"""

import collections
import sys

import numpy as np
import pandas as pd
import torch
from common import CKPT, OUT, bundle, load, split
from critical import ART, build
from probes import measure, state
from signs import ARCHIVE, PART, STEPS, _fast_dtw_path, cost, cut, fit, spans
from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments
from recog import Reader, decode, rates
from torch.nn.utils.rnn import pad_sequence

from methods.chereme_anchor_flow.geometry import KinemaSMPLX, extract_chereme_state
from methods.chereme_anchor_flow.ses.loss import SignModel


TAU = 0.15  # chosen on TRAIN only, see tau.py


class Proto(torch.nn.Module):
    """Segment encoder with one learned unit prototype per gloss."""

    def __init__(self, d, k, h=128, e=64):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Conv1d(d, h, 3, padding=1), torch.nn.GELU(), torch.nn.Dropout(0.2),
                                        torch.nn.Conv1d(h, h, 3, padding=1), torch.nn.GELU())
        self.out = torch.nn.Linear(2 * h, e)
        self.p = torch.nn.Parameter(torch.randn(k, e))

    def forward(self, x):  # cosine similarity to every prototype
        q = self.body(x.transpose(1, 2))
        q = self.out(torch.cat([q.mean(-1), q.amax(-1)], -1))
        return torch.nn.functional.normalize(q, dim=-1) @ torch.nn.functional.normalize(self.p, dim=-1).T


def fit_proto(x, y, k, epochs=14):
    torch.manual_seed(0)
    net = Proto(x.shape[2], k)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.02)
    x, y = torch.as_tensor(x).float(), torch.as_tensor(y)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * (len(x) // 256 + 1))
    for _ in range(epochs):
        for q in torch.randperm(len(x)).split(256):
            loss = torch.nn.functional.cross_entropy(net(x[q] + 0.05 * torch.randn_like(x[q])) / 0.1, y[q])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval().requires_grad_(False)


def main():
    extra = "proto" in sys.argv[1:]
    metric = "metric" in sys.argv[1:]
    budget = metric or "budget" in sys.argv[1:]
    arms = ("start", "mean", "exemplar", "proto", "proto+c") if extra else ("start", "mean_cm", "mean", "exemplar", "exemplar+c", "reader", "wrong")
    if budget:
        arms = ("start", *(f"{a}@{r}" for r in (0.15, 0.3, 0.6) for a in ("mean", "exemplar", "clean", "rel", "clean+rel", "reader")))
    if metric:
        arms = ("start", *(f"{a}@{r}" for r in (0.3, 0.6) for a in ("clean+rel", "lda", "clean+lda")))
    torch.cuda.set_per_process_memory_fraction(0.2)
    seg = build()
    n = collections.Counter(g for g, *_ in seg["train"])
    glosses = sorted(g for g, k in n.items() if k >= 12)
    ix = {g: i for i, g in enumerate(glosses)}
    by, other = collections.defaultdict(list), collections.defaultdict(list)
    who = sorted({q for _, q, _, _ in seg["train"]})
    size = collections.Counter(q for _, q, _, _ in seg["train"])
    half = set()
    for q in sorted(who, key=lambda q: -size[q]):  # signer-disjoint halves of similar size
        if sum(size[k] for k in half) + size[q] <= 0.55 * sum(size.values()):
            half.add(q)
    print("target signers", sorted(half), "judge signers", sorted(set(who) - half), flush=True)
    for g, q, _, x in seg["train"]:
        if g in n:
            (by if q in half else other)[g].append(x)
    glosses = sorted(g for g in by if len(by[g]) >= 6 and len(other[g]) >= 6)
    ix = {g: i for i, g in enumerate(glosses)}
    mean = np.stack([np.mean(by[g], 0) for g in glosses])
    x = np.concatenate([np.stack(other[g]) for g in glosses])
    y = np.concatenate([[ix[g]] * len(other[g]) for g in glosses])
    nets = [fit(x, y, len(glosses), k) for k in range(3)]  # never sees a target rendition or its signer
    judge = lambda z: sum(m(z).log_softmax(-1) for m in nets)
    if extra:
        proto = fit_proto(np.concatenate([np.stack(by[g]) for g in glosses]), np.concatenate([[ix[g]] * len(by[g]) for g in glosses]), len(glosses))
        print("prototype encoder on the judge signers' segments, top1", round(float((proto(torch.as_tensor(x).float()).argmax(-1) == torch.as_tensor(y)).float().mean()), 3), flush=True)
        proto = proto.cuda()
    within = np.stack([np.concatenate([np.full(s.stop - s.start, np.var(by[g], 0, ddof=1)[:, s].sum(-1).mean()) for s in ART.values()]) for g in glosses])
    cnt = np.array([len(by[g]) for g in glosses])[:, None]
    pooled = (within * cnt).sum(0) / cnt.sum()
    mu = torch.tensor(mean).cuda().float()
    K = 24
    pick = np.random.default_rng(1)
    bank = torch.tensor(np.stack([np.stack(by[g])[pick.choice(len(by[g]), K, replace=len(by[g]) < K)] for g in glosses])).cuda().float()
    pool = torch.tensor(pooled).cuda().float()
    if metric:
        e_ = torch.tensor(np.concatenate([np.stack(by[g]) for g in glosses])).cuda().float()
        model = SignModel(e_, torch.tensor(np.repeat(np.arange(len(glosses)), cnt[:, 0])).cuda(), torch.tensor(cnt[:, 0]).cuda(), least=6)
        q_ = model.logits(torch.as_tensor(x).cuda().float()).argmax(-1).cpu() == torch.as_tensor(y)
        print("learned metric, target signers -> judge signers, top1", round(float(q_.float().mean()), 3), "temperature", model.temperature, flush=True)
    if budget:  # verified renditions of the target half
        w_ = pooled**-0.5
        flat = lambda q: (q * w_).reshape(len(q), -1)
        ref_ = flat(mean)
        tight, kept = [], 0
        for j, g in enumerate(glosses):
            e = np.stack(by[g])
            loo = (mean[j] * len(e) - e) / (len(e) - 1)
            own_ = ((flat(e) - flat(loo)) ** 2).sum(-1)
            dist = ((flat(e)[:, None] - ref_[None]) ** 2).sum(-1)
            dist[:, j] = np.inf
            rank = (dist < own_[:, None]).sum(1)
            keep = np.argsort(rank, kind="stable")[: max(int((rank == 0).sum()), min(4, len(e)))]
            kept += int((rank == 0).sum())
            tight.append(e[pick.choice(keep, K, replace=len(keep) < K)])
        tight = torch.tensor(np.stack(tight)).cuda().float()
        print("verified share", round(kept / int(cnt.sum()), 3), flush=True)
    cmw = torch.tensor(np.concatenate([[12.0] * 6, [0.0] * 12, [3.0] * 30]) ** 2).cuda().float()
    dims = torch.tensor(np.concatenate([[v.stop - v.start] * (v.stop - v.start) for v in ART.values()])).cuda().float()
    cmw = cmw / (cmw * pool / dims).sum() * len(ART)  # expected value 1 on within-sign variation, as in `mean`

    va = split("phoenix")
    lab, fr = alignments(ARCHIVE, "dev")
    s_va = {i: [r for r in v if r[0] in ix] for i, v in spans(va, "dev", lab, fr).items()}
    ids = sorted((i for i, v in s_va.items() if v), key=lambda i: len(va.targets[i]))
    free = load("phoenix_free")
    b = bundle(CKPT["phoenix"])
    codec, fk = b.codec, b.fk
    del b.llm
    torch.cuda.empty_cache()
    cpu = KinemaSMPLX().eval()
    rd = torch.load(OUT / "phoenix_reader.pt", weights_only=False)
    gix = {g: q for q, g in enumerate(rd["vocab"])}
    net = Reader(81, len(gix)).cuda().eval()
    net.load_state_dict(rd["state"])
    net.requires_grad_(False)
    heard = collections.defaultdict(lambda: ([], []))
    rng = np.random.default_rng(0)
    order = np.argsort(cnt[:, 0])
    pos = {int(k): p for p, k in enumerate(order)}

    def feats(z, tm):
        d = codec.decode(z, tm, fk)
        r, e = d.rot41.float(), d.expr.float()
        k, t = r.shape[:2]
        j, lh, rh = fk.forward_from_rotmats(r.reshape(-1, 41, 3, 3), e.reshape(-1, 10), chunk=2048)
        s = extract_chereme_state(j.view(k, t, -1, 3), lh.view(k, t, 21, 3), rh.view(k, t, 21, 3))
        tips = torch.stack((s["lhand_c"], s["rhand_c"]), 3)[:, :, [4, 6, 8, 10, 12, 14, 16, 18, 20]].transpose(2, 3)
        full = torch.cat([s["landmarks"][:, :, [2, 3, 6]].reshape(k, t, 9) / 0.12, s["landmarks"][:, :, :2].reshape(k, t, 6) / 0.12,
                          s["palm_rot"][..., :2].reshape(k, t, 12) / 0.6, tips.reshape(k, t, 54) / 0.03], -1)
        return d.pose_133, full, torch.cat(
            [
                s["landmarks"][:, :, 2:4].reshape(k, t, 6) / 0.12,
                s["palm_rot"][..., :2].reshape(k, t, 12) / 0.6,
                torch.stack((s["lhand_c"], s["rhand_c"]), 2)[:, :, :, 4::4].reshape(k, t, 30) / 0.03,
            ],
            -1,
        )

    rows, moved, shift = [], {}, {}
    for s in range(0, len(ids), 16):
        chunk = ids[s : s + 16]
        clips = [torch.tensor(free[i]).float().cuda() for i in chunk]
        data = pad_sequence(clips, batch_first=True)
        mask = pad_sequence([torch.ones(len(c), dtype=torch.bool) for c in clips], batch_first=True).cuda()
        with torch.no_grad():
            z0, tm, _ = codec.encode(data, mask, fk)
        win, true = [], []
        with torch.no_grad():
            gs = {i: state(cpu, va.targets[i]) for i in chunk}
        for k, i in enumerate(chunk):
            with torch.no_grad():
                p = state(cpu, free[i])
            a, r = _fast_dtw_path(cost(p[0], gs[i][0]))
            for g, lo, hi in s_va[i]:
                m = (r >= lo) & (r < hi)
                win.append((k, int(a[m].min()), int(a[m].max()) + 1))
                true.append(ix[g])
        true = np.array(true)
        # A wrong sign of similar training frequency
        wrong = np.array([order[(pos[int(g)] + rng.choice([-3, -2, -1, 1, 2, 3])) % len(order)] for g in true])
        t = torch.tensor(np.stack([np.linspace(u, max(u + 1, v - 1), STEPS) for _, u, v in win])).cuda().float()
        k = torch.tensor([w[0] for w in win]).cuda()
        end = torch.tensor([len(clips[w[0]]) - 1 for w in win]).cuda()[:, None]
        lo = torch.minimum(t.floor().long(), end)
        hi, w = torch.minimum(lo + 1, end), (t - t.floor())[..., None]

        def pieces(f):
            return (1 - w) * f[k[:, None], lo] + w * f[k[:, None], hi]

        std = z0[tm].std(0)
        if budget:
            for a in ("b1", "set015", "set100"):
                if (OUT / "pred" / f"phoenix_{a}.npz").exists():
                    moved.setdefault(a, load(f"phoenix_{a}"))
                    q = pad_sequence([torch.tensor(np.asarray(moved[a][i])).float().cuda() for i in chunk], batch_first=True)
                    with torch.no_grad():
                        z1 = codec.encode(q, mask, fk)[0]
                    shift.setdefault(a, []).extend(float((((z1 - z0) / std)[c_][tm[c_]]).square().mean().sqrt()) for c_ in range(len(chunk)))
        for name in arms:
            arm, _, radius = name.partition("@")
            lab_ = torch.tensor(wrong if arm == "wrong" else true).cuda()
            d = torch.zeros_like(z0, requires_grad=True)
            if arm != "start":
                opt = torch.optim.Adam([d], 0.03)
                for _ in range(40):
                    _, full, f = feats(z0 + d * std, tm)
                    f = pieces(f)
                    if arm == "reader":
                        lp, ln = net(full, mask)
                        y_ = [torch.tensor([gix[g] for g in va.inputs[i]["gloss"].split() if g in gix]) for i in chunk]
                        loss = torch.nn.functional.ctc_loss(lp.transpose(0, 1), torch.cat(y_).cuda(), ln.cpu(), torch.tensor([len(q) for q in y_]), zero_infinity=True)
                    elif arm == "proto":
                        loss = 5 * (1 - proto(f)[torch.arange(len(f)), lab_]).mean()
                    elif arm == "proto+c":
                        loss = torch.nn.functional.cross_entropy(proto(f) / 0.1, lab_)
                    elif arm == "mean_cm":
                        loss = ((f - mu[lab_]).square() * cmw).mean() * 48 / len(ART)
                    elif arm == "mean":
                        loss = ((f - mu[lab_]).square() / pool).mean(1).sum(-1).mean() / len(ART)
                    elif budget and arm != "exemplar":
                        loss = 0.0
                        if arm.startswith("clean"):
                            loss = (((f[:, None] - tight[lab_]).square() / pool).mean(2).sum(-1) / len(ART)).min(1).values.mean()
                        if arm.endswith("lda"):
                            loss = loss + torch.nn.functional.cross_entropy(model.logits(f), lab_)
                        if arm.endswith("rel"):
                            z = torch.cdist((f / pool.sqrt()).flatten(1), (tight / pool.sqrt()).flatten(0, 1).flatten(1)).square().view(len(f), len(glosses), K) / STEPS / len(ART)
                            loss = loss + torch.nn.functional.cross_entropy(-z.min(-1).values / TAU, lab_)
                    else:
                        q = ((f[:, None] - bank[lab_]).square() / pool).mean(2).sum(-1) / len(ART)
                        loss = q.min(1).values.mean()
                        if arm.endswith("+c"):
                            r = f / pool.sqrt()
                            e = (bank / pool.sqrt()).flatten(0, 1).flatten(1)
                            z = torch.cdist(r.flatten(1), e).square().view(len(f), len(glosses), K) / STEPS / len(ART)
                            loss = loss + 0.5 * torch.nn.functional.cross_entropy(-z.min(-1).values / 0.25, lab_)
                    loss = loss + 0.05 * d[tm].square().mean() + 0.02 * (d[:, 1:] - d[:, :-1]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if radius:
                        with torch.no_grad():
                            size_ = ((d.square() * tm[..., None]).sum((1, 2)) / (tm.sum(1) * d.shape[-1])).sqrt()
                            d.mul_((float(radius) / size_.clamp_min(1e-9)).clamp_max(1.0)[:, None, None])
            with torch.no_grad():
                pose, full, f = feats(z0 + d * std, tm)
                logits = judge(pieces(f).cpu())
                own = (proto(pieces(f)).argmax(-1) == lab_).float().cpu().numpy() if extra else np.full(len(win), np.nan)
                hyp = decode(net, [full[c][: len(clips[c])].cpu() for c in range(len(chunk))])
                heard[name][0].extend(hyp)
                heard[name][1].extend([[gix.get(g, -1) for g in va.inputs[i]["gloss"].split()] for i in chunk])
            pose = pose.float().cpu().numpy()
            for c, i in enumerate(chunk):
                m = np.array([q[0] == c for q in win])
                with torch.no_grad():
                    st = state(cpu, pose[c][: len(clips[c])])
                o = measure(st, gs[i])
                rk = [(int((logits[q] > logits[q, true[q]]).sum()), int((logits[q] > logits[q, wrong[q]]).sum()), cnt[true[q], 0]) for q in np.flatnonzero(m)]
                rows.append(dict(arm=name, idx=i, own=own[m].mean(), top1=np.mean([a == 0 for a, _, _ in rk]), top5=np.mean([a < 5 for a, _, _ in rk]), wrong1=np.mean([b == 0 for _, b, _ in rk]), n=len(rk),
                                 move=float(d[c][tm[c]].square().mean().sqrt()), **{q: o[q] for q in ("body", "hand", "body_step", "hand_step", "wrist", "so3", "tip", "tip_world", "amp", "speed", "rel")}))
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("phoenix_oracle_proto.csv" if extra else "phoenix_oracle_metric.csv" if metric else "phoenix_oracle_budget.csv" if budget else "phoenix_oracle_id.csv"), index=False)
    print(df.groupby("arm", sort=False).mean().drop(columns="idx").round(3).T.to_string())
    for a, q in shift.items():
        print("latent change of trained arm", a, round(float(np.mean(q)), 3), flush=True)
    print("reader recall / WER", {a: (round(q["recall"], 1), round(q["wer"], 1)) for a, (h, r) in heard.items() for q in [rates(h, r)]})
    w = df.pivot(index="idx", columns="arm")
    rng = np.random.default_rng(0)
    pairs = [(a, "start") for a in arms[1:]] + ([("exemplar", a) for a in ("mean", "proto", "proto+c")] if extra else [])
    for a, ref in pairs:
        o = {}
        for k in ("top1", "body", "hand", "amp", "so3", "tip"):
            q = (w[k][a] - w[k][ref]).to_numpy()
            bs = [q[rng.integers(0, len(q), len(q))].mean() for _ in range(2000)]
            o[k] = f"{q.mean():+.3f} [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]"
        print(a, "minus", ref, o)
    g = []
    for i in ids:
        with torch.no_grad():
            f = torch.as_tensor(np.stack([q[3] for q in seg["val"] if q[2] == i and q[0] in ix]))
            r = np.array([ix[q[0]] for q in seg["val"] if q[2] == i and q[0] in ix])
            g.append((judge(f).argmax(-1).numpy() == r).mean())
    print("same judge on ground truth", round(float(np.mean(g)), 3))


if __name__ == "__main__":
    main()
