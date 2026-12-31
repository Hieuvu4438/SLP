"""A closed-form reader of the slow part of a clip, against the slow part that the generator makes. (one GPU process, train -> validation, nothing is trained by gradient)

Slow part = the first K cosines over the clip (normalised time) of the latent [M,128] of the frozen codec; K = 1 is the mean posture.
Reader = kernel ridge = the mean of a Gaussian process: words + signs of the plan (tf-idf), and who signs as an effect of its own.
A new sentence is read for the average signer (share in training). Strength per cosine and stream by folds that never split a sentence.
Then the slow part of Residual's latent is moved to (1-w) own + w read, decoded by the codec and scored. Nothing faster is touched; for K = 1 the
motion is the same around another mean, so nothing can be won by moving less.
usage: slow_reader.py <corpus> [save]"""
import json
import sys
from pathlib import Path

import kit
import numpy as np
import torch
import yaml
from fast import body_hands, pairs
from gpu_points import joints
from kin import load
from scipy.fft import dct, idct
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from methods.articulator_flow.infer import CORPORA, Generator
from methods.articulator_flow.plans import signers

c, save = sys.argv[1], "save" in sys.argv
KM = 8
dev = torch.device("cuda")
va = kit.split(c)
T = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
V = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/val.pt", map_location="cpu", weights_only=True)
S = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
name = lambda q: [g if isinstance(g, str) else g[0] for g in q]  # noqa: E731


def coef(z, k=KM):
    q = dct(np.asarray(z, np.float64), axis=0, norm="forward")[:k]
    return np.pad(q, ((0, k - len(q)), (0, 0)))


def path(q, n):
    z = np.zeros((n, q.shape[1]))
    k = min(len(q), n)
    z[:k] = q[:k]
    return idct(z, axis=0, norm="forward")


Y = np.stack([coef(y.float().numpy()) for y in T["y"]]).astype(np.float32)
at = {n: k for k, n in enumerate(V["names"])}
true = np.stack([coef(V["y"][at[r["name"]]].float().numpy()) for r in va.inputs])
who = signers(c, T["names"], yaml.safe_load(Path(CORPORA[c][0]).read_text())["data"]["root"])
people = {p: k for k, p in enumerate(sorted(set(who)))}
who = np.array([people[p] for p in who])
share = np.bincount(who) / len(who)
Tt, Tp = T["texts"], [name(S["unseen"].get(t) or S["train"].get(n, [])) for t, n in zip(T["texts"], T["names"])]
Vt, Vp = [r["text"] for r in va.inputs], [name(q) for q in S["val"]]
word = dict(analyzer="char", ngram_range=(1, 3)) if c == "csl" else dict(analyzer="word", ngram_range=(1, 2))
v1, v2 = TfidfVectorizer(min_df=2, sublinear_tf=True, **word).fit(Tt), TfidfVectorizer(min_df=2, sublinear_tf=True, analyzer=lambda q: q).fit(Tp)
A, Q = hstack((v1.transform(Tt), v2.transform(Tp))).tocsr().astype(np.float32), hstack((v1.transform(Vt), v2.transform(Vp))).tocsr().astype(np.float32)


def gram(a, b):
    b = torch.sparse_csr_tensor(torch.from_numpy(b.indptr.astype(np.int64)), torch.from_numpy(b.indices.astype(np.int64)), torch.from_numpy(b.data), b.shape).to(dev)
    return torch.cat([(b @ torch.from_numpy(a[k:k + 2048].toarray().T).to(dev)).T for k in range(0, a.shape[0], 2048)])


G, R = gram(A, A), gram(Q, A)
w_t = torch.from_numpy(who).to(dev)
same = (w_t[:, None] == w_t[None]).float()
avg = torch.from_numpy(share.astype(np.float32)).to(dev)[w_t][None]
sent = {t: k for k, t in enumerate(dict.fromkeys(Tt))}
fold = torch.from_numpy(np.random.default_rng(0).integers(0, 5, len(sent))[[sent[t] for t in Tt]]).to(dev)
streams = {"trunk": slice(0, 32), "arms and hands": slice(32, 128)}
y_all = torch.from_numpy(Y).to(dev)
guess = {}
with torch.no_grad():
    for tag, own_effect in (("text", 0.0), ("text, signer apart", 1.0)):
        K = G + 10.0 * own_effect * same
        Rv = R + 10.0 * own_effect * avg
        err = {}
        for lam in (3, 10, 30, 100, 300):
            e = torch.zeros(KM, 128, device=dev)
            for j in range(3):
                t, w = fold != j, fold == j
                L = torch.linalg.cholesky(K[t][:, t] + lam * torch.eye(int(t.sum()), device=dev))
                m = y_all[t].mean(0)
                C = torch.cholesky_solve((y_all[t] - m).flatten(1), L)
                Kw = G[w][:, t] + 10.0 * own_effect * (avg.expand(int(w.sum()), -1)[:, t])  # read as if nobody knew who signs
                e += ((Kw @ C).unflatten(1, (KM, 128)) + m - y_all[w]).square().sum(0)
                del L
            err[lam] = e
        out = np.zeros((len(Vt), KM, 128), np.float32)
        total = (y_all[fold < 3] - y_all[fold < 3].mean(0)).square().sum(0)
        m = y_all.mean(0)
        sol = {}
        for q, d in streams.items():
            line = []
            for k in range(KM):
                lam = min(err, key=lambda z: float(err[z][k, d].sum()))
                line.append(f"{100 * float(1 - err[lam][k, d].sum() / total[k, d].sum()):.1f} ({lam})")
                if lam not in sol:
                    sol[lam] = torch.cholesky_solve((y_all - m).flatten(1), torch.linalg.cholesky(K + lam * torch.eye(len(K), device=dev))).unflatten(1, (KM, 128))
                out[:, k, d] = (Rv @ sol[lam][:, k, d] + m[k, d]).cpu().numpy()
            print(f"  {tag:20s} {q:15s} % of variance read, kept-apart training sentences, cosine 0..{KM - 1}: " + "  ".join(line), flush=True)
        guess[tag] = out.astype(np.float64)
        del K, sol
    del G, R, same
torch.cuda.empty_cache()
own_f = np.load(f"outputs/caf_improve/pred/{c}_own_residual.npz")
g = Generator(f"outputs/caf_improve/ckpt/{c}/residual.pt", "cuda")
Z = [z.numpy().astype(np.float64) for z in g(va.inputs, S["val"], frames=[len(own_f[str(i)]) for i in range(len(va.inputs))], latents=True, batch=64)]
own = np.stack([coef(z) for z in Z])
const = np.repeat(Y.mean(0)[None].astype(np.float64), len(Z), 0)
var = (true - true.mean(0)) ** 2
for k in range(KM):
    print(f"  validation, cosine {k}: % of variance explained, trunk / arms and hands: " + "  ".join(n + " " + "/".join(f"{100 * (1 - ((q[:, k, d] - true[:, k, d]) ** 2).sum() / var[:, k, d].sum()):.0f}" for d in streams.values()) for n, q in [("Residual", own), *guess.items(), ("half", (own + guess["text, signer apart"]) / 2)]), flush=True)
o, b, h, ids = load(c, "GT")
real = np.array([np.linalg.norm(b[o[v]:o[v + 1], 5:7].std(0), axis=-1) for v in range(len(ids))]).clip(1e-3)


@torch.no_grad()
def show(Z):
    out = []
    for s in range(0, len(Z), 64):
        q = [torch.from_numpy(z).float() for z in Z[s:s + 64]]
        y = torch.nn.utils.rnn.pad_sequence(q, batch_first=True).to(dev)
        n = torch.tensor([len(z) for z in q], device=dev)
        tm = torch.arange(y.shape[1], device=dev)[None] < n[:, None]
        with torch.autocast("cuda", torch.bfloat16):
            x = g.codec.decode(g.scale.inverse(y, tm), tm, g.fk).pose_133.float()
        out += [v[:4 * k].cpu().numpy() for v, k in zip(x, n.tolist())]
    return out


base, r = None, np.arange(len(ids))
gp, gt = guess["text, signer apart"], guess["text"]
rows = [("Residual", own, 0)] + [(f"{t}, {K} cosines", q, K) for K in (1, 2, 4, 8) for t, q in (("half read", (own + gp) / 2), ("read", gp))]
rows += [("half read without signer, 1", (own + gt) / 2, 1), ("half constant, 1", (own + const) / 2, 1), ("true, 1", true, 1)]
for t, q, K in rows:
    P = show([z + path((q[i] - own[i])[:max(K, 1)], len(z)) for i, z in enumerate(Z)])
    p = np.cumsum([0] + [len(x) for x in P])
    x, y = joints(np.concatenate(P))
    s = body_hands(pairs(x, y, p, b, h, o, r, r))
    base = s if base is None else base
    d = s - base
    e = 1.96 * d.std(0) / len(d) ** .5
    amp = np.mean([(np.linalg.norm(x[p[u]:p[u + 1], 5:7].std(0), axis=-1) / real[u]).clip(0, 4).mean() for u in r])
    print(f"  {t:30s} Body {s[:, 0].mean():.3f} Hands {s[:, 1].mean():.3f}  ({d[:, 0].mean():+.3f}+-{e[0]:.3f} {d[:, 1].mean():+.3f}+-{e[1]:.3f})  amplitude {amp:.3f}", flush=True)
    if save and t in ("Residual", "half read, 1 cosines", "read, 1 cosines", "half read, 4 cosines"):
        np.savez(f"/dev/shm/review29/poses_{c}_slow_{t.replace(' ', '').replace(',', '_')}.npz", **{str(i): z for i, z in enumerate(P)})
print("finished")
