"""Is one name one movement? The best a generator can do that shows the AVERAGE of a name, or of a discrete form of it.

Every sign of 300 held-out training clips is replaced by an average over the other training clips, on its own frames and in
the latent space of V23, decoded and shown to the sign reader. No network is trained: this is the ceiling of the description.
  name       mean of all uses of the name                    form K     nearest of K centres over all signs (names not used)
  name+form  mean of the uses of the name with the same form nearest use the most similar real use of the same name
usage: forms.py <corpus> [gloss | truename | truewindow] [K ...]
   truename = gloss-free windows with the gloss that covers them, truewindow = gloss windows with the gloss-free name (both ORACLE)
   gloss = ORACLE: true glosses and their windows instead of the gloss-free names (diagnosis only)
"""

import json
import sys

import kit
import numpy as np
import torch
from common import load, split

from methods.chereme_anchor_flow.codec import KinemaCheremeCodec, LatentStandardizer

c, Ks = sys.argv[1], [int(k) for k in sys.argv[2:] if k.isdigit()] or [64, 256, 1024]
PH, dev = 6, kit.DEV
torch.manual_seed(0)
cache = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
plan = json.load(open(f"outputs/caf_improve/plans/{c}.json"))["train"]
mode = next((k for k in ("gloss", "truename", "truewindow") if k in sys.argv), None)
if mode:
    d = kit.pack(c)
    true = {n: [(g, a / (v - u), min(1.0, e / (v - u))) for g, a, e in w] for n, w, u, v in zip(d["names"], d["windows"], d["off"], d["off"][1:])}

    def take(windows, labels):
        """the windows of one source, each with the label of the other source that covers most of it"""
        out = []
        for _, a, e in windows:
            o = [(min(e, y) - max(a, x), g) for g, x, y in labels]
            if o and max(o)[0] > 0:
                out.append((max(o)[1], a, e))
        return out

    plan = {n: w if mode == "gloss" else take(plan[n], w) if mode == "truename" else take(w, plan[n]) for n, w in true.items()}
held = list(load(f"{c}_train300"))[:300]


def squeeze(y, n):
    """[T,128] -> n phases, linear in time"""
    return torch.nn.functional.interpolate(y.T[None].float(), size=n, mode="linear", align_corners=False)[0].T if len(y) != n else y.float()


rows, where, names = [], [], []
for i, (n, y) in enumerate(zip(cache["names"], cache["y"])):
    for g, a, e in plan[n]:
        u, v = round(a * len(y)), max(round(a * len(y)) + 1, round(e * len(y)))
        if u < len(y):
            rows.append(squeeze(y[u:v], PH).flatten())
            where.append((i, u, min(v, len(y))))
            names.append(g)
X = torch.stack(rows).to(dev)
clip = torch.tensor([w[0] for w in where], device=dev)
_, nid = np.unique(names, return_inverse=True)
nid = torch.tensor(nid, device=dev)
fit = ~torch.isin(clip, torch.tensor(held, device=dev))
size = torch.zeros(int(nid.max()) + 1, device=dev).index_add_(0, nid[fit], torch.ones(int(fit.sum()), device=dev))
mean = torch.zeros(len(size), X.shape[1], device=dev).index_add_(0, nid[fit], X[fit]) / size.clamp_min(1)[:, None]
# distances in the space where uses of one name lie close together (within-name covariance, shrunk)
r = (X - mean[nid])[fit & (size[nid] >= 5)]
S = r.T @ r / len(r)
S = 0.9 * S + 0.1 * torch.eye(len(S), device=dev) * S.diag().mean()
val, vec = torch.linalg.eigh(S)
W = vec / val.sqrt()
Bm = mean[size >= 5] @ W
_, sv, Vh = torch.linalg.svd(Bm - Bm.mean(0), full_matrices=False)
Z = X @ W @ Vh[:96].T
print(c, len(X), "signs,", len(size), "names; share of the variance inside a name:", round(float(r.square().mean() / (X[fit] - X[fit].mean(0)).square().mean()), 3), flush=True)


def kmeans(z, k, it=40):
    m = z[torch.randperm(len(z), device=dev)[:k]].clone()
    for _ in range(it):
        a = torch.cat([torch.cdist(q, m).argmin(1) for q in z.split(20000)])
        n = torch.zeros(k, device=dev).index_add_(0, a, torch.ones(len(a), device=dev))
        m = torch.where(n[:, None] > 0, torch.zeros_like(m).index_add_(0, a, z) / n.clamp_min(1)[:, None], z[torch.randint(len(z), (k,), device=dev)])
    return m


def group_mean(key):
    """mean of X over the fitted signs with the same key; the mean of the name where the group is empty"""
    _, q = torch.unique(key, return_inverse=True)
    n = torch.zeros(int(q.max()) + 1, device=dev).index_add_(0, q[fit], torch.ones(int(fit.sum()), device=dev))
    m = torch.zeros(len(n), X.shape[1], device=dev).index_add_(0, q[fit], X[fit]) / n.clamp_min(1)[:, None]
    return torch.where((n[q] > 0)[:, None], m[q], mean[nid])


test = torch.nonzero(~fit)[:, 0]
show = {"own (6 phases)": X, "name": torch.where((size[nid] > 0)[:, None], mean[nid], X[fit].mean(0))}
form = {}
for k in Ks:
    m = kmeans(Z[fit], k)
    form[k] = torch.cat([torch.cdist(q, m).argmin(1) for q in Z.split(20000)])
    show[f"form {k}"], show[f"name+form {k}"] = group_mean(form[k]), group_mean(nid * k + form[k])
near = X.clone()
for t in test.tolist():
    q = torch.nonzero(fit & (nid == nid[t]))[:, 0]
    near[t] = X[q[torch.cdist(Z[t][None], Z[q]).argmin()]] if len(q) else X[fit].mean(0)
show["nearest use"] = near

store = torch.load("outputs/chereme_anchor_flow/v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
fk = kit.fk_model()
codec = KinemaCheremeCodec(**store["codec_cfg"]).to(dev).eval()
codec.load_state_dict(store["codec"])
scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
scale.load_state_dict(store["standardizer"])
tr = split(c, "train")
gloss, gt = [tr.inputs[i]["gloss"].split() for i in held], [np.asarray(tr.targets[i], np.float32) for i in held]
judge, total = kit.Judge(c), sum(map(len, gloss))
at = {}
for t in test.tolist():
    at.setdefault(where[t][0], []).append(t)


sys.path.insert(0, "docs/slp_redesign/audit")
import by_shape as shape  # noqa: E402

pk = kit.pack(c)
row, out = {q: i for i, q in enumerate(pk["names"])}, set(cache["names"][i] for i in held)
seen = {}
for q, w, o in zip(pk["names"], pk["windows"], pk["off"]):
    for g, a, e in w if q not in out else ():
        if 4 <= e - a <= 80:
            seen.setdefault(g, []).append((o + a, o + e))
rng, seen = np.random.default_rng(0), {g: w for g, w in seen.items() if len(w) >= 2 * shape.EX}
B, H = pk["body"].numpy(), pk["hands"].numpy()
bank = {g: np.stack([shape.feature(B, H, *w[k]) for k in rng.choice(len(w), shape.EX, replace=False)]) for g, w in seen.items()}
order = sorted(seen, key=lambda g: len(seen[g]))
other = {}
for k, g in enumerate(order):
    close = [q for q in order[max(0, k - 60) : k + 61] if q != g]
    other[g] = [close[j] for j in rng.choice(len(close), shape.OTHER, replace=False)]


def geometry(p):
    """share of the signs nearer to real examples of their gloss than to those of 20 other signs, on the true windows; no network scores"""
    ok = []
    for i, x in zip(held, p):
        r = row[cache["names"][i]]
        n = pk["off"][r + 1] - pk["off"][r]
        b, h = (v.cpu().numpy() for v in kit.joints(fk, torch.from_numpy(x).to(dev)))
        for g, a, e in pk["windows"][r]:
            a, e = round(a / n * len(x)), round(e / n * len(x))
            if g in bank and e - a >= 2:
                f = shape.feature(b, h, a, e)
                d = [np.sort(np.sqrt(((bank[q] - f) ** 2).mean(1)))[:3].mean() for q in (g, *other[g])]
                ok.append(d[0] < min(d[1:]))
    return 100 * np.mean(ok)


@torch.no_grad()
def report(name, V):
    p = []
    for i in held:
        y = cache["y"][i].to(dev).float().clone()
        for t in at.get(i, []):
            _, u, v = where[t]
            y[u:v] = squeeze(V[t].view(PH, -1), v - u)
        m = torch.ones(1, len(y), dtype=torch.bool, device=dev)
        p.append(codec.decode(scale.inverse(y[None], m), m, fk).pose_133[0].float().cpu().numpy())
    b, h = kit.dtw(fk, p, gt)
    print(f"{c} {name:16s} signs " + " / ".join(f"{100 * v.sum() / total:.1f}" for v in judge(fk, p, gloss).values()) + f"  geometry {geometry(p):.1f}  Body {b.mean():.3f}  Hand {h.mean():.3f}", flush=True)


for k, V in show.items():
    report(k, V)
# how well does the name alone tell the form?
for k, f in form.items():
    T = torch.zeros(len(size), k, device=dev).index_put_((nid[fit], f[fit]), torch.ones(int(fit.sum()), device=dev), accumulate=True)
    print(c, f"form {k}: most frequent form of the name is right for {100 * (T.argmax(1)[nid[test]] == f[test]).float().mean():.1f} % of held-out signs", flush=True)
