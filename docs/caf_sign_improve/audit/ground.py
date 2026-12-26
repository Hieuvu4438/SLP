"""Words and movements linked without an assumed order: contrastive grounding of the words of a sentence in its clip. (GPU, pilot)

A word looks over the whole clip and takes the moments that suit it (softmax over time); a clip must suit its own words more than
the other clips of the batch do, and a sentence its own clip. Trained on training clips only, no gloss.
usage: ground.py <corpus> <tag> [epochs=40] [batch=192] [limit=0] [seed=0] [names=0] [fold=0] [folds=0]
folds = 4 fold = k: learn without part k of the training clips and link the words of that part only, so that no clip is linked by a
network that has seen it. The parts are made of whole videos (How2Sign), broadcasts (PHOENIX) or sentences (CSL).
names = 1: link the names of the plans in use (on CSL found by the method itself) instead of the words of the sentence.
Writes outputs/caf_improve/ground/<corpus>_<tag>.json: train windows {clip: [[word, start, end]]} and those of the validation clips
for their own sentence and for that of another clip (unseen_windows.py ... windows=<file>).
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from kit import DEV, ROOT, fk_model, split
from recog import batched, collate
from torch import nn
from torch.nn import functional as F

OUT, HALF = Path("outputs/caf_improve/ground"), 8  # frames on each side of the best moment


def words_of(c, sp):
    if c == "how2sign":
        from h2s_words import words

        return [words(q["text"]) for q in sp.inputs]
    from content import content

    return [content(c, q["text"]) for q in sp.inputs]


def part_of(c, q):
    """what must not be split between the parts: the video, the broadcast, the sentence"""
    n = q["name"].split("/")[-1]
    return n[:11] if c == "how2sign" else n.rsplit("-", 1)[0] if c == "phoenix" else q["text"].strip()


class Ground(nn.Module):
    """motion: TCN, stride 4, receptive field 33 frames, as the CTC reader; word: its mBART vector and an embedding of its own"""

    def __init__(self, vec, d=81, w=512, e=256):
        super().__init__()
        self.inp = nn.Linear(2 * d, w)
        self.a = nn.ModuleList([nn.Conv1d(w, w, 3, padding=1) for _ in range(5)])
        self.n = nn.ModuleList([nn.BatchNorm1d(w) for _ in range(5)])
        self.out = nn.Linear(w, e)
        self.register_buffer("vec", F.normalize(vec, dim=-1))
        self.txt = nn.Sequential(nn.Linear(vec.shape[1], w), nn.GELU(), nn.Dropout(0.1), nn.Linear(w, e))
        self.own = nn.Embedding(len(vec), e)
        nn.init.normal_(self.own.weight, std=0.02)
        self.look, self.sharp = nn.Parameter(torch.tensor(2.3)), nn.Parameter(torch.tensor(2.7))  # log inverse temperatures

    def motion(self, x, valid):
        dx = F.pad(x[:, 1:] - x[:, :-1], (0, 0, 1, 0))
        h, m = F.dropout(self.inp(torch.cat((x, 3 * dx), -1)), 0.1, self.training).transpose(1, 2), valid[:, None].float()
        for i, (c, n) in enumerate(zip(self.a, self.n)):
            h = F.dropout((h + F.gelu(n(c(h * m)))) * m, 0.2, self.training)
            if i in (1, 3):
                h, m = F.avg_pool1d(h, 2, ceil_mode=True), F.max_pool1d(m, 2, ceil_mode=True)
        return F.normalize(self.out(h.transpose(1, 2)), dim=-1), m[:, 0] > 0

    def word(self, i):
        o = self.own(i)
        if self.training:  # rare and new words must be understood from their meaning
            o = o * (torch.rand(len(i), 1, device=i.device) > 0.3)
        return F.normalize(self.txt(self.vec[i]) + o, dim=-1)

    def score(self, q, z, m):
        """words [W,E], clips [B,T,E] -> [W,B] and the likeness per moment [W,B,T]"""
        s = torch.einsum("we,bte->wbt", q, z)
        a = (s * self.look.exp()).masked_fill(~m[None], -1e4).softmax(-1)
        return (a * s).sum(-1), s


def main(c, tag, epochs=40, batch=192, limit=0, seed=0, names=0, fold=0, folds=0):
    torch.manual_seed(seed)
    rng, t0 = np.random.default_rng(seed), time.time()
    tr, va, fk = split(c, "train"), split(c, "val"), fk_model()
    N = min(limit or 10**9, len(tr.inputs))
    ft = {k: batched(fk, [np.asarray(s.targets[i], np.float32) for i in range(n)]) for k, s, n in (("train", tr, N), ("val", va, len(va.inputs)))}
    if names:
        f = json.load(open(f"outputs/caf_improve/plans/{c}.json"))
        W, V = [[g for g, *_ in f["train"][tr.inputs[i]["name"]]] for i in range(N)], f["val"]
    else:
        W, V = words_of(c, tr)[:N], words_of(c, va)
    z = np.load(ROOT / f"cache/{c}_wordvec.npz")
    know, vec = {str(w): k for k, w in enumerate(z["words"])}, z["x"]
    if names:  # a name without a vector is known by its use alone
        new = sorted({w for q in W for w in q} - set(know))
        know |= {w: len(know) + k for k, w in enumerate(new)}
        vec = np.concatenate((vec, np.zeros((len(new), vec.shape[1]), vec.dtype)))
        print(f"{len(new)} names have no vector", flush=True)
    lab = {"train": [[know[w] for w in dict.fromkeys(q) if w in know] for q in W], "val": [[know[w] for w in dict.fromkeys(q) if w in know] for q in V]}
    print(f"{c}: {N} clips, {len(know)} words with a vector, known {100 * sum(map(len, lab['val'])) / sum(len(set(q)) for q in V):.1f} % of the validation words, features {time.time() - t0:.0f} s", flush=True)
    net = Ground(torch.from_numpy(vec).float()).to(DEV)
    use = np.array([i for i in range(N) if lab["train"][i] and len(ft["train"][i]) >= 16])
    link = use
    if folds:
        group = [part_of(c, tr.inputs[i]) for i in use.tolist()]
        name = {g: k for k, g in enumerate(sorted(set(group)))}
        where = np.random.default_rng(7).permutation(len(name)) % folds
        away = np.array([where[name[g]] == fold for g in group])
        use, link = use[~away], use[away]
        print(f"part {fold} of {folds}: {len(use)} clips to learn from, {len(link)} to link, {len(name)} groups", flush=True)
    opt = torch.optim.AdamW([dict(params=[p for n, p in net.named_parameters() if p.ndim > 1 and n != "own.weight"], weight_decay=0.05), dict(params=[p for n, p in net.named_parameters() if p.ndim < 2 or n == "own.weight"], weight_decay=0.0)], 1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * (len(use) // batch), pct_start=0.1)

    def bag(ids, part):
        """distinct words of the clips, [B, W] which clip says which"""
        u = sorted({w for i in ids for w in lab[part][i]})
        p, Y = {w: k for k, w in enumerate(u)}, torch.zeros(len(ids), len(u), device=DEV)
        for r, i in enumerate(ids):
            Y[r, [p[w] for w in lab[part][i]]] = 1
        return torch.tensor(u, device=DEV), Y

    @torch.no_grad()
    def encode(part, ids):
        net.eval()
        return [(h[k, m[k]]) for s in range(0, len(ids), 128) for h, m in [net.motion(*collate([ft[part][i] for i in ids[s : s + 128]]))] for k in range(len(h))]

    @torch.no_grad()
    def find():
        """does an unseen real clip know its sentence among 256? mean reciprocal rank, share at rank 1 and 5"""
        ids = np.random.default_rng(0).permutation([i for i in range(len(V)) if lab["val"][i]])
        Z, ranks = encode("val", ids.tolist()), []
        for s in range(0, len(ids) - 255, 256):
            part = ids[s : s + 256].tolist()
            u, Y = bag(part, "val")
            x = nn.utils.rnn.pad_sequence(Z[s : s + 256], batch_first=True)
            m = torch.arange(x.shape[1], device=DEV)[None] < torch.tensor([len(q) for q in Z[s : s + 256]], device=DEV)[:, None]
            S = net.score(net.word(u), x, m)[0]  # [W, B]
            S = S - S.mean(1, keepdim=True)  # how much more than other clips, so that a common word says little
            P = (Y @ S) / Y.sum(1, keepdim=True)  # sentence, clip
            ranks += ((P > P.diag()[None]).sum(0) + 1).tolist()  # sentences that suit the clip better than its own
        r = np.array(ranks)
        return dict(mrr=round(float((1 / r).mean()), 4), r1=round(100 * float((r == 1).mean()), 2), r5=round(100 * float((r <= 5).mean()), 2), median=float(np.median(r)))

    size = np.array([len(f) for f in ft["train"]])
    for ep in range(epochs):
        net.train()
        o, tot = use[np.argsort(size[use] + rng.uniform(-40, 40, len(use)))], []
        B = [o[s : s + batch] for s in range(0, len(o) - batch + 1, batch)]
        for b in [B[k] for k in rng.permutation(len(B))]:
            u, Y = bag(b.tolist(), "train")
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                h, m = net.motion(*collate([ft["train"][i] for i in b], rng))
                q = net.word(u)
            S = net.score(q.float(), h.float(), m)[0] * net.sharp.exp()  # [W, B]
            own, off = Y.T.bool(), S.masked_fill(Y.T.bool(), -1e4).logsumexp(1, keepdim=True)
            word = (torch.logaddexp(S, off) - S)[own].mean()  # each clip that has the word against all clips without it
            P = (Y @ S) / Y.sum(1, keepdim=True)
            goal = torch.arange(len(b), device=DEV)
            loss = word + 0.5 * (F.cross_entropy(P, goal) + F.cross_entropy(P.T, goal))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            tot.append([float(word.detach()), float(loss.detach())])
        if ep % 4 == 3 or ep == epochs - 1:
            print(f"epoch {ep + 1:3d} word {np.mean(tot, 0)[0]:.3f} all {np.mean(tot, 0)[1]:.3f} | unseen clips {find()} | {time.time() - t0:.0f} s", flush=True)

    @torch.no_grad()
    def windows(part, ids, said):
        net.eval()
        out = []
        for i, h, q in zip(ids, encode(part, ids), said):
            n, w = len(ft[part][i]), []
            if q:
                s = net.word(torch.tensor(q, device=DEV)) @ h.T  # [W, T]
                for k, t in zip(q, F.avg_pool1d(s[None], 3, 1, 1, count_include_pad=False)[0].argmax(1).tolist()):
                    a = min(max(0, round((t + 0.5) * 4) - HALF), max(0, n - 2 * HALF))
                    w.append([k, a, min(n, a + 2 * HALF)])
            out.append(w)
        return out

    name = {k: w for w, k in know.items()}
    nv = np.array([len(f) for f in ft["val"]])
    by = np.lexsort((np.random.default_rng(3).random(len(nv)), [len(q) for q in lab["val"]], nv // 20))  # neighbours have a similar length
    swap = np.empty(len(nv), int)
    swap[by] = np.roll(by, 1)
    ids = list(range(len(nv)))
    other = [[k for k in lab["val"][j] if k not in lab["val"][i]] for i, j in enumerate(swap)]
    show = lambda q: [[name[k], a, e] for k, a, e in q]  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    d = dict(train={tr.inputs[i]["name"]: show(q) for i, q in zip(link.tolist(), windows("train", link.tolist(), [lab["train"][i] for i in link]))}, own=[show(q) for q in windows("val", ids, lab["val"])], other=[show(q) for q in windows("val", ids, other)], find=find())
    (OUT / f"{c}_{tag}.json").write_text(json.dumps(d, ensure_ascii=False))
    torch.save(dict(state=net.state_dict(), words=list(know)), OUT / f"{c}_{tag}.pt")
    print("words in the training windows", len(Counter(g for q in d["train"].values() for g, _, _ in q)), "done", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    k = dict(a.split("=") for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], **{q: int(v) for q, v in k.items()})
