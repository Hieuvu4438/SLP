"""Pilot: sentence -> sign plan with whole signs as output symbols, so that every position has a distribution over signs.

mBART encoder and decoder, new output layer over the sign vocabulary (initialised from the word pieces of the gloss).
usage: planner.py <corpus> <name> [--epochs N] [--hold .05]        one model, epoch chosen on held-out TRAIN sentences
       planner.py <corpus> <name> --folds 5 --epochs N             K models; each TRAIN clip is planned by the model
                                                                   that has not seen its sentence, validation by all K together
Output plan/<corpus>_<name>[_train].json = {clip: [signs, top-5 [[sign, p], ...] per position]}
"""

import argparse
import collections
import json
import math
import time

import numpy as np
import torch
from content import content
from kit import DEV, ROOT, pack
from t2g import LANG, MBART, scores
from torch import nn
from torch.nn import functional as F

BOS, EOS = 0, 1


def plain(c, s):
    s = s.lower()
    if c == "phoenix":
        for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
            s = s.replace(a, b)
    return s


class Match:
    """[texts, vocabulary + 2, 2]: is the gloss written in the sentence; share of its n-grams that are"""

    def __init__(self, c, vocab):
        self.c, self.n, self.known = c, 1 if c == "csl" else 4, {}
        g = [plain(c, q.split("-", 1)[1] if q.split("-")[0].islower() and "-" in q else q).replace("-", "") for q in vocab]
        self.g, self.parts = g, [{q[i : i + self.n] for i in range(max(1, len(q) - self.n + 1))} for q in g]

    def __call__(self, texts):
        out = torch.zeros(len(texts), len(self.g) + 2, 2)
        for b, t in enumerate(texts):
            if t not in self.known:
                z = plain(self.c, t)
                z = z.replace(" ", "") if self.c == "csl" else z
                have = {z[i : i + self.n] for i in range(len(z))}
                f = [(k, float(g in z), len(q & have) / len(q)) for k, (g, q) in enumerate(zip(self.g, self.parts)) if q & have]
                self.known[t] = (torch.tensor([k + 2 for k, _, _ in f], dtype=torch.long), torch.tensor([[a, r] for _, a, r in f]).view(-1, 2))
            i, v = self.known[t]
            out[b, i] = v
        return out


class Planner(nn.Module):
    copies = False  # add a learned bonus for signs whose gloss is written in the sentence

    def __init__(self, c, vocab, drop=0.1):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.c, self.vocab = c, list(vocab)
        self.ix = {g: k + 2 for k, g in enumerate(self.vocab)}
        self.tok = AutoTokenizer.from_pretrained(MBART, src_lang=LANG[c], tgt_lang=LANG[c])
        net = AutoModelForSeq2SeqLM.from_pretrained(MBART, dropout=drop, attention_dropout=0.0, dtype=torch.float32)
        self.enc, self.dec = net.model.encoder, net.model.decoder
        w = net.model.shared.weight.detach()
        e = [w[self.tok.convert_tokens_to_ids(LANG[c])], w[self.tok.eos_token_id]]
        for g in self.vocab:
            i = self.tok(g.lower().replace("-", " "), add_special_tokens=False)["input_ids"] or [self.tok.unk_token_id]
            e.append(w[i].mean(0))
        self.emb = nn.Parameter(torch.stack(e).clone())
        self.bias = nn.Parameter(torch.zeros(len(e)))
        self.scale = math.sqrt(w.shape[1]) if net.config.scale_embedding else 1.0
        self.dec.embed_tokens = nn.Embedding(1, 1)  # unused: signs come in as vectors
        if self.copies:
            self.match, self.gate = Match(c, self.vocab), nn.Linear(w.shape[1], 2)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.to(DEV)

    def encode(self, texts):
        x = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(DEV)
        h = self.enc(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
        return (h, x["attention_mask"], self.match(texts).to(h)) if self.copies else (h, x["attention_mask"])

    def step(self, y, m, h, hm, f=None):
        d = self.dec(inputs_embeds=self.emb[y] * self.scale, attention_mask=m, encoder_hidden_states=h, encoder_attention_mask=hm, use_cache=False).last_hidden_state
        z = d @ self.emb.T + self.bias
        return z if f is None else z + self.gate(d) @ f.transpose(1, 2)

    def loss(self, texts, gloss, smooth):
        n = max(map(len, gloss)) + 1
        x = torch.full((len(gloss), n), EOS)
        y = torch.full((len(gloss), n), -100)
        for b, g in enumerate(gloss):
            i = [self.ix[q] for q in g]
            x[b, 0] = BOS
            x[b, 1 : len(i) + 1] = torch.tensor(i)
            y[b, : len(i) + 1] = torch.tensor(i + [EOS])
        x, y = x.to(DEV), y.to(DEV)
        with torch.autocast("cuda", torch.bfloat16):
            lo = self.step(x, (y != -100).long(), *self.encode(texts))
        return F.cross_entropy(lo.float().flatten(0, 1), y.flatten(), ignore_index=-100, label_smoothing=smooth)


@torch.no_grad()
def beam(nets, texts, k=5, most=45, bs=48, alpha=1.0, bonus=0.0):
    """joint beam search with the averaged probabilities of all nets -> per text a list of (signs, score, top-5 per position)"""
    for n in nets:
        n.eval()
    vocab = nets[0].vocab
    out, order = [None] * len(texts), np.argsort([len(t) for t in texts])
    for s in range(0, len(texts), bs):
        ids = order[s : s + bs]
        q, b = [texts[i] for i in ids], len(ids)
        with torch.autocast("cuda", torch.bfloat16):
            H = [tuple(z.repeat_interleave(k, 0) for z in n.encode(q)) for n in nets]
        y = torch.full((b * k, 1), BOS, device=DEV)
        lp = torch.full((b, k), -1e9, device=DEV)
        lp[:, 0] = 0
        top = torch.zeros(b * k, 0, 5, 2, device=DEV)
        done = [[] for _ in range(b)]
        for t in range(most):
            with torch.autocast("cuda", torch.bfloat16):
                p = sum(n.step(y, None, *h)[:, -1].float().softmax(-1) for n, h in zip(nets, H)) / len(nets)
            p5, i5 = p[:, 2:].topk(5)
            l1 = p.clamp_min(1e-12).log() + bonus * (torch.arange(p.shape[1], device=DEV) != EOS)
            tot = (lp.view(-1, 1) + l1).view(b, -1)
            v, i = tot.topk(2 * k)
            src, sym = i // p.shape[1], i % p.shape[1]
            keep_l, keep_i, keep_s = (torch.zeros(b, k, device=DEV), torch.zeros(b, k, dtype=torch.long, device=DEV), torch.zeros(b, k, dtype=torch.long, device=DEV))
            for u in range(b):
                r = 0
                for w in range(2 * k):
                    if r == k:
                        break
                    z = int(u * k + src[u, w])
                    if int(sym[u, w]) == EOS:
                        if v[u, w] > -1e8 and w < k:
                            done[u].append((float(v[u, w]) / (t + 1) ** alpha, y[z, 1:].tolist(), top[z].cpu().numpy()))
                    else:
                        keep_l[u, r], keep_i[u, r], keep_s[u, r] = v[u, w], z, sym[u, w]
                        r += 1
            g = keep_i.view(-1)
            top = torch.cat((top[g], torch.stack((i5[g].float(), p5[g]), -1)[:, None]), 1)
            y, lp = torch.cat((y[g], keep_s.view(-1, 1)), 1), keep_l
            if all(len(d) >= k and max(d)[0] > float(lp[u].max()) / (t + 2) ** alpha for u, d in enumerate(done)):
                break
        for u, i in enumerate(ids):
            d = sorted(done[u], key=lambda z: -z[0])[:k] or [(-9e9, y[u * k, 1:].tolist(), top[u * k].cpu().numpy())]
            out[i] = [([vocab[j - 2] for j in g], sc, [[[vocab[int(a)], round(float(r), 4)] for a, r in pos] for pos in tp[: len(g)]]) for sc, g, tp in d]
    for n in nets:
        n.train()
    return out


def fit(T, pairs, A, epochs, seed, hook=None):
    rng = np.random.default_rng(seed)
    fresh = ("emb", "bias", "gate.weight", "gate.bias")
    new = [p for n, p in T.named_parameters() if n in fresh]
    old = [p for n, p in T.named_parameters() if n not in fresh and "embed_tokens" not in n]
    opt = torch.optim.AdamW([dict(params=old, lr=A.lr), dict(params=new, lr=A.lr * 5)], weight_decay=0.01, fused=True)
    base = [g["lr"] for g in opt.param_groups]
    total, i = epochs * math.ceil(len(pairs) / A.bs), 0
    T.train()
    for ep in range(1, epochs + 1):
        o, tot = rng.permutation(len(pairs)), 0.0
        for s in range(0, len(o), A.bs):
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * min(1, i / 300) * max(0.05, 1 - i / total)
            b = [pairs[k] for k in o[s : s + A.bs]]
            loss = T.loss([t for t, _ in b], [g for _, g in b], A.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(old + new, 1.0)
            opt.step()
            tot, i = tot + float(loss), i + 1
        if hook:
            hook(ep, tot * A.bs / len(pairs))


def resolve(c, name, texts, plans):
    """every <rare> sign of selfgloss.py becomes the rare word of the sentence that stands behind it"""
    from selfgloss import RARE, nameless

    f = ROOT / "plan" / f"{c}_{name}_asks.json"
    if not f.exists():
        return plans
    q = json.loads(f.read_text())
    out = []
    for t, (signs, top) in zip(texts, plans):
        r, new = iter(nameless(content(c, t), q["asks"], set(q["dropped"]))), ([], [])
        for g, p in zip(signs, top):
            w = next(r, None) if g == RARE else g
            if w is not None:
                new[0].append(w)
                new[1].append([[w if a == g else a, b] for a, b in p])
        out.append(list(new))
    return out


def fmt(h, ref):
    return {a: round(float(b), 1) for a, b in scores(h, ref).items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--smooth", type=float, default=0.2)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--hold", type=float, default=0.05)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--folds", type=int, default=0)
    p.add_argument("--copy", action="store_true", help="bonus for signs written in the sentence")
    p.add_argument("--scan", action="store_true", help="also try other length normalisations of the beam search")
    p.add_argument("--pairs", default=None, help="plan/<corpus>_<this>_pairs.json instead of the glosses (order.py)")
    A = p.parse_args()
    Planner.copies = A.copy
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    tr, va = pack(A.corpus), pack(A.corpus, "val")
    pairs = [(t, g.split()) for t, g in sorted({(t, " ".join(g)) for t, g in zip(tr["texts"], tr["gloss"]) if g})]
    goal = va["gloss"]
    if A.pairs:  # no gloss: the target of a validation sentence is unknown, its content words stand in for it in the printed scores
        pairs = [(t, g.split()) for t, g in json.load(open(ROOT / "plan" / f"{A.corpus}_{A.pairs}_pairs.json"))]
        goal = [content(A.corpus, t) or ["?"] for t in va["texts"]]
    vocab = sorted(collections.Counter(q for _, g in pairs for q in g))
    texts = np.array(sorted({t for t, _ in pairs}), dtype=object)
    d, t0 = ROOT / "plan", time.time()
    if not A.folds:
        hold = set(np.random.default_rng(1).permutation(texts)[: int(A.hold * len(texts))])
        T = Planner(A.corpus, vocab, A.drop)
        ho = [(t, g) for t, g in pairs if t in hold]
        best = [1e9, None]

        def hook(ep, loss):
            if ep % A.every and ep != A.epochs:
                return
            a = fmt([x[0][0] for x in beam([T], [t for t, _ in ho])], [g for _, g in ho])
            v = beam([T], va["texts"])
            print("ep", ep, f"loss {loss:.3f} {time.time() - t0:.0f}s | held-out", a, "| val", fmt([x[0][0] for x in v], goal), flush=True)
            if a["wer"] < best[0]:
                best[:] = [a["wer"], v]

        fit(T, [(t, g) for t, g in pairs if t not in hold], A, A.epochs, 0, hook)
        v = best[1]
    else:
        fold = dict(zip(texts, np.random.default_rng(1).integers(0, A.folds, len(texts))))
        ref, nets, plan = dict(pairs), [], {}
        for k in range(A.folds):
            torch.manual_seed(k)
            T = Planner(A.corpus, vocab, A.drop)
            fit(T, [(t, g) for t, g in pairs if fold[t] != k], A, A.epochs, k)
            q = [t for t in texts if fold[t] == k]
            h = beam([T], q)
            plan.update({t: [x[0][0], x[0][2]] for t, x in zip(q, h)})
            print(k, f"{time.time() - t0:.0f}s unseen train", fmt([x[0][0] for x in h], [ref[t] for t in q]), "| val", fmt([x[0][0] for x in beam([T], va["texts"])], goal), flush=True)
            nets.append(T.half())
        seen = [plan.get(t, [[], []]) for t in tr["texts"]]
        json.dump(dict(enumerate(resolve(A.corpus, A.pairs, tr["texts"], seen) if A.pairs else seen)), open(d / f"{A.corpus}_{A.name}_train.json", "w"), ensure_ascii=False)
        for a in (1.0, 0.7, 1.3) if A.scan else (1.0,):
            for b in (0.0, 0.3) if A.scan else (0.0,):
                v = beam(nets, va["texts"], alpha=a, bonus=b)
                print("all models together, val, length power", a, "bonus", b, fmt([x[0][0] for x in v], goal), flush=True)
                if (a, b) == (1.0, 0.0):
                    keep = v
        v = keep
    c = [(r[0][0], [q[1] for q in p5][0], [q[0] for q in p5]) for r in v for p5 in r[0][2][:1]]
    print("examples", c[:3])
    seen = [[x[0][0], x[0][2]] for x in v]
    json.dump(dict(enumerate(resolve(A.corpus, A.pairs, va["texts"], seen) if A.pairs else seen)), open(d / f"{A.corpus}_{A.name}.json", "w"), ensure_ascii=False)
    json.dump({str(i): [[g, s] for g, s, _ in x] for i, x in enumerate(v)}, open(d / f"{A.corpus}_{A.name}_nbest.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
