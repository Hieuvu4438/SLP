"""Pilot: text states enter the motion model directly, with or without a sign plan. Same losses as g2m4.py.

usage: t2m.py <corpus> <name> [--noplan] [--plan NAME --pmix P] [--tdrop .1] ...
--noplan   no sign plan at all: the DTW floor of a text-only regressor (works for How2Sign too)
The text encoder is a frozen mBART-large; its states enter every block by cross-attention. Text positions are
stretched to the length of the clip, so attention starts out roughly in text order.
"""

import argparse
import collections
import json
import math
import re
import time

import numpy as np
import torch
from g2m import Block, Data, rope
from content import content, spans
from g2m4 import Net, export, fill, gated, layout, load_plan, losses, marginal, oracle_signer, two_state
from kit import DEV, ROOT, Scorer, fk_model, frames, joints, pack, save
from t2g import LANG, MBART
from torch import nn
from torch.nn import functional as F


class Cross(nn.Module):
    """self-attention block followed by cross-attention to the text"""

    def __init__(self, block, d, heads=8, drop=0.1):
        super().__init__()
        self.b, self.h, self.drop = block, heads, drop
        self.n = nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.mem = None

    def forward(self, x, mask, pos, c=None):
        x = self.b(x, mask, pos, c)
        t, tm, tp = self.mem
        b, n, d = x.shape
        q = self.q(self.n(x)).view(b, n, self.h, -1).transpose(1, 2)
        k, v = self.kv(t).view(b, -1, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, _ = rope(q, q, pos)
        k, _ = rope(k, k, tp)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=tm[:, None, None], dropout_p=self.drop if self.training else 0.0)
        return x + F.dropout(self.o(y.transpose(1, 2).reshape(b, n, d)), self.drop, self.training)


class TextNet(Net):
    state = False  # every plan item also gets the states of its own word in the sentence, so rare words have a meaning, too
    link = False  # and the entry of its parent: a more common word that looks alike in the signing (synonyms.py)

    def __init__(self, n_gloss, n_signer, d=512, layers=8, flow=False, drop=0.1, dim=133, dt=1024):
        super().__init__(n_gloss, n_signer, d, layers, flow, drop, dim)
        self.tin = nn.Sequential(nn.LayerNorm(dt), nn.Linear(dt, d))
        self.tenc = nn.ModuleList([Block(d, drop=drop) for _ in range(2)])
        self.blocks = nn.ModuleList([Cross(b, d, drop=drop) for b in self.blocks])
        if self.state:
            self.wp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

    def text(self, t, tm, *more):
        """t [B,L,1024] or sign indices [B,L], [at [B,K,L] tokens of every plan item, [up [B,K] parent of every plan
        item, -1 = none]], n clip lengths in frames; positions on the 2-frame grid of the blocks"""
        n = more[-1]
        t = self.tin(t if t.is_floating_point() else self.sign(t))
        L = tm.sum(1, keepdim=True)
        k = torch.arange(t.shape[1], device=t.device)[None].expand(len(t), -1)
        for b in self.tenc:
            t = b(t, tm, k)
        p = (k + 0.5) / L * n[:, None] / 2
        for b in self.blocks:
            b.mem = (t, tm, p)
        self.items = self.wp(more[0].to(t.dtype) @ t) if self.state else None
        if self.link:
            self.items = self.items + self.emb(more[1].clamp_min(0)) * (more[1] >= 0)[..., None]


class Encoder:
    def __init__(self, c, state=False, ix=None, asks=None):
        """state: also say which tokens belong to every plan item; ix: also give its parent as an index of this vocabulary;
        asks: name of the plan of selfgloss.py, whose items are linked to the word of the sentence that asks for them"""
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.c, self.state, self.ix = c, state, ix
        self.links = json.loads((ROOT / "plan" / f"{c}_links.json").read_text()) if ix else None
        f = ROOT / "plan" / f"{c}_{asks}_asks.json"
        self.asks = json.loads(f.read_text())["asks"] if asks and f.exists() else {}
        self.tok = AutoTokenizer.from_pretrained(MBART, src_lang=LANG[c])
        self.net = AutoModelForSeq2SeqLM.from_pretrained(MBART, dtype=torch.float16).model.encoder.to(DEV).eval()

    def tokens_of(self, texts, plans, offsets):
        """[B,K,L] mean over the tokens of every planned word, or of the word that asks for this sign; else nothing"""
        at = torch.zeros(len(texts), max(len(p) for p, _ in plans) + 2, offsets.shape[1])
        for b, (t, (p, _)) in enumerate(zip(texts, plans)):
            seen, where = collections.Counter(), collections.defaultdict(list)
            for w, i, j in spans(self.c, t):
                where[w].append((i, j))
            for k, w in enumerate(p):
                asking = [u for u in where if w in self.asks.get(u, ())] if w not in where else []
                if asking:
                    w = max(asking, key=lambda u: self.asks[u][w])
                if w in where:
                    i, j = where[w][min(seen[w], len(where[w]) - 1)]
                    seen[w] += 1
                    hit = [r for r, (u, v) in enumerate(offsets[b].tolist()) if max(u, i) < min(v, j)]
                    at[b, k + 1, hit] = 1 / max(1, len(hit))
        return at.to(DEV)

    def parents(self, texts, plans, k):
        up = torch.full((len(texts), k), -1)
        for b, (t, (p, _)) in enumerate(zip(texts, plans)):
            q = self.links.get(t, {})
            up[b, 1 : len(p) + 1] = torch.tensor([self.ix.get(q.get(w), -1) for w in p], dtype=torch.long)
        return up.to(DEV)

    @torch.no_grad()
    def __call__(self, texts, plans=None):
        x = self.tok(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=128, return_offsets_mapping=self.state)
        at = (self.tokens_of(texts, plans, x["offset_mapping"]),) if self.state else ()
        if self.ix:
            at = (*at, self.parents(texts, plans, at[0].shape[1]))
        i, m = x["input_ids"].to(DEV), x["attention_mask"].to(DEV)
        return self.net(input_ids=i, attention_mask=m).last_hidden_state.float(), m.bool(), *at


class PlanWords:
    """the sign plan as the text of a text-only network: same signs, no place in time"""

    def __init__(self, gloss):
        self.ix = {g: k for k, g in enumerate(sorted({g for q in gloss for g in q}))}

    def __call__(self, plans, _=None):
        n = max(1, *map(len, plans))
        t, m = torch.full((len(plans), n), len(self.ix)), torch.zeros(len(plans), n, dtype=torch.bool)
        for i, q in enumerate(plans):
            t[i, : len(q)], m[i, : max(1, len(q))] = torch.tensor([self.ix.get(g, len(self.ix)) for g in q], dtype=torch.long), True
        return t.to(DEV), m.to(DEV)


class Whole(Data):
    """clips without a sign plan: one item covers the clip; joints are computed per batch to save memory"""

    def __init__(self, c, fk, vocab=None, signers=None):
        self.d = d = pack(c)
        n = np.diff(d["off"])
        if "signer" not in d:
            d["signer"] = [(re.search(r"-(\d+)-rgb", q) or [0, "?"])[1] for q in d["names"]]
        d["windows"] = [[("<s>", 0, 1), ("<clip>", 1, int(k) - 1), ("</s>", int(k) - 1, int(k))] for k in n]
        self.keep, self.off, self.len, self.fk = list(range(len(n))), d["off"], n, fk
        self.vocab = vocab or ["</s>", "<clip>", "<s>"]
        self.ix = {g: k for k, g in enumerate(self.vocab)}
        self.signers = signers or sorted(set(d["signer"]))
        self.si = {s: k for k, s in enumerate(self.signers)}
        self.X, self.ok = d["X"].to(DEV), d["ok"].to(DEV)
        self.body = self.hands = self.X[:, :1]

    def batch(self, ids, rng, stretch=0.15):
        B = super().batch(ids, rng, stretch)
        with torch.no_grad():
            B["body"], B["hands"] = joints(self.fk, B["x"])
        return B


class Worded(Whole):
    """the content words of the sentence as plan; their frames come from h2s_align.py, word_align.py or realign.py"""

    def __init__(self, c, fk, vocab=None, signers=None, windows="words", least=1):
        """words with fewer than `least` clips share the entry of unknown words"""
        super().__init__(c, fk, None, signers)
        w = torch.load(ROOT / "cache" / f"{c}_{windows}.pt", weights_only=False)
        self.d["windows"] = [[("<s>", 0, max(1, q[0][1]))] + q + [("</s>", q[-1][2], int(k))] if q else [] for q, k in zip(w, self.len)]
        self.keep = [i for i, q in enumerate(w) if q]
        n = collections.Counter(g for q in self.d["windows"] for g, *_ in q)
        self.vocab = vocab or sorted(g for g, k in n.items() if k >= least)
        self.ix = {g: k for k, g in enumerate(self.vocab)}
        f = ROOT / "plan" / f"{c}_{windows}_learned.json"  # order.py: words that no reader sees in the signing
        self.dropped = set(json.loads(f.read_text())["dropped"]) if f.exists() else set()


def word_plan(c, texts, data, every=False):
    """every: unknown words stay in the plan, known by their states only"""
    return [([w for w in content(c, t) if (every or w in data.ix) and w not in data.dropped], None) for t in texts]


def stored_encoder(c, st, data):
    a = st["args"]
    return Encoder(c, a.get("state", False), data.ix if a.get("link") else None, a.get("windows"))


def stored_data(c, fk, st):
    """training data as the stored checkpoint saw it"""
    a = st["args"]
    if a.get("words"):
        return Worded(c, fk, st["vocab"], st["signers"], a.get("windows", "words"), a.get("least", 1))
    return Whole(c, fk, st["vocab"], st["signers"]) if a.get("noplan") else Data(c, st["vocab"], st["signers"])


def stored_plan(c, st, data, texts, name="plan"):
    """validation plans for the stored checkpoint"""
    a = st["args"]
    name = a.get("plan", "plan") if name == "plan" else name
    if a.get("words") and name != "plan":
        return load_plan(c, name)
    return [(["<clip>"], None)] * len(texts) if a.get("noplan") else word_plan(c, texts, data, a.get("state")) if a.get("words") else load_plan(c, name)


@torch.no_grad()
def generate(net, enc, data, texts, plans, totals, signer=None, bs=64, hard=False):
    net.eval()
    out = [None] * len(plans)
    order = np.argsort(totals)
    for q in range(0, len(plans), bs):
        ids = order[q : q + bs]
        P, N = [plans[i] for i in ids], [totals[i] for i in ids]
        g, w, gm = fill(P, data, hard=hard)
        n = torch.tensor(N, device=DEV)
        with torch.autocast("cuda", torch.bfloat16):
            net.text(*enc([texts[i] for i in ids], P), n)
            ld = torch.log(torch.stack((torch.ones_like(n), n - 2, torch.ones_like(n)), 1).float()) if net.noplan else None
            x = marginal(net, data, g, gm, w, n, (max(N) + 3) // 4 * 4, signer, ld)
        for i, y in zip(ids, export(x, N)):
            out[i] = y
    net.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--every", type=int, default=1500)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--tdrop", type=float, default=0.1)
    p.add_argument("--vel", type=float, default=1.0)
    p.add_argument("--pose", type=float, default=1.0)
    p.add_argument("--sep", action="store_true")
    p.add_argument("--noplan", action="store_true")
    p.add_argument("--words", action="store_true", help="the plan is the content words of the sentence, no gloss")
    p.add_argument("--windows", default="words", help="sign borders for --words")
    p.add_argument("--init", default=None, help="start from this checkpoint")
    p.add_argument("--state", action="store_true", help="every plan item also gets the states of its word in the sentence")
    p.add_argument("--link", action="store_true", help="with --state: every plan item also gets the entry of its parent word (synonyms.py)")
    p.add_argument("--least", type=int, default=1, help="words with fewer training clips have no entry of their own")
    p.add_argument("--hide", type=float, default=0.05, help="share of plan items whose entry is hidden in training")
    p.add_argument("--planattn", action="store_true", help="with --noplan: the network reads the sign plan by cross-attention instead of the sentence")
    p.add_argument("--pmix", type=float, default=0.5)
    p.add_argument("--plan", default="plan")
    p.add_argument("--arms", action="store_true")
    p.add_argument("--mode", default="soft", choices=("soft", "hard", "plain"))
    p.add_argument("--gate", type=float, default=-1.0)
    p.add_argument("--sdrop", type=float, default=0.15)
    A = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng, fk = np.random.default_rng(0), fk_model()
    data = Whole(A.corpus, fk) if A.noplan else Worded(A.corpus, fk, windows=A.windows, least=A.least) if A.words else Data(A.corpus)
    U, V = len(data.vocab), len(data.signers)
    Net.extra = 26 if A.arms else 2
    TextNet.state, TextNet.link = A.state, A.link
    net, ema = (TextNet(U, V, A.d, A.layers, False, A.drop).to(DEV) for _ in range(2))
    net.noplan = ema.noplan = A.noplan
    net.mode = ema.mode = A.mode
    enc = PlanWords(data.d["gloss"]) if A.planattn else Encoder(A.corpus, A.state, data.ix if A.link else None, A.windows)
    if A.planattn:
        net.sign, ema.sign = (nn.Embedding(len(enc.ix) + 1, 1024).to(DEV) for _ in range(2))
    if A.init:
        net.load_state_dict(torch.load(ROOT / "ckpt" / f"{A.corpus}_{A.init}.pt", weights_only=False, map_location=DEV)["state"])
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), A.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    S, total = Scorer(A.corpus, fk), frames(A.corpus)
    vt = pack(A.corpus, "val")["texts"]
    cv = None if A.noplan or (A.words and A.plan == "plan") or not A.pmix else load_plan(A.corpus, A.plan + "_train")
    plans = dict(text=[(["<clip>"], None)] * len(vt)) if A.noplan else dict(words=word_plan(A.corpus, vt, data, A.state)) if A.words and A.plan == "plan" else dict(pred=load_plan(A.corpus, A.plan)) if A.words else dict(gt=[(g, None) for g in S.gloss], pred=load_plan(A.corpus, A.plan))
    seen = load_plan(A.corpus, A.plan + "_train") if A.planattn else None
    if A.planattn:
        vt = [q for q, _ in load_plan(A.corpus, A.plan)]
    keep, t0, log, pool = np.array(data.keep), time.time(), [], []
    print("signers", data.signers, "clips", len(keep), flush=True)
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
        use = [bool(cv and rng.random() < A.pmix and cv[i][0]) for i in ids]
        P = [cv[i] if u else ([q[0] for q in data.d["windows"][i][1:-1]], None) for i, u in zip(ids, use)]
        g, w, gm = fill(P, data, B["g"].shape[1])
        e = g.shape[1] - B["g"].shape[1]
        a, z, own = F.pad(B["a"], (0, e)), F.pad(B["e"], (0, e)), torch.tensor(use, device=DEV)
        w = w * (torch.rand(w.shape[:2], device=DEV) >= A.hide)[..., None]
        s = torch.where(torch.rand(len(g), device=DEV) < A.sdrop, V, B["s"])
        t, tm, *at = enc([seen[i][0] if rng.random() < A.pmix and seen[i][0] else data.d["gloss"][i] for i in ids] if A.planattn else [data.d["texts"][i] for i in ids], P)
        tm = tm & ((torch.rand(tm.shape, device=DEV) >= A.tdrop) | (torch.arange(tm.shape[1], device=DEV) == 0))
        if A.link:
            at[1] = at[1].masked_fill(torch.rand(at[1].shape, device=DEV) < A.hide, -1)
        with torch.autocast("cuda", torch.bfloat16):
            net.text(t, tm, *at, B["fm"].sum(1))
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
            print(it, "pose %.3f geo %.3f vel %.3f gone %.3f dur %.3f gn %.2f" % tuple(torch.stack(log).mean(0).tolist()), f"{it / (time.time() - t0):.1f} it/s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
            log = []
        if it % A.every == 0 or it == A.steps:
            for k, who in [(k, "share") for k in plans] + [(list(plans)[-1], None)]:
                q, tag = generate(ema, enc, data, vt, plans[k], total, signer=who), f"{A.name}_{k}" + ("" if who else "_hidden")
                S(tag, q, dict(step=it))
                save(f"{A.corpus}_{tag}", q)
    torch.save(dict(state=ema.state_dict(), vocab=data.vocab, signers=data.signers, args=vars(A)), ROOT / "ckpt" / f"{A.corpus}_{A.name}.pt")
    k = list(plans)[-1]
    x = oracle_signer(lambda i, s: generate(ema, enc, data, [vt[q] for q in i], [plans[k][q] for q in i], [total[q] for q in i], signer=s), A.corpus, data)
    S(f"{A.name}_{k}_signer", x)  # the true signer is not known to a text-only system; upper bound only
    save(f"{A.corpus}_{A.name}_{k}_signer", x)


if __name__ == "__main__":
    main()
