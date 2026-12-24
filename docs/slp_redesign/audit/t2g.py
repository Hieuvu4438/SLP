"""Pilot: sentence -> gloss order. Fine-tunes a pretrained language model on TRAIN pairs.

usage: t2g.py <corpus> <name> [--model mbart|qwen] [--epochs N] [--hold 0.05]
Epoch choice uses sentences held out of TRAIN; validation is only scored.
Writes outputs/slp_redesign/plan/<corpus>_<name>.json = {clip index: [gloss, ...]} for validation, plus n-best lists.

--folds K: K models, each trained without one K-th of the TRAIN sentences. Gives every training clip a plan with
the errors the model really makes on unseen text (<corpus>_<name>_train.json, with a confidence per gloss) and, for
validation, a vote over the K models (minimum expected edit distance over their n-best lists).
"""

import argparse
import collections
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from kit import DEV, ROOT, pack
from recog import align
from torch.nn import functional as F

MBART = next(Path.home().glob(".cache/huggingface/hub/models--facebook--mbart-large-cc25/snapshots/*/tokenizer.json")).parent
QWEN = "third_party/MaDiS/deps/Qwen3-0.6B-Base-en-zh-de"
LANG = dict(phoenix="de_DE", csl="zh_CN", how2sign="en_XX")


def scores(hyp, ref):
    e = [align(h, r) for h, r in zip(hyp, ref)]
    n = sum(map(len, ref))
    c = sum(sum((collections.Counter(h) & collections.Counter(r)).values()) for h, r in zip(hyp, ref))
    m, t = np.zeros(4), np.zeros(4)
    for h, r in zip(hyp, ref):
        for k in range(4):
            u, v = (collections.Counter(tuple(z[i : i + k + 1]) for i in range(len(z) - k)) for z in (h, r))
            m[k] += sum((u & v).values())
            t[k] += max(0, len(h) - k)
    q, bp = m / np.maximum(t, 1), min(1.0, math.exp(1 - n / max(1, sum(map(len, hyp)))))
    bleu = 100 * bp * math.exp(np.log(np.maximum(q, 1e-9)).mean())
    return dict(recall=100 * sum(len(h) for _, h in e) / n, wer=100 * sum(d for d, _ in e) / n, bag=100 * c / n, prec=100 * c / max(1, sum(map(len, hyp))), bleu4=bleu, bleu1=100 * bp * q[0], ratio=sum(map(len, hyp)) / n)


class Text2Gloss:
    def __init__(self, c, kind, drop=0.1, state=None, vocab=None):
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        self.c, self.kind = c, kind
        if kind == "mbart":
            self.tok = AutoTokenizer.from_pretrained(MBART, src_lang=LANG[c], tgt_lang=LANG[c])
            self.net = AutoModelForSeq2SeqLM.from_pretrained(MBART, dropout=drop, attention_dropout=0.0, dtype=torch.float32)
        else:
            self.tok = AutoTokenizer.from_pretrained(QWEN, padding_side="right")
            self.net = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32, attn_implementation="sdpa")
            import pickle

            self.map = pickle.load(open(f"{QWEN}/map_ids.pkl", "rb"))  # the released checkpoint keeps 37,764 of the tokens
            self.unmap = {v: k for k, v in self.map.items()}
            self.eos = self.map[self.tok.eos_token_id]
        self.net.to(DEV)
        self.back = {}
        for g, _ in sorted(vocab.items(), key=lambda q: q[1]):
            self.back[self.norm(g)] = g

    def norm(self, g):
        return g.lower()

    def target(self, g):
        return " ".join(map(self.norm, g))

    def ids(self, t):
        return [self.map[i] for i in self.tok(t, add_special_tokens=False)["input_ids"] if i in self.map]

    def batch(self, texts, gloss):
        if self.kind == "mbart":
            a = self.tok(texts, text_target=[self.target(g) for g in gloss], return_tensors="pt", padding=True, truncation=True, max_length=160)
            y = a.pop("labels")
            pad = self.tok.pad_token_id
            y = y.masked_fill(y == pad, -100)
            return {k: v.to(DEV) for k, v in a.items() if k in ("input_ids", "attention_mask")}, y.to(DEV)
        eos = self.eos
        ids, lab = [], []
        for t, g in zip(texts, gloss):
            p = self.ids(t + "\n=>")
            q = self.ids(" " + self.target(g)) + [eos]
            ids.append(p + q)
            lab.append([-100] * len(p) + q)
        n = max(map(len, ids))
        x = torch.tensor([i + [eos] * (n - len(i)) for i in ids])
        y = torch.tensor([i + [-100] * (n - len(i)) for i in lab])
        m = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids])
        return dict(input_ids=x.to(DEV), attention_mask=m.to(DEV)), y.to(DEV)

    def loss(self, texts, gloss, smooth=0.1):
        x, y = self.batch(texts, gloss)
        with torch.autocast("cuda", torch.bfloat16):
            if self.kind == "mbart":
                pad = self.tok.pad_token_id
                full = y.masked_fill(y == -100, pad)  # mBART: decoder input = target rotated by one
                last = (full != pad).sum(1) - 1
                dec = torch.cat((full.gather(1, last[:, None]), full[:, :-1]), 1)
                lo = self.net(**x, decoder_input_ids=dec).logits
            else:
                lo = self.net(**x).logits[:, :-1]
                y = y[:, 1:]
        return F.cross_entropy(lo.float().flatten(0, 1), y.flatten(), ignore_index=-100, label_smoothing=smooth)

    @torch.no_grad()
    def decode(self, texts, beams=5, nbest=1, bs=64):
        self.net.eval()
        out = [None] * len(texts)
        order = np.argsort([len(t) for t in texts])
        for s in range(0, len(texts), bs):
            ids = order[s : s + bs]
            q = [texts[i] for i in ids]
            kw = dict(num_beams=beams, num_return_sequences=nbest, max_new_tokens=100, do_sample=False, length_penalty=1.0)
            with torch.autocast("cuda", torch.bfloat16):
                if self.kind == "mbart":
                    x = self.tok(q, return_tensors="pt", padding=True, truncation=True, max_length=160).to(DEV)
                    y = self.net.generate(input_ids=x["input_ids"], attention_mask=x["attention_mask"], decoder_start_token_id=self.tok.convert_tokens_to_ids(LANG[self.c]), **kw)
                    txt = self.tok.batch_decode(y, skip_special_tokens=True)
                else:
                    p = [self.ids(t + "\n=>") for t in q]
                    n = max(map(len, p))
                    x = torch.tensor([[self.eos] * (n - len(i)) + i for i in p], device=DEV)
                    m = torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in p], device=DEV)
                    y = self.net.generate(input_ids=x, attention_mask=m, pad_token_id=self.eos, eos_token_id=self.eos, **kw)
                    txt = [self.tok.decode([self.unmap[int(j)] for j in r if int(j) != self.eos]) for r in y[:, n:].cpu()]
            for k, i in enumerate(ids):
                out[i] = [[self.back.get(w, w) for w in t.split()] for t in txt[k * nbest : (k + 1) * nbest]]
        self.net.train()
        return out


    @torch.no_grad()
    def confidence(self, texts, plans, bs=64):
        """probability of every gloss given the text and the glosses before it"""
        self.net.eval()
        out = []
        for s in range(0, len(texts), bs):
            t, g = texts[s : s + bs], plans[s : s + bs]
            x, y = self.batch(t, g)
            pad = self.tok.pad_token_id
            full = y.masked_fill(y == -100, pad)
            last = (full != pad).sum(1) - 1
            dec = torch.cat((full.gather(1, last[:, None]), full[:, :-1]), 1)
            with torch.autocast("cuda", torch.bfloat16):
                lp = self.net(**x, decoder_input_ids=dec).logits.float().log_softmax(-1).gather(-1, full[..., None])[..., 0].cpu()
            for b in range(len(t)):
                piece = self.tok.convert_ids_to_tokens(full[b].tolist())
                w, k = [0.0] * len(g[b]), -1
                for q, v in zip(piece, lp[b].tolist()):
                    if q in (self.tok.eos_token, self.tok.pad_token) or q in LANG.values():
                        break
                    k += q.startswith("\u2581")
                    if 0 <= k < len(w):
                        w[k] += v
                out.append([round(math.exp(v), 3) for v in w])
        self.net.train()
        return out


def fit(T, pairs, A, epochs, rng):
    opt = torch.optim.AdamW(T.net.parameters(), A.lr, weight_decay=0.01, fused=True)
    total, i = epochs * math.ceil(len(pairs) / A.bs), 0
    T.net.train()
    for _ in range(epochs):
        o = rng.permutation(len(pairs))
        for s in range(0, len(o), A.bs):
            for g in opt.param_groups:
                g["lr"] = A.lr * min(1, i / 300) * max(0.05, 1 - i / total)
            b = [pairs[k] for k in o[s : s + A.bs]]
            loss = T.loss([t for t, _ in b], [g for _, g in b], A.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(T.net.parameters(), 1.0)
            opt.step()
            i += 1


def vote(lists):
    """hypothesis with the smallest mean edit rate to all others; earlier beams and more models weigh more"""
    h = [(g, 1.0 / (1 + k)) for nb in lists for k, g in enumerate(nb) if g]
    if not h:
        return []
    return min((sum(w * align(g, r)[0] / max(len(r), 1) for r, w in h), k) for k, (g, _) in enumerate(h))[1], h


def crossfit(A):
    tr, va = pack(A.corpus), pack(A.corpus, "val")
    pairs = sorted({(t, " ".join(g)) for t, g in zip(tr["texts"], tr["gloss"]) if g})
    texts = np.array(sorted({t for t, _ in pairs}), dtype=object)
    fold = dict(zip(texts, np.random.default_rng(1).integers(0, A.folds, len(texts))))
    vocab = collections.Counter(g for _, q in pairs for g in q.split())
    plan, nb, t0 = {}, [], time.time()
    for k in range(A.folds):
        torch.manual_seed(k)
        T = Text2Gloss(A.corpus, A.model, A.drop, vocab=vocab)
        fit(T, [(t, g.split()) for t, g in pairs if fold[t] != k], A, A.epochs, np.random.default_rng(k))
        q = [t for t in texts if fold[t] == k]
        h = [x[0] for x in T.decode(q, 5)]
        plan.update({t: (g, c) for t, g, c in zip(q, h, T.confidence(q, h))})
        v = T.decode(va["texts"], 5, 5)
        nb.append(v)
        ref = dict(pairs)
        print(k, f"{time.time() - t0:.0f}s", "unseen train", {a: round(float(b), 1) for a, b in scores(h, [ref[t].split() for t in q]).items()}, "| val", {a: round(float(b), 1) for a, b in scores([x[0] for x in v], va["gloss"]).items()}, flush=True)
        del T
        torch.cuda.empty_cache()
    best = []
    for i in range(len(va["texts"])):
        r = vote([m[i] for m in nb])
        best.append(r[1][r[0]][0] if r else [])
    print("vote over models, val", {a: round(float(b), 1) for a, b in scores(best, va["gloss"]).items()}, flush=True)
    d = ROOT / "plan"
    json.dump({str(i): plan.get(t, ([], [])) for i, t in enumerate(tr["texts"])}, open(d / f"{A.corpus}_{A.name}_train.json", "w"), ensure_ascii=False)
    json.dump({str(i): g for i, g in enumerate(best)}, open(d / f"{A.corpus}_{A.name}.json", "w"), ensure_ascii=False)
    json.dump({str(i): [m[i] for m in nb] for i in range(len(best))}, open(d / f"{A.corpus}_{A.name}_nbest.json", "w"), ensure_ascii=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--model", default="mbart")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--drop", type=float, default=0.3)
    p.add_argument("--smooth", type=float, default=0.2)
    p.add_argument("--hold", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--folds", type=int, default=0)
    A = p.parse_args()
    if A.folds:
        return crossfit(A)
    torch.manual_seed(A.seed)
    rng = np.random.default_rng(A.seed)
    tr, va = pack(A.corpus), pack(A.corpus, "val")
    pairs = sorted({(t, " ".join(g)) for t, g in zip(tr["texts"], tr["gloss"]) if g})  # CSL repeats each sentence for several signers
    texts = sorted({t for t, _ in pairs})
    hold = set(np.array(texts, dtype=object)[np.random.default_rng(0).permutation(len(texts))[: round(A.hold * len(texts))]])
    use = [(t, g.split()) for t, g in pairs if t not in hold]
    dev = [(t, g.split()) for t, g in pairs if t in hold]
    vocab = collections.Counter(g for _, q in use for g in q)
    T = Text2Gloss(A.corpus, A.model, A.drop, vocab=vocab)
    opt = torch.optim.AdamW(T.net.parameters(), A.lr, weight_decay=0.01, fused=True)
    total = A.epochs * math.ceil(len(use) / A.bs)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, i / 300) * max(0.05, 1 - i / total))
    print("train pairs", len(use), "held out", len(dev), "vocab", len(vocab), "steps", total, flush=True)
    best, t0 = (-1, None), time.time()
    T.net.train()
    vt = va["texts"]
    for ep in range(1, A.epochs + 1):
        o, tot = rng.permutation(len(use)), 0.0
        for s in range(0, len(o), A.bs):
            b = [use[k] for k in o[s : s + A.bs]]
            loss = T.loss([t for t, _ in b], [g for _, g in b], A.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(T.net.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item()
        if ep % A.every == 0 or ep == A.epochs:
            line = f"ep {ep} loss {tot / math.ceil(len(o) / A.bs):.3f} {time.time() - t0:.0f}s"
            r = scores([h[0] for h in T.decode([t for t, _ in dev], 1)], [g for _, g in dev]) if dev else {}
            v = T.decode(vt, 5, 5)
            q = scores([h[0] for h in v], va["gloss"])
            print(line, "| held-out", {k: round(x, 1) for k, x in r.items()}, "| val beam5", {k: round(x, 1) for k, x in q.items()}, flush=True)
            key = r.get("recall", 0) - 0.5 * r.get("wer", 0) if dev else ep
            if key > best[0] or best[1] is None:
                best = (key, ep)
                json.dump({str(i): h[0] for i, h in enumerate(v)}, open(ROOT / "plan" / f"{A.corpus}_{A.name}.json", "w"), ensure_ascii=False)
                json.dump({str(i): h for i, h in enumerate(v)}, open(ROOT / "plan" / f"{A.corpus}_{A.name}_nbest.json", "w"), ensure_ascii=False)
                if A.epochs >= 5:
                    torch.save({k: x.half() if x.is_floating_point() else x for k, x in T.net.state_dict().items()}, f"/dev/shm/{A.corpus}_{A.name}.pt")
    print("chosen epoch", best[1], flush=True)


if __name__ == "__main__":
    main()
