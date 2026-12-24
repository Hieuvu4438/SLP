"""Sentence -> sign plan. mBART with whole signs as output symbols, so every position has a distribution over signs.

K-fold cross-fitting gives every training sentence the plan of a model that has not seen it: the renderer then learns
on plans with the errors it meets at test time. At test time the K models vote inside one beam search.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

BOS, EOS = 0, 1
LANGUAGE = dict(phoenix="de_DE", csl="zh_CN", how2sign="en_XX", de="de_DE", zh="zh_CN", en="en_XX")


def language_model(name: str, lang: str, dtype=torch.float32, **kw):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, src_lang=lang, tgt_lang=lang)
    return tok, AutoModelForSeq2SeqLM.from_pretrained(name, dtype=dtype, **kw)


class Planner(nn.Module):
    def __init__(self, name: str, lang: str, signs: list[str], drop: float = 0.1):
        super().__init__()
        self.signs = list(signs)
        self.index = {g: k + 2 for k, g in enumerate(self.signs)}
        self.tok, net = language_model(name, lang, dropout=drop, attention_dropout=0.0)
        self.enc, self.dec = net.model.encoder, net.model.decoder
        w = net.model.shared.weight.detach()
        e = [w[self.tok.convert_tokens_to_ids(lang)], w[self.tok.eos_token_id]]
        for g in self.signs:  # a sign starts as the mean of the word pieces of its gloss
            i = self.tok(g.lower().replace("-", " "), add_special_tokens=False)["input_ids"] or [self.tok.unk_token_id]
            e.append(w[i].mean(0))
        self.emb = nn.Parameter(torch.stack(e).clone())
        self.bias = nn.Parameter(torch.zeros(len(e)))
        self.scale = math.sqrt(w.shape[1]) if net.config.scale_embedding else 1.0
        self.dec.embed_tokens = nn.Embedding(1, 1)  # unused: signs come in as vectors

    def encode(self, texts: list[str]) -> tuple[Tensor, Tensor]:
        x = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(self.emb.device)
        return self.enc(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state, x["attention_mask"]

    def step(self, y: Tensor, mask, h: Tensor, hm: Tensor) -> Tensor:
        d = self.dec(inputs_embeds=self.emb[y] * self.scale, attention_mask=mask, encoder_hidden_states=h,
                     encoder_attention_mask=hm, use_cache=False).last_hidden_state
        return d @ self.emb.T + self.bias

    def loss(self, texts: list[str], plans: list[list[str]], label_smoothing: float) -> Tensor:
        n, dev = max(map(len, plans)) + 1, self.emb.device
        x, y = torch.full((len(plans), n), EOS), torch.full((len(plans), n), -100)
        for b, g in enumerate(plans):
            i = [self.index[q] for q in g]
            x[b, 0], x[b, 1 : len(i) + 1], y[b, : len(i) + 1] = BOS, torch.tensor(i), torch.tensor(i + [EOS])
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            z = self.step(x, (y != -100).long(), *self.encode(texts))
        return F.cross_entropy(z.float().flatten(0, 1), y.flatten(), ignore_index=-100, label_smoothing=label_smoothing)


def fit(net: Planner, pairs: list[tuple[str, list[str]]], epochs: int = 12, batch: int = 32, lr: float = 3e-5,
        label_smoothing: float = 0.2, seed: int = 0) -> None:
    rng, new = np.random.default_rng(seed), [net.emb, net.bias]
    old = [p for n, p in net.named_parameters() if n not in ("emb", "bias") and "embed_tokens" not in n]
    opt = torch.optim.AdamW([dict(params=old, lr=lr), dict(params=new, lr=5 * lr)], weight_decay=0.01)
    base, total, i = [g["lr"] for g in opt.param_groups], epochs * math.ceil(len(pairs) / batch), 0
    net.train()
    for _ in range(epochs):
        o = rng.permutation(len(pairs))
        for s in range(0, len(o), batch):
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * min(1, i / 300) * max(0.05, 1 - i / total)
            b = [pairs[k] for k in o[s : s + batch]]
            loss = net.loss([t for t, _ in b], [g for _, g in b], label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(old + new, 1.0)
            opt.step()
            i += 1
    net.eval()


@torch.no_grad()
def plan(nets: list[Planner], texts: list[str], beams: int = 5, longest: int = 45, batch: int = 48) -> list[tuple[list[str], list[float]]]:
    """beam search on the averaged probabilities of all networks -> (signs, probability of each sign) per sentence"""
    dev, signs = nets[0].emb.device, nets[0].signs
    out: list = [None] * len(texts)
    order = np.argsort([len(t) for t in texts])
    for s in range(0, len(texts), batch):
        ids = order[s : s + batch]
        b = len(ids)
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            memory = [tuple(z.repeat_interleave(beams, 0) for z in n.encode([texts[i] for i in ids])) for n in nets]
        y = torch.full((b * beams, 1), BOS, device=dev)
        lp = torch.full((b, beams), -1e9, device=dev)
        lp[:, 0] = 0
        own = torch.zeros(b * beams, 0, device=dev)
        done: list = [[] for _ in range(b)]
        for t in range(longest):
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                p = sum(n.step(y, None, *h)[:, -1].float().softmax(-1) for n, h in zip(nets, memory)) / len(nets)
            v, i = (lp.view(-1, 1) + p.clamp_min(1e-12).log()).view(b, -1).topk(2 * beams)
            src, sym = i // p.shape[1], i % p.shape[1]
            nl, ni, ns = torch.zeros_like(lp), torch.zeros(b, beams, dtype=torch.long, device=dev), torch.zeros(b, beams, dtype=torch.long, device=dev)
            for u in range(b):
                r = 0
                for w in range(2 * beams):
                    if r == beams:
                        break
                    z = int(u * beams + src[u, w])
                    if int(sym[u, w]) == EOS:
                        if v[u, w] > -1e8 and w < beams:
                            done[u].append((float(v[u, w]) / (t + 1), y[z, 1:].tolist(), own[z].tolist()))
                    else:
                        nl[u, r], ni[u, r], ns[u, r] = v[u, w], z, sym[u, w]
                        r += 1
            g, sym1 = ni.view(-1), ns.view(-1)
            own = torch.cat((own[g], p[g, sym1][:, None]), 1)
            y, lp = torch.cat((y[g], sym1[:, None]), 1), nl
            if all(len(d) >= beams and max(d)[0] > float(lp[u].max()) / (t + 2) for u, d in enumerate(done)):
                break
        for u, i in enumerate(ids):
            _, g, q = max(done[u]) if done[u] else (0, y[u * beams, 1:].tolist(), own[u * beams].tolist())
            out[i] = ([signs[k - 2] for k in g if k > 1], [float(z) for k, z in zip(g, q) if k > 1])
    return out


def cross_fit(name: str, lang: str, signs: list[str], pairs: list[tuple[str, list[str]]], folds: int, device: str,
              log=print, **kw) -> tuple[list[Planner], dict[str, tuple[list[str], list[float]]]]:
    """K networks and, for every training sentence, the plan of the network that did not train on it"""
    texts = sorted({t for t, _ in pairs})
    fold = dict(zip(texts, np.random.default_rng(1).integers(0, folds, len(texts)).tolist()))
    nets, unseen = [], {}
    for k in range(folds):
        torch.manual_seed(k)
        net = Planner(name, lang, signs).to(device)
        fit(net, [(t, g) for t, g in pairs if folds == 1 or fold[t] != k], seed=k, **kw)
        q = [t for t in texts if fold[t] == k]
        unseen.update(zip(q, plan([net], q)))
        nets.append(net.half() if torch.device(device).type == "cuda" else net)
        log(f"planner {k + 1}/{folds} done")
    return nets, unseen
