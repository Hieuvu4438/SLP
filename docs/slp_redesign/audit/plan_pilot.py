"""Planner variants on one fold: which one writes better plans for sentences that it has not seen? (GPU)

The planner writes sign after sign and always sees the right ones before (teacher forcing), so it can guess the next sign
from its neighbours and read the sentence less. That is what Self-Flow and Semantic Self-Flow describe for images; here the
history is corrupted instead of the noise level.
usage: plan_pilot.py <corpus> <run folder> <variant> [<variant> ...]
variant = comma-separated `base`, history=<share of the written signs that are replaced>, of=<share of the sentences where this
          happens, default 1>, by=mask|random, source=<share of the word pieces of the sentence that are masked>, drop=<dropout>,
          agree=<weight of the symmetric KL divergence between two passes with other dropout masks>, epochs=, seed=,
          swap=<share of the looks at a sentence that show a changed one: a word and its sign exchanged, new_sentences.py>,
          share=<part of the sentences to learn from; give epochs = 12 / share for the same number of steps>,
          limit=<sentences, for a trial>
Names of the training clips = signs.json of the run. Scores: held-out training sentences of fold 0 against their own names
(no gloss). Results: outputs/slp_redesign/plan_pilot.jsonl
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from kit import ROOT, split
from new_sentences import Changing, Exchange
from plan_check import distance
from torch.nn import functional as F

from methods.plan_render_refine.names import RARE
from methods.plan_render_refine.planner import BOS, EOS, LANGUAGE, Planner, fit, plan
from methods.plan_render_refine.sentence import Sentences


LM = "facebook/mbart-large-cc25"


class Variant(Planner):
    how: dict = {}

    def loss(self, texts, plans, label_smoothing):
        h, dev = self.how, self.emb.device
        n = max(map(len, plans)) + 1
        x, y = torch.full((len(plans), n), EOS), torch.full((len(plans), n), -100)
        for b, g in enumerate(plans):
            i = [self.index[q] for q in g]
            x[b, 0], x[b, 1 : len(i) + 1], y[b, : len(i) + 1] = BOS, torch.tensor(i), torch.tensor(i + [EOS])
        if h.get("history"):
            hit = (torch.rand(x.shape) < h["history"]) & (torch.rand(len(x), 1) < h.get("of", 1.0)) & (x > EOS)
            x = torch.where(hit, torch.randint(2, len(self.emb), x.shape) if h.get("by") == "random" else torch.full_like(x, EOS), x)
        x, y = x.to(dev), y.to(dev)

        def once():
            with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
                return self.step(x, (y != -100).long(), *self.encode(texts)).float()

        z = [once() for _ in range(2 if h.get("agree") else 1)]
        L = sum(F.cross_entropy(v.flatten(0, 1), y.flatten(), ignore_index=-100, label_smoothing=label_smoothing) for v in z) / len(z)
        if h.get("agree"):
            p, q = (v[y != -100].log_softmax(-1) for v in z)
            L = L + h["agree"] * 0.5 * (F.kl_div(p, q, log_target=True, reduction="batchmean") + F.kl_div(q, p, log_target=True, reduction="batchmean"))
        return L

    def encode(self, texts):
        share = self.how.get("source", 0) if self.training else 0
        if not share:
            return super().encode(texts)
        x = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(self.emb.device)
        i, special = x["input_ids"], torch.tensor(self.tok.all_special_ids, device=self.emb.device)
        i = torch.where((torch.rand(i.shape, device=i.device) < share) & ~torch.isin(i, special), self.tok.mask_token_id, i)
        return self.enc(input_ids=i, attention_mask=x["attention_mask"]).last_hidden_state, x["attention_mask"]


def main(c, run, *variants):
    dev, tr = "cuda" if torch.cuda.is_available() else "cpu", split(c, "train")
    named = json.loads((Path(run) / "signs.json").read_text())
    count = Counter(g for q in named.values() for g in {z[0] for z in q})
    names = {}  # sentence -> the longest of its sequences (signs under 4 frames are missing in some clips)
    for r in (tr.inputs[i] for i in range(len(tr.inputs))):
        q = [g if count[g] >= 5 else RARE for g, _, _ in named.get(r["name"], [])]
        if len(q) > len(names.get(r["text"], [])):
            names[r["text"]] = q
    signs, texts = sorted({g for q in names.values() for g in q}), sorted(names)
    fold = np.random.default_rng(1).integers(0, 5, len(texts))
    old, new = [(t, names[t]) for t, k in zip(texts, fold) if k], [t for t, k in zip(texts, fold) if not k]
    print(f"{c}: {len(signs)} signs, {len(old)} sentences to learn from, {len(new)} new ones", flush=True)
    exchange = None
    for v in variants:
        kv = dict(a.split("=") if "=" in a else (a, 1) for a in v.split(","))
        torch.manual_seed(int(kv.get("seed", 0)))
        t0, net = time.time(), Variant(LM, LANGUAGE[c], signs, drop=float(kv.get("drop", 0.1))).to(dev)
        net.how = {k: x if k == "by" else float(x) for k, x in kv.items() if k in ("history", "of", "by", "source", "agree")}
        k = int(kv.get("limit", len(texts)))
        new = new[:k]
        learn = old[:k]
        if "share" in kv:  # learning curve: a random part of the sentences, the same number of steps
            learn = [learn[i] for i in np.random.default_rng(int(kv.get("seed", 0))).permutation(len(learn))[: round(float(kv["share"]) * len(learn))]]
        if "swap" in kv:  # everything that the exchange needs comes from the sentences of the other folds
            if exchange is None:
                exchange = Exchange(c, learn, Sentences(LM, LANGUAGE[c], dev).vectors([t for t, _ in learn]), leave={RARE})
                print(f"{len(exchange.sign)} words with a clear sign, {sum(bool(z) for z in exchange.like.values())} of them can be exchanged", flush=True)
            learn = Changing(learn, exchange, float(kv["swap"]), int(kv.get("seed", 0)))
        fit(net, learn, epochs=int(kv.get("epochs", 12)), seed=int(kv.get("seed", 0)))
        P = plan([net], new)
        hit = sum(len(set(p) & set(names[t])) for (p, _), t in zip(P, new))
        said, true = sum(len(set(p)) for p, _ in P), sum(len(set(names[t])) for t in new)
        err = sum(distance(p, names[t]) for (p, _), t in zip(P, new)) / sum(len(names[t]) for t in new)
        row = dict(corpus=c, variant=v, reached=round(100 * hit / true, 2), right=round(100 * hit / said, 2), f1=round(200 * hit / (true + said), 2), wer=round(100 * err, 2),
                   length=round(sum(len(p) for p, _ in P) / sum(len(names[t]) for t in new), 3), minutes=round((time.time() - t0) / 60, 1))
        print(row, flush=True)
        with (ROOT / "plan_pilot.jsonl").open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(*sys.argv[1:])
