"""Pilot: a larger language model with LoRA as sign planner, sentence -> glosses written as text. (GPU)

Trained on unique TRAIN sentences; the number of epochs is read off held-out TRAIN sentences (--hold), then --hold 0
trains on all of them. Output like planner.py: plan/<corpus>_<name>.json and _nbest.json for the validation sentences.
usage: llm_planner.py <corpus> <name> [--epochs N] [--hold .05] [--model DIR]
       llm_planner.py <corpus> <name> --vote a,b,...      minimum-risk choice among the n-best lists of several planners
"""

import argparse
import collections
import difflib
import json
import math
import time

import numpy as np
import torch
from kit import DEV, ROOT, pack
from planner import fmt
from recog import align

ASK = dict(csl=("句子：", "\n手语："), phoenix=("Satz: ", "\nGlossen: "))


class Words:
    """glosses <-> text; German glosses are written in lower case, which the tokenizer splits far less"""

    def __init__(self, c, gloss):
        n = collections.Counter(g for q in gloss for g in q)
        self.c, self.back = c, {}
        for g, _ in sorted(n.items(), key=lambda z: z[1]):
            self.back[self.plain(g)] = g  # the more frequent spelling wins

    def plain(self, g):
        return g.lower() if self.c == "phoenix" else g

    def read(self, s):
        out = []
        for w in s.replace("\n", " ").split():
            if w not in self.back:
                near = difflib.get_close_matches(w, self.back, 1, 0.75)
                if not near:
                    continue
                w = near[0]
            out.append(self.back[w])
        return out


def vote(lists, alpha=1.0):
    """per clip: the candidate with the smallest expected word error against all candidates of all systems"""
    out = []
    for i in range(len(lists[0])):
        h, w = [], []
        for x in lists:
            s = np.array([q[1] for q in x[i]], float)
            p = np.exp(alpha * (s - s.max()) * np.array([len(q[0]) + 1 for q in x[i]]))
            h += [q[0] for q in x[i]]
            w += (p / p.sum()).tolist()
        risk = [sum(v * align(a, b)[0] / max(1, len(b)) for b, v in zip(h, w)) for a in h]
        out.append(h[int(np.argmin(risk))])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("name")
    p.add_argument("--model", default="outputs/slp_redesign/models/Qwen3-4B-Base")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--smooth", type=float, default=0.1)
    p.add_argument("--hold", type=float, default=0.05)
    p.add_argument("--vote", default=None)
    A = p.parse_args()
    c, tr, va, d = A.corpus, pack(A.corpus), pack(A.corpus, "val"), ROOT / "plan"
    if A.vote:
        L = [[z[str(i)] for i in range(len(va["texts"]))] for a in A.vote.split(",") for z in [json.load(open(d / f"{c}_{a}_nbest.json"))]]
        for a, x in zip(A.vote.split(","), L):
            print(a, "first", fmt([q[0][0] for q in x], va["gloss"]), "| own vote", fmt(vote([x]), va["gloss"]))
        h = vote(L)
        print("all", fmt(h, va["gloss"]))
        json.dump({str(i): [g, None] for i, g in enumerate(h)}, open(d / f"{c}_{A.name}.json", "w"), ensure_ascii=False)
        return
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    W, (a0, a1) = Words(c, tr["gloss"]), ASK[c]
    pairs = [(t, g.split()) for t, g in sorted({(t, " ".join(g)) for t, g in zip(tr["texts"], tr["gloss"]) if g})]
    texts = sorted({t for t, _ in pairs})
    hold = set(np.random.default_rng(1).permutation(texts)[: int(A.hold * len(texts))])
    use, ho = [q for q in pairs if q[0] not in hold], [q for q in pairs if q[0] in hold]
    tok = AutoTokenizer.from_pretrained(A.model)
    net = AutoModelForCausalLM.from_pretrained(A.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV)
    net = get_peft_model(net, LoraConfig(r=A.rank, lora_alpha=2 * A.rank, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    end = tok.eos_token_id
    X = [(tok(a0 + t + a1)["input_ids"], tok(" ".join(map(W.plain, g)))["input_ids"] + [end]) for t, g in use]
    opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], A.lr, weight_decay=0.01, fused=True)
    rng, steps, it, t0 = np.random.default_rng(0), A.epochs * (len(X) // A.bs), 0, time.time()
    print("sentence pairs", len(X), "held out", len(ho), "steps", steps, flush=True)

    @torch.no_grad()
    def write(q, beams, n=1, bs=32):
        net.eval()
        tok.padding_side = "left"
        out, order = [None] * len(q), np.argsort([len(t) for t in q])
        for s in range(0, len(q), bs):
            ids = order[s : s + bs]
            x = tok([a0 + q[i] + a1 for i in ids], return_tensors="pt", padding=True).to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                y = net.generate(**x, max_new_tokens=110, do_sample=False, num_beams=beams, num_return_sequences=n, eos_token_id=end, pad_token_id=end, return_dict_in_generate=True, output_scores=beams > 1)
            z = tok.batch_decode(y.sequences[:, x["input_ids"].shape[1] :], skip_special_tokens=True)
            sc = y.sequences_scores.tolist() if beams > 1 else [0.0] * len(z)
            for k, i in enumerate(ids):
                out[i] = [[W.read(z[j]), sc[j]] for j in range(k * n, k * n + n)]
        net.train()
        return out

    net.train()
    for ep in range(1, A.epochs + 1):
        o, total = rng.permutation(len(X)), 0.0
        for s in range(0, len(o) - A.bs + 1, A.bs):
            b = [X[k] for k in o[s : s + A.bs]]
            m = max(len(u) + len(v) for u, v in b)
            x, y = torch.full((len(b), m), end), torch.full((len(b), m), -100)
            for k, (u, v) in enumerate(b):
                x[k, : len(u) + len(v)] = torch.tensor(u + v)
                y[k, len(u) : len(u) + len(v)] = torch.tensor(v)
            for g in opt.param_groups:
                g["lr"] = A.lr * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * it / steps)) + 0.01)
            with torch.autocast("cuda", torch.bfloat16):
                z = net(input_ids=x.to(DEV), attention_mask=(torch.arange(m)[None] < torch.tensor([len(u) + len(v) for u, v in b])[:, None]).long().to(DEV)).logits
            loss = torch.nn.functional.cross_entropy(z[:, :-1].float().flatten(0, 1), y[:, 1:].to(DEV).flatten(), ignore_index=-100, label_smoothing=A.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad], 1.0)
            opt.step()
            total, it = total + float(loss.detach()), it + 1
        r = "| held-out " + str(fmt([q[0][0] for q in write([t for t, _ in ho], 1)], [g for _, g in ho])) if ho else ""
        print("ep", ep, f"loss {total / (len(X) // A.bs):.3f} {time.time() - t0:.0f}s", r, "| val greedy", fmt([q[0][0] for q in write(va["texts"], 1)], va["gloss"]), flush=True)
    v = write(va["texts"], 5, 5, 16)
    print("val beam 5", fmt([q[0][0] for q in v], va["gloss"]), "| own vote", fmt(vote([v]), va["gloss"]), flush=True)
    json.dump({str(i): [q[0][0], None] for i, q in enumerate(v)}, open(d / f"{c}_{A.name}.json", "w"), ensure_ascii=False)
    json.dump({str(i): q for i, q in enumerate(v)}, open(d / f"{c}_{A.name}_nbest.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
