"""Sentences that nobody has signed: a small language model reads the sentences of the training clips and writes new ones of the same kind.

Text only. It starts from the language model that the network itself starts from, so no other source of text comes in. 5 % of the training
sentences are kept out and tell when to stop. A new sentence that equals a training sentence, or one of `--apart` (the sentences of the validation
split), is dropped.
usage: python -m methods.crowd_path_flow.sentences <corpus> <out.json> [--number 16000]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from .language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter


def key(s: str) -> str:
    """two sentences with the same letters are the same sentence"""
    return re.sub(r"[\W_]+", "", s.lower())


def batches(rows: list[list[int]], size: int, pad: int, rng: np.random.Generator, dev):
    order = np.array_split(rng.permutation(len(rows)), max(1, len(rows) // size))
    for ids in order:
        n = max(len(rows[i]) for i in ids)
        x = torch.tensor([rows[i] + [pad] * (n - len(rows[i])) for i in ids], device=dev)
        m = torch.tensor([[1] * len(rows[i]) + [0] * (n - len(rows[i])) for i in ids], device=dev)
        yield x, m


def loss_of(net, x, m) -> torch.Tensor:
    with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda"):
        z = net(input_ids=x, attention_mask=m).logits[:, :-1].float()
    y = x[:, 1:].masked_fill(m[:, 1:] == 0, -100)
    return torch.nn.functional.cross_entropy(z.flatten(0, 1), y.flatten(), ignore_index=-100)


def write(texts: list[str], number: int, apart: list[str], *, epochs: int = 6, batch: int = 64, lr: float = 3e-5, longest: int = 100, top: float = 0.95, seed: int = 0, memory: float = 14, path=DEFAULT_QWEN_PATH, say=print) -> list[str]:
    """trains on `texts` until the kept-out part gets no better, then samples `number` new sentences"""
    torch.manual_seed(seed)
    rng, dev = np.random.default_rng(seed), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Qwen3TokenizerAdapter(path)  # its vocabulary was cut to three languages: ids of the tokenizer <-> rows of the embedding
    to, back = tok.tok_to_emb, {v: k for k, v in tok.tok_to_emb.items()}
    net = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True, dtype=torch.float32).to(dev)
    if dev.type == "cuda":  # the card is shared
        torch.cuda.set_per_process_memory_fraction(min(1.0, memory * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    texts = [t.strip() for t in dict.fromkeys(texts) if t.strip()]
    end = tok.eos_emb_id
    rows = [[end] + [to[i] for i in tok.tokenizer(t, add_special_tokens=False)["input_ids"][:longest] if i in to] + [end] for t in texts]
    out = rng.permutation(len(rows))
    held, rows = [rows[i] for i in out[: max(32, len(rows) // 20)]], [rows[i] for i in out[max(32, len(rows) // 20) :]]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    best, state = float("inf"), None
    for e in range(epochs):
        net.train()
        for x, m in batches(rows, batch, end, rng, dev):
            opt.zero_grad(set_to_none=True)
            loss_of(net, x, m).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(np.mean([loss_of(net, x, m).item() for x, m in batches(held, batch, end, np.random.default_rng(0), dev)]))
        say(f"epoch {e + 1} held-out loss {v:.4f}")
        if v >= best:
            break
        best, state = v, {k: q.detach().cpu().clone() for k, q in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    known, new, asked = {key(t) for t in texts} | {key(t) for t in apart}, {}, 0
    lo, hi = np.quantile([len(t) for t in texts], [0.01, 0.995])
    start = torch.full((128, 1), end, device=dev)
    while len(new) < number and asked < 20 * number:
        with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            y = net.generate(start, attention_mask=torch.ones_like(start), do_sample=True, top_p=top, temperature=1.0, max_new_tokens=longest, pad_token_id=end, eos_token_id=end)
        for q in y[:, 1:].tolist():
            asked += 1
            if end not in q:
                continue
            t = tok.tokenizer.decode([back[i] for i in q[: q.index(end)] if i in back]).strip()
            if t and "\n" not in t and "\ufffd" not in t and lo <= len(t) <= hi and key(t) not in known and key(t) not in new:
                new[key(t)] = t
    say(f"{len(new)} new sentences out of {asked}")
    return list(new.values())[:number]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus")
    p.add_argument("out", type=Path)
    p.add_argument("--number", type=int, default=16000)
    p.add_argument("--apart", type=Path, default=None, help="json list of sentences that must not come out")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    t0 = time.monotonic()
    train = torch.load(f"outputs/chereme_anchor_flow/v20/cache_caget/{a.corpus}/train.pt", map_location="cpu", weights_only=True, mmap=True)["texts"]
    new = write(train, a.number, json.loads(a.apart.read_text()) if a.apart else [], seed=a.seed, say=lambda s: print(s, flush=True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(new, ensure_ascii=False, indent=0))
    print(f"{time.monotonic() - t0:.0f} s")
