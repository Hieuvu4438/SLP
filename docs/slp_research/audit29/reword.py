"""Three other wordings of every sentence of a split (GPU, one process; reads sentences only, never glosses or motion).
Qwen3-4B with public weights, run on this machine. usage: reword.py <corpus> <val|train> [batch=48] [first=<n>] [device=cuda]
-> outputs/slp_research/reword/<corpus>_<split>.json {sentence: [wording, wording, wording]}"""
import json
import re
import sys
import time
from pathlib import Path

import kit
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

c, part = sys.argv[1:3]
opt = dict(a.split("=") for a in sys.argv[3:])
LANG = dict(phoenix="German", csl="Chinese", how2sign="English")[c]
DEV = opt.get("device", "cuda")
ASK = (
    "Rewrite the following {0} sentence in {0} in three different ways. Keep exactly the same meaning: add nothing, leave nothing out. Use other words and "
    "another word order wherever you can, and common everyday words. Write only the three sentences, numbered 1. 2. 3., one per line.\n\nSentence: {1}"
)
here = Path("outputs/slp_research/reword")
tok = AutoTokenizer.from_pretrained(here / "llm/Qwen3-4B", padding_side="left")
net = AutoModelForCausalLM.from_pretrained(here / "llm/Qwen3-4B", torch_dtype=torch.bfloat16).to(DEV).eval()


def tidy(s):
    s = re.sub(r"\s+", " ", s).strip().strip('"“”')
    if c == "phoenix":  # the corpus is written in small letters with the punctuation apart
        s = re.sub(r"\s*([.!?])$", r" \1", re.sub(r"[,;:]", "", s.lower()))
        s = re.sub(r"\s+", " ", s)
    return s


texts = list(dict.fromkeys(x["text"] for x in kit.split(c, part).inputs))[: int(opt.get("first", 10**9))]
texts.sort(key=len)
out, t0, size, short = {}, time.time(), int(opt.get("batch", 48)), 0
torch.manual_seed(0)
for k in range(0, len(texts), size):
    b = texts[k:k + size]
    p = [tok.apply_chat_template([dict(role="user", content=ASK.format(LANG, t))], tokenize=False, add_generation_prompt=True, enable_thinking=False) for t in b]
    x = tok(p, return_tensors="pt", padding=True).to(DEV)
    n = int(tok(b, padding=True, return_tensors="pt")["input_ids"].shape[1])
    with torch.no_grad():
        y = net.generate(**x, max_new_tokens=min(4 * n + 60, 700), do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
    for t, s in zip(b, tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
        q = [tidy(m) for m in re.findall(r"^\s*\d\s*[.)、]\s*(.+)$", s, re.M)][:3]
        q = [m for m in q if m and m != t]
        short += len(q) < 3
        out[t] = q
    if k // size % 10 == 0:
        print(f"{k + len(b)}/{len(texts)} sentences, {short} with fewer than three wordings, {time.time() - t0:.0f} s", flush=True)
(here / f"{c}_{part}{'_smoke' if 'first' in opt else ''}.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))
for t in texts[:: max(1, len(texts) // 6)]:
    print(t, "\n   ", "\n    ".join(out[t]))
print("finished")
