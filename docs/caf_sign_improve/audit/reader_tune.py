"""One outside reader for three corpora: the released Uni-Sign translator, tuned on key points projected from our SMPL-X clips. (GPU)

The released weights were trained on detections of real videos and read only about half of what a clip says once its key points come
from a body model (How2Sign: 6.4 instead of about 15 BLEU-4). LaCRoS (2612.15280) tunes the same model on projected key points. Here:
train split only, a fixed schedule, nothing chosen on validation. PHOENIX has no released weights and starts from the How2Sign ones.

usage: reader_tune.py train <corpus> [epochs=N] [batch=16] [limit=N]
       reader_tune.py read <corpus> <name>[=<system of parts.outputs>] ...     translations join outputs/slp_redesign/bt/<corpus>_tuned.json
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from bt import MT5, UNISIGN, coco_map
from kit import ROOT, split

from slp.evaluation.smplx_fk import SMPLXJoints

DEV = "cuda" if torch.cuda.is_available() else "cpu"
START = {"csl": "csl_daily_pose_only_slt.pth", "how2sign": "how2sign_pose_only_slt.pth", "phoenix": "how2sign_pose_only_slt.pth"}
SET = {"csl": ("CSL_Daily", ""), "how2sign": ("How2Sign", ""), "phoenix": ("Phoenix", "German")}
EPOCHS = {"csl": 5, "how2sign": 5, "phoenix": 15}
PARTS = {"body": [0, *range(3, 11)], "left": [*range(91, 112)], "right": [*range(112, 133)], "face_all": [*range(23, 40, 2), *range(83, 91), 53]}
KEEP = Path("outputs/caf_diag15/reader_tuned")


def parts(k):
    """[T,133,3] key points with scores -> the four inputs of Uni-Sign; equal to its load_part_kp (checked in `same`)"""
    out, scale = {}, 0.0
    for p, ix in PARTS.items():
        xy, s = k[:, ix, :2].astype(np.float64), k[:, ix, 2:]
        if p == "body":
            seen = xy[s[..., 0] > 0.3]
            lo, hi = seen.min(0), seen.max(0)
            scale = (hi - lo).max()
            xy = 2 * ((xy - (lo + hi - scale) / 2) / scale - 0.5)
        else:
            xy = (xy - xy[:, [0 if p != "face_all" else -1]]) / scale
        z = np.clip(np.concatenate([xy, s], -1), -1, 1)
        out[p] = np.where(s <= 0.3, 0, z).astype(np.float32)
    return out


def same(k):
    from pose_preprocessing import load_part_kp

    a, b = parts(k), load_part_kp([x[None, :, :2] for x in k], [x[None, :, 2] for x in k], force_ok=True)
    return max(float(np.abs(a[p] - b[p].numpy()).max()) for p in a)


class Clips:
    def __init__(self):
        self.fk, (self.coco, self.smplx) = SMPLXJoints(device=DEV), coco_map()

    def points(self, x):
        x = np.asarray(x, np.float32)
        x = x[np.linspace(0, len(x) - 1, min(len(x), 256), dtype=int)]
        j = self.fk(x)[0].cpu().numpy()
        k = np.zeros((len(x), 133, 3), np.float32)
        k[:, self.coco, 0], k[:, self.coco, 1], k[:, self.coco, 2] = j[:, self.smplx, 0], -j[:, self.smplx, 1], 1.0
        return k

    def __call__(self, x):
        return parts(self.points(x))


def batch(q):
    size = max(len(a["body"]) for a in q)
    src = {p: torch.stack([torch.cat([torch.from_numpy(a[p]), torch.from_numpy(a[p][-1:]).expand(size - len(a[p]), -1, -1)]) for a in q]).to(DEV) for p in PARTS}
    n = torch.tensor([len(a["body"]) for a in q])
    src["attention_mask"], src["src_length_batch"] = (torch.arange(size)[None] < n[:, None]).long().to(DEV), n
    return src


def network(c, file):
    home = Path.cwd()
    os.chdir(UNISIGN)
    sys.path.insert(0, str(UNISIGN))
    from models import Uni_Sign

    name, language = SET[c]
    m = Uni_Sign(args=SimpleNamespace(dataset=name, hidden_dim=256, label_smoothing=0.2, rgb_support=False, mt5_path=str(MT5), language=language))
    os.chdir(home)
    w = torch.load(file, map_location="cpu")
    print(m.load_state_dict(w.get("model", w), strict=True), m.lang, flush=True)
    return m.to(DEV)


def train(c, *opts):
    o = dict(a.split("=") for a in opts)
    epochs, size, limit = int(o.get("epochs", EPOCHS[c])), int(o.get("batch", 16)), int(o.get("limit", 0))
    torch.manual_seed(0)
    torch.set_num_threads(4)
    sp, clips, rng, t0 = split(c, "train"), Clips(), np.random.default_rng(0), time.time()
    texts = [x["text"] for x in sp.inputs][: limit or None]
    m = network(c, Path("third_party/unisign_ckpt") / START[c])
    print("largest difference to the original preprocessing", max(same(clips.points(sp.targets[i])) for i in range(5)), flush=True)
    data = [clips(sp.targets[i]) for i in range(len(texts))]
    n = np.array([len(a["body"]) for a in data])
    print(f"{c}: {len(data)} training clips, {n.sum() / 1e6:.2f} M frames ({time.time() - t0:.0f} s)", flush=True)
    steps = epochs * math.ceil(len(data) / size)
    groups = [dict(params=[p for k, p in m.named_parameters() if ("mt5" in k) == b and p.requires_grad], top=lr) for b, lr in ((True, 5e-5), (False, 1e-4))]
    opt = torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-2, betas=(0.9, 0.98))
    m.train()
    k, run = 0, []
    for e in range(epochs):
        order = np.argsort(n + rng.uniform(-24, 24, len(n)), kind="stable")  # clips of like length together
        lots = [order[i : i + size] for i in range(0, len(order), size)]
        for j in rng.permutation(len(lots)):
            for g in opt.param_groups:
                g["lr"] = g["top"] * min(1.0, (k + 1) / max(1, min(300, steps // 10))) * 0.5 * (1 + math.cos(math.pi * k / steps))
            with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
                loss = m(batch([data[i] for i in lots[j]]), dict(gt_sentence=[texts[i] for i in lots[j]]))["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            run.append(loss.item())
            k += 1
            if k % 200 == 0 or k == steps:
                print(f"step {k}/{steps} epoch {e} loss {np.mean(run[-200:]):.3f} ({time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2**30 if DEV == 'cuda' else 0:.0f} GB)", flush=True)
    KEEP.mkdir(parents=True, exist_ok=True)
    once, w = {}, {}
    for a, b in m.state_dict().items():  # tables that share memory are kept once
        w[a] = once.setdefault((b.data_ptr(), b.shape), b.half() if b.is_floating_point() else b.clone())
    torch.save({"model": w}, KEEP / f"{c}{'_try' if limit else ''}.pt")


@torch.no_grad()
def read(c, *names):
    from parts import outputs

    names, first = [a for a in names if a != "try"], "try" in names
    sp, clips, f = split(c), Clips(), ROOT / "bt" / f"{c}_tuned.json"
    n = len(sp.inputs)
    d = json.loads(f.read_text()) if f.exists() else dict(names=[x["name"] for x in sp.inputs], refs=[x["text"] for x in sp.inputs])
    m = network(c, KEEP / f"{c}{'_try' if first else ''}.pt").float().eval()
    for a in names:
        key, _, src = a.partition("=")
        if key in d:
            continue
        z = outputs(c, src or f"caf:{key}", sp)
        have = sorted(z)
        if len(have) < n:
            print(f"{key}: {n - len(have)} clips are missing in its output and count as an empty translation", flush=True)
        assert len(have) > 0.99 * n, key
        order, hyp = [have[k] for k in np.argsort([len(z[i]) for i in have])], [""] * n
        for s in range(0, len(order), 16):
            ids = order[s : s + 16]
            out = m.generate(m.encode(batch([clips(z[i]) for i in ids])), max_new_tokens=100, num_beams=4)
            for i, t in zip(ids, m.mt5_tokenizer.batch_decode(out, skip_special_tokens=True)):
                hyp[i] = t
        d[key] = hyp
        if not first:
            f.write_text(json.dumps(d, ensure_ascii=False, indent=0))
        print(key, hyp[:3], flush=True)


if __name__ == "__main__":
    {"train": train, "read": read}[sys.argv[1]](*sys.argv[2:])
