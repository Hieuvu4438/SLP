"""Does a finger correction help more when the next flow steps see it? The stored finger head of AGY (fenv) is used after the last step alone,
or also on every earlier estimate, whose corrected hand shape is what the network is shown next; the latent itself is left alone. (CPU, validation, no training)
usage: finger_in_loop.py <corpus> <Residual model.pt> <head ckpt_final.pt> <out dir> [clips]"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # processor only
import json

import kit
import numpy as np
import torch

sys.path.insert(0, "outputs/slp_research/lab/independent/agy/fpd_flow_v2")
import fpd_v2_infer as infer
from fpd_v2_model import SplitFingerHeadV2, load_frozen_base

from methods.sign_residual_refine.codec import KinemaCheremeCodec, LatentStandardizer
from methods.sign_residual_refine.geometry import KinemaSMPLX
from methods.sign_residual_refine.language import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter, make_proprio_feedback_fn, token_scale_ids
from methods.sign_residual_refine.model import STAGGERED_SCHEDULE_6

torch.set_num_threads(int(os.environ.get("T", 8)))
c, base, ck, out = sys.argv[1:5]
dev = torch.device("cpu")
store = torch.load("outputs/chereme_anchor_flow/v20/caget/chereme_codec_caget.pt", map_location="cpu", weights_only=True)
fk = KinemaSMPLX().eval()
codec = KinemaCheremeCodec(**store["codec_cfg"]).eval()
codec.load_state_dict(store["codec"])
scale = LatentStandardizer(dim=codec.latent_dim).eval()
scale.load_state_dict(store["standardizer"])
tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
net, book, meta = load_frozen_base(base, tok, dev)
s = torch.load(ck, map_location="cpu", weights_only=False)
print({k: (v if not hasattr(v, "keys") else list(v)[:12]) for k, v in s.items()}, flush=True)
head = SplitFingerHeadV2(**s["head_cfg" if "head_cfg" in s else "cfg"]).eval()
head.load_state_dict(s["head"])
feel = make_proprio_feedback_fn(codec, scale, fk)
HANDS = slice(124 - 13 - 6 - 36, 124 - 13 - 6)  # the two hand shapes in what the network is shown: before wrist speed (6) and face (13)
moved = []


def in_loop(text, text_mask, lang, y0, t0, tok_mask, anchor, feel, base):
    """generate_with_h of AGY, but every estimate before the last is shown with its hands corrected"""
    n, w = tok_mask.shape[1], tok_mask.float()[..., None]
    clock = torch.tensor(STAGGERED_SCHEDULE_6)[:, token_scale_ids(n, dev).expand(len(tok_mask), -1)]
    y, body = y0.float() * w, None
    for k in range(6):
        t, u = clock[k], clock[k + 1]
        x1, h = net.estimate_with_h(text, text_mask, lang, y, t, tok_mask, anchor, body, base)
        if k == 5:
            return x1 * w, h * w
        fixed = torch.cat([x1[..., :64], x1[..., 64:] + head(h * w, x1 * w, base[..., 64:], tok_mask)], -1)
        body, better = feel(x1, tok_mask).clone(), feel(fixed, tok_mask)
        moved.append(float((better[..., HANDS] - body[..., HANDS]).abs().mean()))
        body[..., HANDS] = better[..., HANDS]
        y = (y + (u - t)[..., None] * (x1 - y) / (1 - t).clamp_min(1e-4)[..., None]) * w


va = kit.split(c)
ids = sorted(np.random.default_rng(20261231).choice(len(va.inputs), int(sys.argv[5]) if len(sys.argv) > 5 else 600, replace=False).tolist())
args = (head, book, meta, codec, scale, fk, tok, feel, c, "val", dev)
last, plain, _, _, names = infer.generate_with_models(net, *args, indices=ids, batch=30, return_base=True)
print("after the last step only: done", flush=True)
net.generate_with_h = lambda text, mask, lang, tm, start, anchor, feel, base: in_loop(text, mask, lang, start, None, tm, anchor, feel, base)
loop, bare, _, _, _ = infer.generate_with_models(net, *args, indices=ids, batch=30, return_base=True)
for tag, p in dict(residual=plain, last_step=last, in_loop=loop, in_loop_before_last=bare).items():
    os.makedirs(f"{out}/{tag}", exist_ok=True)
    np.savez(f"{out}/{tag}/predictions.npz", **dict(zip(names, p)))
json.dump(ids, open(f"{out}/ids.json", "w"))
print("shown hands moved by", np.mean(moved), "same lengths", all(len(a) == len(b) for a, b in zip(last, loop)), "done", flush=True)
