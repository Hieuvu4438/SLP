"""Does the network know the resting posture of a clip from its sentence, or has it learned who signs in which training video? (CPU)

The clips that were left out of the training (their sentences are new, but on How2Sign other clips of their videos were trained on) against
validation clips (new videos). Told: DTW error, and how well the mean posture of the clip is hit, compared with the one mean posture of
the training set. usage: seen_video.py <corpus> <run> [clips]
"""

import json
import sys

import kit
import numpy as np
import torch
from common import ROOT, split

from methods.articulator_flow.infer import Generator
from methods.articulator_flow.train import hold_out

torch.set_num_threads(8)
c, run = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
path = f"outputs/caf_improve/ckpt/{c}/{run}.pt"
g, fk = Generator(path, "cpu"), kit.fk_model("cpu")
args = torch.load(path, map_location="cpu", weights_only=True)["args"]
plans, tr, va = json.load(open(f"outputs/caf_improve/plans/{c}.json")), split(c, "train"), split(c)
rng = np.random.default_rng(1)
cache = torch.load(ROOT / f"v20/cache_caget/{c}/train.pt", map_location="cpu", weights_only=True)
names = [x["name"] for x in tr.inputs]
at = {q: i for i, q in enumerate(names)}
left = [at[cache["names"][i]] for i in hold_out(cache["texts"], int(args["watch"]), np.random.default_rng(0))]
del cache
plan_of = lambda i: plans["unseen"].get(tr.inputs[i]["text"]) or [w for w, *_ in plans["train"].get(names[i]) or []]  # noqa: E731
left = [i for i in left if plan_of(i)][:n]
some = sorted(rng.permutation(len(va.inputs))[:n].tolist())
rest = np.setdiff1d(np.arange(len(names)), left)


@torch.no_grad()
def body(x):
    return kit.joints(fk, torch.from_numpy(np.asarray(x, np.float32)))[0].numpy()  # [T,12,3], m


base = np.mean([body(tr.targets[i]).mean(0) for i in rng.permutation(rest)[:1500]], 0)
still = np.mean([np.asarray(tr.targets[i], np.float32).mean(0) for i in rng.permutation(rest)[:3000]], 0)
video = lambda name: name.rsplit("-rgb", 1)[0].rsplit("_", 1)[0]  # noqa: E731
seen = {video(names[i]) for i in rest}
for label, sp, ids, plan in (("left out of training", tr, left, [plan_of(i) for i in left]), ("validation", va, some, [plans["val"][i] for i in some])):
    inputs = [sp.inputs[i] for i in ids]
    real = [np.asarray(sp.targets[i], np.float32) for i in ids]
    x = g(inputs, plan, sure="usual")
    b, h = kit.dtw(fk, x, real)
    q = [np.repeat(still[None], len(y), 0).astype(np.float32) for y in real]
    b0, h0 = kit.dtw(fk, q, real)
    A, B = (np.stack([body(y).mean(0) for y in z]) for z in (x, real))
    err = lambda z: 100 * np.linalg.norm(z - B, axis=-1).mean()  # noqa: E731
    r2 = 1 - ((A - B) ** 2).sum() / ((base - B) ** 2).sum()
    corr = [np.corrcoef(A[:, j, k], B[:, j, k])[0, 1] for j in range(12) for k in range(3)]
    print(f"{label:22s} {len(ids)} clips, {np.mean([video(y['name']) in seen for y in inputs]):.0%} of a trained video | Body {b.mean():.3f} Hand {h.mean():.3f} | still pose {b0.mean():.3f} {h0.mean():.3f} | "
          f"mean posture off by {err(A):.2f} cm, the mean of the training set {err(np.repeat(base[None], len(B), 0)):.2f} cm | R2 {r2:+.3f} correlation {np.nanmean(corr):+.3f} | length {sum(map(len, x)) / sum(map(len, real)):.3f}", flush=True)
