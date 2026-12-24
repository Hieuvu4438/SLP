"""Independent back-translation of V23 with released Uni-Sign pose-only models (CSL, How2Sign).

The translators saw real-video 2-D keypoints only. Predictions are projected with the shared FK.
Controls: ground truth, ground truth cut to 80 %, ground truth shrunk to 70 % of its deviation,
V23 with the same cut, and the ground-truth motion of the most similar training sentence.

usage: bt.py <corpus> [arm ...]   with arms, translate only those trained arms and add them to the stored results
"""

import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from common import OUT, load, split
from sklearn.feature_extraction.text import TfidfVectorizer

from slp.evaluation.smplx_fk import SMPLXJoints

UNISIGN = Path("/home/haipd/Sign_Representations/third_party/Uni-Sign")
MT5 = Path.home() / ".cache/huggingface/hub/models--google--mt5-base/snapshots/2eb15465c5dd7f72a8f7984306ad05ebc3dd1e1f"
CKPT = {
    "csl": ("csl_daily_pose_only_slt.pth", "CSL_Daily"),
    "how2sign": ("how2sign_pose_only_slt.pth", "How2Sign"),
}


def coco_map():
    src = Path("scripts/smplx_to_cocowb.py").read_text()
    body = src[src.index("def cocowb_index_map") : src.index("def load_source")]
    ns = {}
    exec(body, ns)
    m = ns["cocowb_index_map"]()
    coco = np.array(sorted(m))
    return coco, np.array([m[i] for i in coco])


@torch.no_grad()
def main(c, only=()):
    torch.cuda.set_per_process_memory_fraction(0.20)
    torch.set_num_threads(3)
    va, tr = split(c), split(c, "train")
    n = len(va.inputs)
    names = [x["name"] for x in va.inputs]
    texts = [x["text"] for x in va.inputs]
    free = load(f"{c}_free")
    vec = TfidfVectorizer(analyzer="char_wb" if c != "csl" else "char", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
    a = vec.fit_transform([x["text"] for x in tr.inputs])
    nearest = np.asarray((vec.transform(texts) @ a.T).argmax(1)).ravel()
    fk = SMPLXJoints(device="cuda")
    coco, smplx = coco_map()

    def project(x):
        j = fk(x)[0].cpu().numpy()
        out = np.zeros((len(x), 133, 3), np.float32)
        out[:, coco, 0], out[:, coco, 1], out[:, coco, 2] = j[:, smplx, 0], -j[:, smplx, 1], 1.0
        return out

    gt = [project(va.targets[i]) for i in range(n)]
    old = np.load(f"outputs/cocowb/{c}_val/gt.npz")
    ref = old[Path(names[0]).name]
    print("projection check", ref.shape, gt[0].shape, float(np.abs(ref - gt[0]).max()) if ref.shape == gt[0].shape else None, flush=True)
    stored = json.loads((OUT / f"{c}_bt.json").read_text()) if only else {}
    if only:
        assert stored["names"] == names
    v23 = [] if only else [project(free[i]) for i in range(n)]
    cut = lambda s: [x[: max(8, round(0.8 * len(x)))] for x in s]

    def shrunk(i):
        x = va.targets[i]
        return project((x.mean(0) + 0.7 * (x - x.mean(0))).astype(np.float32))

    if only:
        arms = {a: [project(z[i]) for i in range(n)] for a in only for z in [load(f"{c}_{a}")]}
    else:
        arms = {
            "gt": gt,
            "v23": v23,
            "nearest": [project(tr.targets[int(k)]) for k in nearest],
            "gt_cut80": cut(gt),
            "gt_shrink70": [shrunk(i) for i in range(n)],
            "v23_cut80": cut(v23),
        }
        madis = Path(f"outputs/cocowb/{c}_val/madis.npz")
        if madis.exists():
            z = np.load(madis)
            if all(Path(m).name in z.files for m in names):
                arms["madis"] = [z[Path(m).name] for m in names]
    root = Path.cwd()
    file, dataset = CKPT[c]
    os.chdir(UNISIGN)
    sys.path.insert(0, str(UNISIGN))
    from models import Uni_Sign
    from pose_preprocessing import load_part_kp

    model = Uni_Sign(args=SimpleNamespace(dataset=dataset, hidden_dim=256, label_smoothing=0.2, rgb_support=False, mt5_path=str(MT5), language=""))
    print(model.load_state_dict(torch.load(root / "third_party/unisign_ckpt" / file, map_location="cpu")["model"], strict=True), flush=True)
    model = model.cuda().eval()
    os.chdir(root)

    def parts(x):
        ix = np.linspace(0, len(x) - 1, min(len(x), 256), dtype=int)
        return load_part_kp([x[i : i + 1, :, :2] for i in ix], [x[i : i + 1, :, 2] for i in ix], force_ok=True)

    result = stored or {"names": names, "refs": texts}
    for arm, seqs in arms.items():
        order = np.argsort([len(s) for s in seqs])
        hyp = [None] * n
        for s in range(0, n, 16):
            ids = order[s : s + 16]
            p = [parts(seqs[i]) for i in ids]
            size = max(len(q["body"]) for q in p)
            src = {k: torch.stack([torch.cat([q[k], q[k][-1:].expand(size - len(q[k]), -1, -1)]) for q in p]).cuda() for k in p[0]}
            ln = torch.tensor([len(q["body"]) for q in p])
            src["attention_mask"] = (torch.arange(size)[None] < ln[:, None]).long().cuda()
            src["src_length_batch"] = ln
            out = model.generate(model.encode(src), max_new_tokens=100, num_beams=4)
            for i, t in zip(ids, model.mt5_tokenizer.batch_decode(out, skip_special_tokens=True)):
                hyp[i] = t
        result[arm] = hyp
        (OUT / f"{c}_bt.json").write_text(json.dumps(result, ensure_ascii=False, indent=0))
        u = [set(re.sub(r"[\s，。？！,.?!]", "", t)) if c == "csl" else set(re.findall(r"[a-z']+", t.lower())) for t in hyp]
        r = [set(re.sub(r"[\s，。？！,.?!]", "", t)) if c == "csl" else set(re.findall(r"[a-z']+", t.lower())) for t in texts]
        print(arm, "unit recall", np.mean([len(x & y) / max(1, len(y)) for x, y in zip(u, r)]).round(4), hyp[:3], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
