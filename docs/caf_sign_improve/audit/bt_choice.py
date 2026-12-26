"""Can an outside translator tell which sentence a motion says? Multiple choice with the released Uni-Sign model. (GPU)

Uni-Sign (pose only) was trained by others on 2-D keypoints of real videos and knows nothing of our prototypes. For each motion it
gives the likelihood of the right sentence and of up to 7 others: of the same video on How2Sign (same signer and topic), of other
random clips on CSL. More sensitive than BLEU of a free translation.
usage: bt_choice.py <corpus> <output> ... [hard]   hard (CSL): the 7 others are the sentences most like the right one
               names as in parts.outputs; results: outputs/caf_improve/report/bt_choice_<corpus>.npz
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import bt
import numpy as np
import torch
from kit import split
from parts import outputs

from slp.evaluation.smplx_fk import SMPLXJoints

SIZE = 8


@torch.no_grad()
def main(c, *names):
    hard, names = "hard" in names, [n for n in names if n != "hard"]
    torch.cuda.set_per_process_memory_fraction(0.25)
    torch.set_num_threads(4)
    va, root = split(c), Path.cwd()
    info = [va.inputs[i] for i in range(len(va.inputs))]
    rng, by, sets = np.random.default_rng(0), {}, []
    for i in rng.permutation(len(info)).tolist():
        by.setdefault(info[i]["name"].split("/")[-1][:11] if c == "how2sign" else 0, []).append(i)
    for g in by.values():
        while g:
            now, rest, seen = [], [], set()
            for i in g:  # no sentence twice
                (now if len(now) < SIZE and info[i]["text"] not in seen else rest).append(i)
                seen |= {info[now[-1]]["text"]} if now else set()
            if len(now) >= 4:
                sets.append(now)
            g = rest if len(now) >= 4 else []
    if hard:  # every clip once, with the sentences that share most characters with its own
        from sklearn.feature_extraction.text import TfidfVectorizer

        text = [q["text"].strip() for q in info]
        first = {t: i for i, t in reversed(list(enumerate(text)))}
        u = list(first)
        v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True).fit_transform(u)
        near = (v @ v.T).toarray()
        np.fill_diagonal(near, -1)
        at = {t: k for k, t in enumerate(u)}
        sets = [[i, *(first[u[k]] for k in np.argsort(-near[at[text[i]]])[: SIZE - 1])] for i in range(len(info))]
    fk, (coco, smplx) = SMPLXJoints(device="cuda"), bt.coco_map()

    def project(x):
        j = fk(np.asarray(x, np.float32))[0].cpu().numpy()
        out = np.zeros((len(x), 133, 3), np.float32)
        out[:, coco, 0], out[:, coco, 1], out[:, coco, 2] = j[:, smplx, 0], -j[:, smplx, 1], 1.0
        return out

    file, dataset = bt.CKPT[c]
    os.chdir(bt.UNISIGN)
    sys.path.insert(0, str(bt.UNISIGN))
    from models import Uni_Sign
    from pose_preprocessing import load_part_kp

    model = Uni_Sign(args=SimpleNamespace(dataset=dataset, hidden_dim=256, label_smoothing=0.2, rgb_support=False, mt5_path=str(bt.MT5), language=""))
    model.load_state_dict(torch.load(root / "third_party/unisign_ckpt" / file, map_location="cpu")["model"], strict=True)
    model = model.cuda().eval()
    os.chdir(root)
    net, tok = model.mt5_model, model.mt5_tokenizer

    def parts(x):
        k = np.linspace(0, len(x) - 1, min(len(x), 256), dtype=int)
        return load_part_kp([x[i : i + 1, :, :2] for i in k], [x[i : i + 1, :, 2] for i in k], force_ok=True)

    def encoded(x):
        p = [parts(project(q)) for q in x]
        n = max(len(q["body"]) for q in p)
        src = {k: torch.stack([torch.cat([q[k], q[k][-1:].expand(n - len(q[k]), -1, -1)]) for q in p]).cuda() for k in p[0]}
        ln = torch.tensor([len(q["body"]) for q in p])
        src["attention_mask"], src["src_length_batch"] = (torch.arange(n)[None] < ln[:, None]).long().cuda(), ln
        e = model.encode(src)
        return net.encoder(inputs_embeds=e["inputs_embeds"], attention_mask=e["attention_mask"]).last_hidden_state, e["attention_mask"]

    def score(h, m, sentences):
        """[motions, sentences] mean log-likelihood of a token"""
        y = tok(sentences, return_tensors="pt", padding=True, truncation=True, max_length=100)["input_ids"].cuda()
        w, P = y != tok.pad_token_id, np.zeros((len(h), len(y)))
        for r in range(len(h)):
            o = net(encoder_outputs=(h[r : r + 1].expand(len(y), -1, -1),), attention_mask=m[r : r + 1].expand(len(y), -1), labels=y.masked_fill(~w, -100))
            P[r] = ((o.logits.float().log_softmax(-1).gather(-1, y[..., None])[..., 0] * w).sum(1) / w.sum(1)).cpu().numpy()
        return P

    def likely(z, one, text):
        """how likely every sentence is for motions of other sentences: the mean over 16 of them"""
        pick = np.random.default_rng(1).choice(one, 17, replace=False).tolist()
        h, m = encoded([z[i] for i in pick])
        P = np.concatenate([score(h, m, [text[i] for i in one[s : s + 64]]) for s in range(0, len(one), 64)], 1)
        return {text[i]: float(np.mean([P[r, k] for r, j in enumerate(pick) if j != i][:16])) for k, i in enumerate(one)}

    f = root / f"outputs/caf_improve/report/bt_choice_{c}{'_hard' if hard else ''}.npz"
    kept = dict(np.load(f)) if f.exists() else {}
    size = np.array([1 if hard else len(g) for g in sets])
    chance = np.repeat([np.mean(1 / np.arange(1, len(g) + 1)) for g in sets], size)
    print(f"{c}: {len(sets)} groups of 4 to {SIZE}, {size.sum()} clips, MRR by chance {chance.mean():.3f}", flush=True)
    for name in names:
        if name not in kept:
            z, out = outputs(c, name, va), []
            lost = [i for i in range(len(info)) if i not in z]
            if lost:  # MaDiS lacks 5 clips of How2Sign: another output stands in for them, which is a guess
                print(f"  {name}: {len(lost)} clips are missing", flush=True)
                z |= {i: z[k] for i, k in zip(lost, np.random.default_rng(2).choice(sorted(z), len(lost)).tolist())}
            if hard:
                usual = likely(z, list(first.values()), text)
            for g in sets:
                P = score(*encoded([z[i] for i in (g[:1] if hard else g)]), [info[i]["text"] for i in g])
                P = P - (np.array([usual[text[i]] for i in g]) if hard else P.mean(0))  # a sentence that is likely for every motion says nothing
                out += ((P > np.diag(P)[:, None]).sum(1) + 1).tolist()
            kept[name] = np.array(out)
            np.savez(f, **kept)
        r = 1 / kept[name]
        ref = 1 / kept[names[1]] if len(names) > 1 and names[1] in kept else r
        k = np.random.default_rng(0).integers(0, len(size), (2000, len(size)))
        at = np.r_[0, np.cumsum(size)]
        s = np.array([[(v[a:b]).sum() for a, b in zip(at, at[1:])] for v in (r, ref)])
        d = (s[0][k].sum(1) - s[1][k].sum(1)) / size[k].sum(1)
        print(f"  {name:34s} MRR {r.mean():.3f}  first {100 * (r == 1).mean():.1f} %  | minus {names[min(1, len(names) - 1)]}: {(r - ref).mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
