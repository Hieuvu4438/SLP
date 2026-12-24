"""How2Sign: frames of the content words in the training clips, by forced alignment with one of the two word readers. (GPU)

The other reader (wordjudge, trained on other videos) stays unseen by the alignment and by everything trained on it.
Writes cache/how2sign_words.pt: one list of (word, first frame, end) per training clip.
"""

import numpy as np
import torch
from h2s_words import words
from kit import DEV, ROOT, pack
from recog import Reader, collate

from methods.plan_render_refine.signs import sign_windows


@torch.no_grad()
def main():
    d, st = pack("how2sign"), torch.load(ROOT / "cache/how2sign_wordreader.pt", weights_only=False, map_location=DEV)
    net = Reader(81, len(st["vocab"]), st["width"]).to(DEV).eval()
    net.load_state_dict(st["state"])
    ft, ix = torch.load(ROOT / "cache/how2sign_reader_feats.pt"), {w: k for k, w in enumerate(st["vocab"])}
    lab = [[w for w in words(t) if w in ix] for t in d["texts"]]
    out, conf, order = [[] for _ in lab], [], np.argsort([len(f) for f in ft])
    for s in range(0, len(order), 64):
        ids = order[s : s + 64]
        lp, n = net(*collate([ft[i] for i in ids]))
        for i, p, k in zip(ids, lp.float().cpu().numpy(), n.tolist()):
            q = [ix[w] for w in lab[i]]
            w = sign_windows(p[:k], q, len(ft[i])) if q and k > len(q) else None
            if w:
                out[i] = [(g, a, b) for g, (a, b) in zip(lab[i], w) if b - a >= 4]
                conf += [float(np.exp(p[a // 4 : max(a // 4 + 1, (b + 3) // 4), j].max())) for j, (a, b) in zip(q, w)]
    size, conf = np.array([b - a for w in out for _, a, b in w]), np.array(conf)
    print("clips", len(out), "aligned", sum(map(bool, out)), "words", sum(map(len, out)), "of", sum(map(len, lab)))
    print("frames per word", np.percentile(size, [5, 25, 50, 75, 95]), "| best posterior inside the window", np.percentile(conf, [5, 25, 50, 75, 95]).round(4), "above .1: %.3f, above .5: %.3f" % ((conf > 0.1).mean(), (conf > 0.5).mean()))
    torch.save(out, ROOT / "cache/how2sign_words.pt")


if __name__ == "__main__":
    main()
