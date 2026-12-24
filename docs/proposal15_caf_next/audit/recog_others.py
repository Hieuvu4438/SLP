"""Same frozen reader on other systems in this repo, real-motion references and V23 seeds. (GPU)"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from common import OUT, load, split
from recog import Reader, batched, decode, rates
from sklearn.feature_extraction.text import TfidfVectorizer

from methods.chereme_anchor_flow.geometry import KinemaSMPLX

SYSTEMS = {
    "csl": {"BiDiFlow stage 4 (motion_alignment)": "outputs/motion_alignment/bind/csl/base_600_0/val_predictions.npz"},
    "phoenix": {"JEPA-RAE full dev": "outputs/multimask_jepa_rae_phoenix_full_seed17/soke_cli_dev_full_c4_best/predictions_25fps.npz",
                "BiDiFlow stage 4 (motion_alignment)": "outputs/motion_alignment/bind/phoenix/base_600_0/val_predictions.npz"},
}


def main(c):
    torch.cuda.set_per_process_memory_fraction(0.12)
    tr, va = split(c, "train"), split(c)
    d = torch.load(OUT / f"{c}_reader.pt", weights_only=False)
    ix = {g: k for k, g in enumerate(d["vocab"])}
    net = Reader(81, len(ix)).cuda()
    net.load_state_dict(d["state"])
    fk = KinemaSMPLX().cuda().eval()
    freq = {}
    for x in tr.inputs:
        for g in x["gloss"].split():
            freq[ix[g]] = freq.get(ix[g], 0) + 1
    res = {}

    def run(tag, seqs, ids):
        r = rates(decode(net, batched(fk, seqs)), [[ix.get(g, -1) for g in va.inputs[i]["gloss"].split()] for i in ids], freq)
        res[tag] = dict(n=len(ids), **{k: float(v) for k, v in r.items()})
        print(f"{tag:42s} n={len(ids):5d} recall {r['recall']:.1f} WER {r['wer']:.1f} length {r['len_ratio']:.2f}", flush=True)

    ids = list(range(len(va.inputs)))
    vec = TfidfVectorizer(analyzer="char" if c == "csl" else "char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
    a = vec.fit_transform([x["text"] for x in tr.inputs])
    near = np.asarray((vec.transform([x["text"] for x in va.inputs]) @ a.T).argmax(1)).ravel()
    run("GT", [va.targets[i] for i in ids], ids)
    run("nearest training sentence, real motion", [tr.targets[int(k)] for k in near], ids)
    free = load(f"{c}_free")
    run("CAF-Sign V23", [free[i] for i in ids], ids)
    name = {Path(x["name"]).name: i for i, x in enumerate(va.inputs)}
    for tag, f in SYSTEMS[c].items():
        if Path(f).exists():
            z = np.load(f)
            m = [(name[q], k) for k in z.files if (q := Path(k.replace("__", "/")).name) in name]
            run(tag, [z[k] for _, k in m], [i for i, _ in m])
        else:
            print("missing", f)
    f = Path("outputs/madis_samples/csl_val500_t08/s0")
    if c == "csl" and f.exists():
        m = {}
        for p in f.glob("*.pkl"):
            q = pickle.load(p.open("rb"))
            if isinstance(q, dict) and p.stem in name:
                x = next((np.asarray(v) for v in q.values() if getattr(v, "ndim", 0) == 2 and v.shape[1] == 133), None)
                if x is not None:
                    m[name[p.stem]] = x
        if m:
            run("MaDiS local sample, val500", list(m.values()), list(m))
            run("  V23 on the same clips", [free[i] for i in m], list(m))
    for k in range(3):
        p = load(f"{c}_draw{k}")
        run(f"V23 seed {k}, 150 clips", list(p.values()), list(p))
    (OUT / f"{c}_reader_others.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
