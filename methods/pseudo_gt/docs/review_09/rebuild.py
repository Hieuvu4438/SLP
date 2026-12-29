from pathlib import Path
import sys

from audit_setup import fk
import torch
import numpy as np
import pickle
from clips import OUT, corpus


import tempfile
import os
import signgeofit as sf
import reproduce_baselines as rp
from build import FPS
from kin_fuse_v2 import KinFuseV2, extract_nlf_ub, predict_clip, smooth_nlf
import json


def check(d, path):
    if not path.exists():
        print("missing", path.name)
        return
    gold = pickle.loads(path.read_bytes())
    keys = sorted(k for k in gold if k.startswith("smplx_"))
    assert all(d[k].shape == gold[k].shape for k in keys)
    largest = max(float(abs(d[k] - gold[k]).max()) for k in keys)
    print(path.parents[2].name, path.stem, "fields", len(keys), "max absolute diff", largest)
    assert np.isfinite(largest)


with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    (t / "observations").symlink_to(OUT / "observations")
    rp.OUT = t
    rp.torch.set_num_threads(2)
    (t / "names").write_text("Ablehnen\nArzt\n")
    os.environ["NAMES"] = str(t / "names")
    for method in ["soke", "signspark", "blanc", "m3t", "keepsign"]:
        variants = [(False, "hands3"), (True, "hands3" if method == "keepsign" else "hands1")]
        if method == "m3t":
            # Cache check: only the single-crop M3T run matches even on clean videos.
            variants.append((False, "hands1"))
        for blur, h in variants:
            name = method + "_repro"
            if blur:
                h += "_blur"
            tag = name + ("_blur" if blur else "")
            sys.argv = [
                "audit",
                "sgnify",
                "val",
                name,
                "--hands",
                h,
                "--out-name",
                tag,
                "--overwrite",
            ]
            rp.main()
            for nm in ["Ablehnen", "Arzt"]:
                sub = Path("poses") / tag / "sgnify/val" / f"{nm}.pkl"
                check(pickle.loads((t / sub).read_bytes()), OUT / sub)
    del os.environ["NAMES"]
model = "kinv2_no_phys_w"
m = OUT / "models" / model
info = json.loads((m / "info.json").read_text())
net = KinFuseV2(
    d=info["d"],
    n=info["layers"],
    **{k: info[k] for k in ("use_nlf", "use_param", "use_geom", "use_hands2d", "zero_mean_res")},
).eval()
net.load_state_dict(torch.load(m / "model.pt", map_location="cpu", weights_only=True))
fm = sf.FastSMPLXFaceN(n_expr=10, device="cpu")
body = sf.Arms("cpu")
means = [x.numpy().reshape(45) for x in (fk.layer.left_hand_mean, fk.layer.right_hand_mean)]
for source, nm, tags in [
    ("sgnify", "Arzt", ["signgeofit_v5_world", "signgeofit_v5_canon", "signgeofit_v5_blur"]),
    ("how2sign", "-f1_kdl050s_13-1-rgb_front", ["signgeofit_v5"]),
    ("csl", "S002439_P0000_T00", ["signgeofit_v5_csl"]),
]:
    c = next(c for c in corpus(source, "val") if c["name"] == nm)
    o = OUT / "observations" / source / "val"
    k = np.load(o / "points" / f"{nm}.npz")
    zb = np.load(o / "body" / f"{nm}.npz")
    a, b, e = extract_nlf_ub(zb, len(k["points"]))
    x, s = predict_clip(
        net,
        k["points"],
        k["conf"].astype(float),
        smooth_nlf(a, 7),
        smooth_nlf(b, 7),
        e,
        use_geom=True,
        fps=FPS[source],
        device="cpu",
    )
    stored = np.load(o / model / f"{nm}.npz")
    print("KinFuse CPU vs stored points max diff m", source, abs(x - stored["points"]).max())
    for tag in tags:
        h = "hands3" if source == "sgnify" else "hands1"
        if tag.endswith("blur"):
            h += "_blur"
        mode = "world" if tag.endswith(("world", "blur")) else "canonical"
        rel = pickle.loads(c["fit"].read_bytes()) if c["fit"].is_file() else None
        d = sf.build_clip_v5(
            body, fk, fm, c, o, model, h, *means, FPS[source], released=rel, mode=mode
        )[0]
        check(d, OUT / "poses" / tag / source / "val" / f"{nm}.pkl")
