"""Select without looking at predictions. Each stratum contributes one example."""

import json
import numpy as np
from prepare import ROOT, load, split
from methods.motion_alignment.sign_binding import render as r
from slp.evaluation.smplx_fk import SMPLXJoints


def choose(ds, g):
    old = json.loads((ROOT.parent / "render_val/manifest.json").read_text())
    exclude = {int(v["idx"]) for k, v in old.items() if k.startswith(ds + "_")}
    rng = np.random.default_rng(1307)
    ids = [i for i in range(len(g)) if i not in exclude]
    return [int(rng.choice(x)) for x in np.array_split(sorted(ids, key=lambda i: len(g[i])), 12)]


if __name__ == "__main__":
    r.out = ROOT / "gallery"
    r.out.mkdir(exist_ok=True)
    fk = SMPLXJoints(device="cuda")
    path = r.out / "manifest.json"
    entries = json.loads(path.read_text()) if path.exists() else {}
    for ds in ("csl", "phoenix", "how2sign"):
        sp = split(ds)
        gt = list(sp.targets)
        pred = load(ds, "pose")
        for k, i in enumerate(choose(ds, gt), 1):
            key = f"{ds}_{k:02}"
            if key in entries:
                continue
            item = sp.inputs[i]
            np.savez(
                r.out / (key + ".npz"),
                gt=gt[i],
                pred=pred[i],
                idx=i,
                name=item["name"],
                text=item["text"],
            )
            entries[key] = r.render(fk, key)
            path.write_text(json.dumps(entries, ensure_ascii=False, indent=2))
