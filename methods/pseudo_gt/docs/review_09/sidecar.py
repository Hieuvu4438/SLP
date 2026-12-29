"""Check whether the published training loader actually consumes each reliability field."""

from collections import Counter
import pickle
import numpy as np
import audit_setup  # noqa: F401
from clips import OUT
from hac_relflow import load_holistic_clip

for folder, split in [("ours_v3", "train"), ("ours_v3", "val"), ("signgeofit_v5", "val")]:
    fields = Counter()
    data = []
    for p in sorted((OUT / "poses" / folder / "how2sign" / split).glob("*.pkl")):
        d = pickle.loads(p.read_bytes())
        fields.update(k for k in d if not k.startswith("smplx"))
        x, db, bad, dh, occ = load_holistic_clip("ours_v3", split, p.stem, folder)
        st = d["hand_state"]
        assert x.shape[1] == 133 and np.isfinite(x).all()
        data.append(
            np.column_stack(
                (
                    np.repeat(db, 2),
                    dh.ravel(),
                    bad.ravel(),
                    st.ravel(),
                    d["doubt_hand"].ravel(),
                    np.repeat(occ, 2),
                )
            )
        )
    a = np.vstack(data)
    print(folder, split, dict(fields))
    print(
        "frame count",
        len(a) // 2,
        "body doubt>0 %, face occ>0.25 %",
        100 * (a[:, 0] > 0).mean(),
        100 * (a[:, 5] > 0.25).mean(),
    )
    for s in range(4):
        v = a[a[:, 3] == s]
        if len(v):
            print(
                "state, hand frames, raw doubt median, HAC doubt median, mask fraction",
                s,
                len(v),
                np.median(v[:, 4]),
                np.median(v[:, 1]),
                v[:, 2].mean(),
            )
