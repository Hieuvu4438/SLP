"""Only toggle use_nonpen on exactly the H2S v5 inputs. Stored v5 is the on condition."""

from how2sign import (
    names,
    how2sign_signer,
    BAD,
    OUT,
    fk,
    proximity,
    body,
    SMPLX,
    extract_detailed_tracks,
    np,
    pickle,
)
import signgeofit as sf
from intersection import strict, run_smplx_verts
from audit_ticket4 import summarize_tracks
from collections import defaultdict

fm = sf.FastSMPLXFaceN(n_expr=10, device="cpu")
arms = sf.Arms("cpu")
means = [x.numpy().reshape(45) for x in (fk.layer.left_hand_mean, fk.layer.right_hand_mean)]
rows, pen = defaultdict(list), defaultdict(list)
clips = [c for c in names() if c["name"] != BAD and how2sign_signer(c["name"]) in (1, 2, 3)]
o = OUT / "observations/how2sign/val"
for i, c in enumerate(clips):
    nm = c["name"]
    gold = pickle.loads((OUT / "poses/signgeofit_v5/how2sign/val" / f"{nm}.pkl").read_bytes())

    def build(on):
        return sf.build_clip_v5(
            arms,
            fk,
            fm,
            c,
            o,
            "kinv2_no_phys_w",
            "hands1",
            *means,
            24.0,
            released=pickle.loads(c["fit"].read_bytes()),
            use_nonpen=on,
            mode="canonical",
        )[0]

    if i in [0, 40, 80]:
        print(
            "on rebuild max delta body",
            nm,
            abs(build(True)["smplx_body_pose"] - gold["smplx_body_pose"]).max(),
        )
    for label, d in [("off", build(False)), ("on", gold)]:
        assert np.array_equal(d["hand_state"], gold["hand_state"])
        J = body(fk, d)[0][:, SMPLX].astype(float)
        rows[label].extend(extract_detailed_tracks(nm, J, np.arange(len(J)))[0])
        V = run_smplx_verts(
            fk,
            *[
                np.asarray(d["smplx_" + k][::4], np.float32)
                for k in (
                    "root_pose",
                    "body_pose",
                    "lhand_pose",
                    "rhand_pose",
                    "jaw_pose",
                    "expr",
                    "shape",
                )
            ],
        )
        pen[label].append(np.column_stack((proximity(d), strict(V))))
    if (i + 1) % 20 == 0:
        print("completed", i + 1)
for k in rows:
    stat = summarize_tracks(rows[k])
    p = np.vstack(pen[k])
    print(
        k,
        stat["n_tracks"],
        stat["depth"]["expl"],
        stat["err3d"],
        "head/chest/L-R/R-L/strict",
        len(p),
        p.sum(0),
        100 * p.mean(0),
    )
a, b = map(lambda k: np.vstack(pen[k]), ["off", "on"])
print("off->on novel flags", (~a & b).sum(0), "removed", (a & ~b).sum(0))

vids = sorted({c["signer"] for c in clips})
counts = np.zeros((len(vids), 3))
for c, x, y in zip(clips, pen["off"], pen["on"]):
    counts[vids.index(c["signer"])] += [x[:, -1].sum(), y[:, -1].sum(), len(x)]
weights = np.random.default_rng(209).multinomial(len(vids), np.ones(len(vids)) / len(vids), 10000)
x, y, n = (weights @ counts).T
print("strict on-off CI pp", np.percentile(100 * (y - x) / n, [2.5, 97.5]))
