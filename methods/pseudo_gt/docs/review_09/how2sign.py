from audit_setup import fk
import numpy as np
import pickle
from clips import OUT, how2sign_signer


from collections import Counter
from against_two_cameras import names, reference, SMPLX, lay
from audit_ticket4 import extract_detailed_tracks
from audit_v6_full_benchmark import BAD
from eval_sgnify_official_mesh import load_eval_meta, run_smplx_verts, EVAL_DATA
from place_in_image import body
from hands_two_cameras import compare, TIPS

meta = load_eval_meta()
vt = np.load(EVAL_DATA / "SMPLX_NEUTRAL.npz", allow_pickle=True)["v_template"]
torso = meta["ub_nh"]
torso = torso[(abs(vt[torso, 0]) < 0.19) & ~np.isin(torso, np.r_[meta["lh"], meta["rh"]])]


def proximity(d):
    V = run_smplx_verts(
        fk,
        *[
            np.asarray(d["smplx_" + key][::4], np.float32)
            for key in (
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
    if np.median(V[:, 9120, 1] - V[:, torso, 1].mean(1)) < 0:
        V *= np.float32([1, -1, -1])
    H = V[:, np.setdiff1d(meta["ub"], meta["ub_nh"])].mean(1, keepdims=True)
    L, R = [V[:, meta[s][::8]] for s in ["lh", "rh"]]
    head = (
        np.minimum(
            *[np.linalg.norm((h - H) / [0.072, 0.095, 0.088], axis=-1).min(1) for h in (L, R)]
        )
        < 0.92
    )
    tc = V[:, torso]
    xmin, xmax = np.percentile(tc[..., 0], [8, 92], axis=1)
    ymin, ymax = np.percentile(tc[..., 1], [5, 95], axis=1)
    zmin, zmax = np.percentile(tc[..., 2], [5, 95], axis=1)
    chest = np.zeros(len(V), bool)
    for h in [L, R]:
        x, y, z = h.transpose(2, 1, 0)
        chest |= (
            (x > xmin)
            & (x < xmax)
            & (y > ymin)
            & (y < ymax)
            & (z > zmin + 0.025)
            & (z < zmax - 0.025)
        ).mean(0) > 0.08
    dist = np.linalg.norm(L[:, :, None] - R[:, None, :], axis=-1)
    hh = (dist.min(2) < 0.012).mean(1) > 0.15
    rev = (dist.min(1) < 0.012).mean(1) > 0.15
    return np.column_stack((head, chest, hh, rev))


if __name__ == "__main__":
    clips = [c for c in names() if c["name"] != BAD and how2sign_signer(c["name"]) in (1, 2, 3)]
    vids = sorted({c["signer"] for c in clips})
    print(
        "clips, source videos, first 30 / all signer counts",
        len(clips),
        len(vids),
        *[Counter(how2sign_signer(c["name"]) for c in cc) for cc in (clips[:30], clips)],
    )
    tags = [
        "NSA",
        "signspark_repro",
        "blanc_repro",
        "m3t_repro",
        "keepsign_repro",
        "ours_v4",
        "signgeofit_v5",
    ]
    bank = {}
    for tag in tags:
        pen = []
        counts = Counter()
        contact = [[], []]
        lengths = []
        clipped = []
        gaps = []
        missing = []
        # sums per source for cluster bootstrap
        B = np.zeros((len(vids), 2, 2, 6))
        for c in clips:
            nm = c["name"]
            v = vids.index(c["signer"])
            path = c["fit"] if tag == "NSA" else OUT / "poses" / tag / "how2sign/val" / f"{nm}.pkl"
            d = pickle.loads(path.read_bytes())
            J, L, R = body(fk, d)
            X = J[:, SMPLX].astype(float)
            f, Y, ok = reference(nm)
            idx = f < len(X)
            f, Y, ok = f[idx], Y[idx], ok[idx]
            lengths.append(len(X))
            gaps.append(np.sum(np.diff(f) > 1))
            if "hand_state" in d:
                missing.append(d["hand_state"] == 0)
            if len(f) >= 30 and ok.mean() >= 0.3:
                A = lay(X[f], Y, ok.astype(float))
                for i, j, th, g in [(4, 6, 18, 0), (5, 6, 18, 0), (4, 5, 15, 1)]:
                    dr = np.linalg.norm(Y[:, i] - Y[:, j], axis=-1) * 100
                    dp = np.linalg.norm(A[:, i] - A[:, j], axis=-1) * 100
                    m = ok[:, i] & ok[:, j] & (dr < th)
                    if m.any():
                        contact[g].extend(abs(dp[m] - dr[m]))
                        counts["pair_tracks" + str(g)] += 1
                counts["jitter_clips"] += int((ok[:, [0, 1, 4, 5]].all(1)).sum() > 24)
            for protocol, anchors in enumerate([None, [0, 1, 2, 3, 6]]):
                rows, _ = extract_detailed_tracks(nm, X, np.arange(len(X)), align_idx=anchors)
                w = [r for r in rows if r["part"] == "wrist"]
                if protocol == 0:
                    counts["wclips"] += bool(w)
                    counts["wtracks"] += len(w)
                for r in w:
                    a, b = r["ref"], r["pred"]
                    x, y = a[:, 2] - a[:, 2].mean(), b[:, 2] - b[:, 2].mean()
                    B[v, protocol, int(r["side"] == "right_far")] += [
                        x @ x,
                        y @ y,
                        (x - y) @ (x - y),
                        100 * np.linalg.norm(a - b, axis=1).sum(),
                        len(x),
                        1,
                    ]
            for side, _, _, mask in compare(nm, np.stack((L, R), axis=1), np.arange(len(X))):
                counts[f"hand{side}_clips"] += 1
                counts[f"hand{side}_frames"] += len(mask)
                counts[f"hand{side}_tips"] += int(mask[:, TIPS].sum())
            pen.append(proximity(d))
        bank[tag] = B
        print(tag, "total frames", sum(lengths), "gaps", sum(gaps), dict(counts))
        print("contact N, median cm", [(len(z), round(float(np.median(z)), 3)) for z in contact])
        for count in [30, 84]:
            z = np.concatenate(pen[:count])
            print("head, chest, L->R, R->L", count, len(z), z.sum(0), np.round(100 * z.mean(0), 3))
        if missing:
            print("state0", np.vstack(missing).mean(0))
        for pr in range(2):

            def score(q):
                x, y, err, D, n, _ = q
                return [1 - err / x, D / n, np.sqrt(y / x), n]

            t = B[:, pr].sum(0)
            print(
                ["all anchors", "no wrists"][pr],
                "expl, 3D cm, sd_pred/sd_ref, n; combined, L, R",
                np.round([score(t.sum(0)), score(t[0]), score(t[1])], 4).tolist(),
            )
    rng = np.random.default_rng(209)
    boot = rng.multinomial(len(vids), np.ones(len(vids)) / len(vids), size=10000)

    def scores(B):
        m = boot @ B
        return np.stack((1 - m[:, 2] / m[:, 0], m[:, 3] / m[:, 4]), 1)

    for pr in range(2):
        for side in ["all", "right"]:
            res = {
                k: scores(b[:, pr].sum(1) if side == "all" else b[:, pr, 1])
                for k, b in bank.items()
            }
            print("protocol", pr, side, "95% CI [expl,3D cm]")
            for tag in ["ours_v4", "signgeofit_v5"]:
                for ref in ["absolute", "signspark_repro", "keepsign_repro", "ours_v4"]:
                    if tag == ref:
                        continue
                    print(
                        tag,
                        "-",
                        ref,
                        np.round(
                            np.nanpercentile(res[tag] - res.get(ref, 0), [2.5, 97.5], axis=0), 4
                        ).tolist(),
                    )
