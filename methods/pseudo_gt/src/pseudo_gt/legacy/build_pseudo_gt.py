"""Build calibrated, contact-preserving, reliability-annotated SMPL-X 133D pseudo-GT poses. (CPU or lightweight GPU)

Upgrades build.py with:
  1. FuseLifter 3D body trajectory + calibrated per-axis Laplace uncertainty (doubt_body [T,7,3] in cm).
  2. Cross-model 2D hand disagreement (||wilor_kp2d - rtmw_kp2d||) -> continuous hand_doubt [T,2] and 4-state hand_state:
       0 = absent / resting outside picture (RTMW conf < 2.2)
       1 = seen and cross-model consistent (RTMW conf >= 2.2 and dis_2d < dis_thresh)
       2 = seen but cross-model flagged (blur/occlusion: KEEPSIGN-style gated neighbor repair if neighbors agree <= 35 deg)
       3 = short missing gap bridged along SO(3) Slerp (<= 0.33 s between state-1 frames)
  3. Uncertainty-weighted, contact-preserving, peak-preserving kinematic SMPL-X fitting on canonical SOKE_SHAPE.
  4. Saves 100% SOKE-compatible .pkl files PLUS reliability sidecars (doubt_body, doubt_hand, hand_state).

usage:
  build_pseudo_gt.py <corpus> <split> <lifter_folder> <out_name> [--hands hands1] [--smooth 12.0] [--no-gate] [--limit 0]
"""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "audit")]
from build import FPS, fill, place, steady  # noqa: E402
from clips import OUT, corpus  # noqa: E402
from fit import Arms, CAMERA, rotation, trunk  # noqa: E402
from slp.evaluation.smplx_fk import SOKE_SHAPE, SMPLXJoints, soke_stats  # noqa: E402

SEEN_CONF = 2.2
DIS_THRESH_CM = 4.5  # cross-model 2D hand disagreement threshold (cm, scaled by shoulder width)
GATE_DEG = 35.0      # KEEPSIGN-style neighbor agreement gate for repairing blurred/flagged frames


def fit_kinematic(body, points, doubt, palm=None, palm_doubt=None, fps=25.0, steps=220, unit=0.53, smooth_w=12.0, contact_w=1.0):
    """Uncertainty-weighted, contact-preserving, peak-preserving kinematic fit of joints 12..21 on SOKE_SHAPE."""
    dev = body.J.device
    X = points.to(dev).float() * CAMERA.to(dev) * (body.arm / unit)
    S = doubt.to(dev).float() * (body.arm / unit)
    M = trunk(X, S, fps)
    X = torch.einsum("tij,tkj->tki", M, X)
    S = torch.einsum("tij,tkj->tki", M.abs(), S).clamp(0.006, 1.0)
    if palm is not None:
        flip = torch.diag(CAMERA).to(dev)
        G = M[:, None] @ flip @ palm.to(dev).float()
    mean, std = (torch.from_numpy(np.asarray(a[:30], np.float32)).to(dev).view(10, 3) for a in soke_stats())
    v = mean.expand(len(X), 10, 3).clone().requires_grad_(True)
    opt = torch.optim.Adam([v], 0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.002)
    use = torch.tensor([0, 3, 4, 7, 8, 9, 10], device=dev)
    face, W = X[:, 0], X[:, 9:11]
    near_face = torch.exp(-((W - face[:, None]).norm(dim=-1) / 0.15) ** 2)
    near_hand = torch.exp(-((W[:, 0] - W[:, 1]).norm(dim=-1) / 0.15) ** 2)
    c = lambda e: torch.sqrt(1.0 + e ** 2) - 1.0  # noqa: E731
    for _ in range(steps):
        p, g = body(rotation(v))
        loss = c((p[:, use] - X[:, use]) / S[:, use]).sum((1, 2)).mean()
        if contact_w > 0:
            rel = (p[:, 9:11] - p[:, :1]) - (W - face[:, None])
            loss = loss + contact_w * (
                (near_face * c(rel / S[:, 9:11]).sum(-1)).sum(-1).mean()
                + (near_hand * c(((p[:, 9] - p[:, 10]) - (W[:, 0] - W[:, 1])) / S[:, 9]).sum(-1)).mean()
            )
        if palm is not None:
            loss = loss + (((g - G) ** 2).sum((-1, -2)) / 2.0 / palm_doubt.to(dev) ** 2).clamp(max=40.0).sum(-1).mean()
        loss = loss + 0.04 * (((v - mean) / std) ** 2).sum((1, 2)).mean()
        if smooth_w > 0 and len(v) > 2:
            a = v[2:] - 2 * v[1:-1] + v[:-2]
            loss = loss + smooth_w * (a ** 2).sum((1, 2)).mean() * (fps / 25.0) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        p, _ = body(rotation(v))
    return v.detach(), p, X


def gated_hand_repair(rot_all, seen, dis_cm, max_gap, use_gate=True):
    """rot_all [T, 16, 3] (palm + 15 fingers) for one hand.
    Returns repaired rot_all, hand_state [T] in {0,1,2,3}, and effective palm uncertainty (radians).
    """
    T = len(rot_all)
    clean = seen & (dis_cm < DIS_THRESH_CM)
    flagged = seen & ~clean
    out = rot_all.copy()
    state = np.zeros(T, np.int8)
    state[clean] = 1
    state[flagged] = 2

    # 1) Gated repair of flagged (blur/occlusion) frames from nearest clean neighbors within +-6 frames
    if use_gate and flagged.any() and clean.sum() >= 2:
        clean_idx = np.flatnonzero(clean)
        for t in np.flatnonzero(flagged):
            pos = np.searchsorted(clean_idx, t)
            if 0 < pos < len(clean_idx):
                a, b = int(clean_idx[pos - 1]), int(clean_idx[pos])
                if (t - a) <= 6 and (b - t) <= 6:
                    # Check KEEPSIGN-style palm + finger agreement between clean neighbors a and b
                    Ra = Rotation.from_rotvec(rot_all[a])
                    Rb = Rotation.from_rotvec(rot_all[b])
                    rel_ang = np.degrees((Ra.inv() * Rb).magnitude())
                    if rel_ang[0] <= GATE_DEG and rel_ang[1:].mean() <= GATE_DEG:
                        alpha = (t - a) / (b - a)
                        for j in range(16):
                            out[t, j] = Slerp([0.0, 1.0], Rotation.from_rotvec(rot_all[[a, b], j]))(alpha).as_rotvec()

    # 2) Bridge short missing gaps (<= max_gap) between observed frames (state > 0)
    obs = state > 0
    k = np.flatnonzero(obs)
    for a, b in zip(k[:-1], k[1:]):
        if 1 < b - a <= max_gap + 1:
            ts = np.arange(a + 1, b)
            for j in range(16):
                out[ts, j] = Slerp([a, b], Rotation.from_rotvec(out[[a, b], j]))(ts).as_rotvec()
            state[ts] = 3

    # Light peak-preserving binomial smoothing on observed runs
    out = steady(out, (state > 0).astype(np.int8), 3)
    out[state == 0] = 0.0

    # Continuous palm doubt (radians) driven by cross-model 2D disagreement & state
    palm_d = np.where(
        state == 1, np.clip(0.08 + 0.05 * dis_cm, 0.08, 0.45),
        np.where(state == 2, 0.65, np.where(state == 3, 0.55, 5.0)),
    ).astype(np.float32)
    return out, state, palm_d


def build_clip(body, c, o, reader, hands, mean, fps, released=None, smooth_w=12.0, contact_w=1.0, use_gate=True, doubt_scale=(1.0, 1.0, 1.0)):
    k = np.load(o / "points" / f"{c['name']}.npz")
    z = np.load(o / reader / f"{c['name']}.npz")
    has_hands = (o / hands / f"{c['name']}.npz").exists()

    pts, conf = k["points"].astype(float), k["conf"].astype(float)
    lift = z["points"].astype(np.float32)
    doubt = z["doubt"].astype(np.float32) * np.asarray(doubt_scale, np.float32).reshape(1, 1, 3)
    n = min(len(pts), len(lift))

    if has_hands:
        h = np.load(o / hands / f"{c['name']}.npz")
        step = int(h["step"])
        H = h["pose"].astype(float)
        G = h["palm"].astype(float)
        h2 = h["points"].astype(float)
        if step > 1:
            at = np.arange(len(H)) * step
            q = np.clip(np.arange(n), 0, at[-1])
            up = lambda r: Slerp(at, Rotation.from_rotvec(r))(q).as_rotvec()  # noqa: E731
            H = np.stack([np.stack([up(H[:, z_, j]) for j in range(15)], 1) for z_ in (0, 1)], 1)
            G = np.stack([up(G[:, z_]) for z_ in (0, 1)], 1)
            h2_up = np.empty((n, 2, 21, 2), float)
            for z_ in (0, 1):
                for j in range(21):
                    for a_ in (0, 1):
                        h2_up[:, z_, j, a_] = np.interp(q, at, h2[:, z_, j, a_])
            h2 = h2_up
        n = min(n, len(H))
    else:
        H = np.zeros((n, 2, 15, 3), float)
        G = np.zeros((n, 2, 3), float)
        h2 = np.zeros((n, 2, 21, 2), float)

    a0, m, cut_score = 0, n, 1.0
    if released is not None:
        m = min(len(released["smplx_root_pose"]), n)
        if m < n:
            from place_in_image import body as joints_of
            build_clip.fk = getattr(build_clip, "fk", None) or SMPLXJoints("cpu", load_stats=False)
            J = joints_of(build_clip.fk, released)[0]
            sign = np.sign(np.median(J[:, 16:18, 1].mean(1) - J[:, 55, 1]))
            y_rel = sign * (J[:, [18, 19, 20, 21], 1] - J[:, 16:18, 1].mean(1, keepdims=True))
            cut_score, a0 = place(y_rel, pts[:n], conf[:n])

    q = slice(a0, a0 + m)
    pts, conf, lift, doubt, H, G, h2 = (x[q] for x in (pts, conf, lift, doubt, H, G, h2))
    sh_w = float(np.median(np.linalg.norm(pts[:, 5] - pts[:, 6], axis=-1)))
    seen = np.stack([conf[:, 91:112].mean(1), conf[:, 112:133].mean(1)], 1) >= SEEN_CONF
    dis_cm = np.zeros((m, 2), np.float32)
    if has_hands:
        for s_, sl in enumerate((slice(91, 112), slice(112, 133))):
            dis_cm[:, s_] = np.linalg.norm(h2[:, s_] - pts[:, sl], axis=-1).mean(-1) / max(sh_w, 1.0) * 33.0

    max_gap = int(fps / 3)
    L_palm, R_hand, palm_d_list = [], [], []
    state = np.zeros((m, 2), np.int8)
    for s_ in (0, 1):
        both, st, pd = gated_hand_repair(np.concatenate([G[:, s_, None], H[:, s_]], 1), seen[:, s_], dis_cm[:, s_], max_gap, use_gate=use_gate)
        state[:, s_] = st
        L_palm.append(both[:, 0])
        R_hand.append(both[:, 1:].reshape(m, 45))
        palm_d_list.append(pd)

    palm_mat = Rotation.from_rotvec(np.stack(L_palm, 1).reshape(-1, 3)).as_matrix().reshape(m, 2, 3, 3) if has_hands else None
    palm_dt = torch.from_numpy(np.stack(palm_d_list, 1)) if has_hands else None
    v, p_fit, X_tgt = fit_kinematic(
        body, torch.from_numpy(lift[:, :11]), torch.from_numpy(doubt[:, :11]),
        torch.from_numpy(palm_mat) if palm_mat is not None else None,
        palm_dt, fps=fps, smooth_w=smooth_w, contact_w=contact_w,
    )

    out = {f"smplx_{n_}hand_pose": np.where(state[:, i, None] > 0, R_hand[i] - mean[i], 0.0).astype(np.float32) for i, n_ in enumerate("lr")}
    whole = np.zeros((m, 21, 3), np.float32)
    whole[:, 11:21] = v.cpu().numpy()
    out |= dict(
        smplx_root_pose=np.zeros((m, 3), np.float32),
        smplx_body_pose=whole.reshape(m, 63),
        smplx_shape=np.repeat(np.float32([SOKE_SHAPE]), m, 0),
    )
    for key, w_ in (("smplx_jaw_pose", 3), ("smplx_expr", 10)):
        out[key] = np.asarray(released[key][:m], np.float32) if released is not None and key in released else np.zeros((m, w_), np.float32)
    # Calibrated reliability sidecars (in cm)
    out["doubt_body"] = (100.0 * doubt[:, [5, 6, 7, 8, 9, 10, 0]]).astype(np.float32)
    out["doubt_hand"] = dis_cm.astype(np.float32)
    out["hand_state"] = state
    miss = float((p_fit[:, 9:11] - X_tgt[:, 9:11]).norm(dim=-1).median())
    return out, dict(first=a0, cut_score=float(cut_score), miss_cm=100.0 * miss, flagged_frac=float((state == 2).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corpus")
    p.add_argument("split")
    p.add_argument("reader")
    p.add_argument("out_name")
    p.add_argument("--hands", default="hands1")
    p.add_argument("--smooth", type=float, default=12.0)
    p.add_argument("--contact", type=float, default=1.0)
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--doubt-scale", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if dev == "cpu":
        torch.set_num_threads(8)
    body, fps = Arms(dev), FPS[args.corpus]
    fk = SMPLXJoints("cpu", load_stats=False)
    mean = [np.asarray(m).reshape(45) for m in (fk.layer.left_hand_mean, fk.layer.right_hand_mean)]
    cname = args.corpus.replace("_pair", "")
    o = OUT / "observations" / cname / args.split
    to = OUT / "poses" / args.out_name / cname / args.split
    to.mkdir(parents=True, exist_ok=True)
    todo = [c for c in corpus(args.corpus, args.split) if (o / "points" / f"{c['name']}.npz").exists() and (o / args.reader / f"{c['name']}.npz").exists() and not (to / f"{c['name']}.pkl").exists()]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"build_pseudo_gt {args.out_name} ({cname}/{args.split}, reader={args.reader}, dev={dev}): {len(todo)} clips", flush=True)
    t0, info = time.time(), {}
    for i, c in enumerate(todo, 1):
        rel = pickle.load(open(c["fit"], "rb")) if str(c["fit"]).endswith(".pkl") and Path(c["fit"]).exists() else None
        d, info[c["name"]] = build_clip(
            body, c, o, args.reader, args.hands, mean, fps, rel,
            smooth_w=args.smooth, contact_w=args.contact, use_gate=not args.no_gate, doubt_scale=args.doubt_scale,
        )
        pickle.dump(d, open(to / f"{c['name']}.pkl", "wb"))
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} clips | {i / max(1e-6, time.time()-t0):.2f} clips/s", flush=True)
    if info:
        miss = [v["miss_cm"] for v in info.values()]
        flag = [100 * v["flagged_frac"] for v in info.values()]
        print(f"done {len(todo)} clips | median/p95 wrist fit miss: {np.percentile(miss,[50,95]).round(2)} cm | mean flagged hand frames: {np.mean(flag):.1f}%")
    pickle.dump(info, open(to.parent / f"{args.split}_info.pkl", "wb"))


if __name__ == "__main__":
    main()
