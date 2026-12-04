"""Small PHOENIX dev comparison of SO(3) flow coordinates under paired sources."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.diagnose_generation import (
    RUNS,
    choose,
    donors,
    group,
    normalized,
    scores,
)
from methods.morae_slp.data import text_input, valid_frames
from methods.morae_slp.dit import LatentDiT
from methods.morae_slp.method import Method
from methods.morae_slp.stages import atomic_save
from methods.morae_slp.training import lr_factor, precision_context
from slp import geometry as geom
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, dtw_path, pairwise_part_cost, soke_kinematics
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk
from slp.fingertip_fk import SigningEndpointLoss
from slp.skeleton_fk import FEAT_TO_SMPLX
from slp.tracking.run import RunContext
from slp.utils.git import git_info

WRISTS = (8, 9)
ARMS = ("local", "wrist", "global")
CHARTS = (*ARMS, "upper")
EXPRESSION_WEIGHT = 0.2
EMA_DECAY = 0.995


def product(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat((aw*bw - (av*bv).sum(-1, keepdim=True),
                      aw*bv + bw*av + torch.linalg.cross(av, bv)), dim=-1)


def inverse(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def feature_parents(layer):
    full = layer.parents.tolist()
    lookup = {p: i for i, p in enumerate(FEAT_TO_SMPLX)}
    parents = []
    for joint in FEAT_TO_SMPLX:
        p = full[joint]
        while p >= 0 and p not in lookup:
            p = full[p]
        parents.append(lookup.get(p, -1))
    assert all(p < i for i, p in enumerate(parents))
    return parents


def global_rotations(local, parents, joint_count=41):
    out = []
    for i, parent in enumerate(parents[:joint_count]):
        q = local[..., i, :]
        out.append(product(out[parent], q) if parent >= 0 else q)
    return torch.stack(out, dim=-2)


def encode_chart(local, parents, chart):
    if chart == "local":
        return local
    world = global_rotations(local, parents, 41 if chart == "global" else 10)
    if chart == "global":
        return world
    if chart == "upper":
        return torch.cat((world, local[..., 10:, :]), dim=-2)
    return torch.cat((local[..., :8, :], world[..., 8:10, :], local[..., 10:, :]), dim=-2)


def decode_chart(q, parents, chart):
    if chart == "local":
        return q
    if chart in ("global", "upper"):
        count = 41 if chart == "global" else 10
        local = [product(inverse(q[..., parent, :]), q[..., i, :]) if parent >= 0
                 else q[..., i, :] for i, parent in enumerate(parents[:count])]
        return torch.cat((torch.stack(local, dim=-2), q[..., count:, :]), dim=-2)
    world = global_rotations(q, parents, 8)
    wrist = [product(inverse(world[..., parents[i], :]), q[..., i, :]) for i in WRISTS]
    return torch.cat((q[..., :8, :], torch.stack(wrist, dim=-2), q[..., 10:, :]), dim=-2)


def to_pose(q, expr, fk, hand_mean):
    physical = geom.quat_to_aa(q).flatten(-2) - hand_mean
    rotations = (physical - fk.mean[:123]) / fk.std[:123]
    return torch.cat((rotations, expr), dim=-1)


def from_pose(pose, fk, hand_mean):
    physical = pose[..., :123] * fk.std[:123] + fk.mean[:123] + hand_mean
    return geom.aa_to_quat(physical.reshape(*pose.shape[:-1], 41, 3))


def chart_math(fk, parents, hand_mean, ref):
    """Verify round trip, derivative and the cancellation identity on real joint poses."""
    reference = from_pose(torch.as_tensor(ref, device=fk.device), fk, hand_mean)
    g = torch.Generator(device=fk.device).manual_seed(123)
    start = geom.uniform_hemisphere(reference.shape[:-1], fk.device, g)
    evidence = {}
    for chart in CHARTS:
        q0 = encode_chart(start, parents, chart)
        q1 = encode_chart(reference, parents, chart)
        end = decode_chart(q1, parents, chart)
        torch.testing.assert_close(geom.quat_to_matrix(end), geom.quat_to_matrix(reference),
                                   atol=3e-6, rtol=0)
        omega = geom.quat_to_aa(product(inverse(q0), q1))
        t, step = .43, 1e-3
        minus = product(q0, geom.aa_to_quat((t-step)*omega))
        plus = product(q0, geom.aa_to_quat((t+step)*omega))
        derivative = geom.quat_to_aa(product(inverse(minus), plus)) / (2*step)
        reconstructed = decode_chart(product(q0, geom.aa_to_quat(omega)), parents, chart)
        torch.testing.assert_close(derivative, omega, atol=8e-4, rtol=0)
        torch.testing.assert_close(geom.quat_to_matrix(reconstructed), geom.quat_to_matrix(reference),
                                   atol=5e-6, rtol=0)
        evidence[chart] = {
            "roundtrip_max_abs_matrix": float((geom.quat_to_matrix(end)
                                               - geom.quat_to_matrix(reference)).abs().max()),
            "derivative_max_abs_rad": float((derivative - omega).abs().max()),
        }
    changed_proximal = encode_chart(reference, parents, "wrist").clone()
    changed_proximal[..., 4:8, :] = start[..., 4:8, :]
    decoded = decode_chart(changed_proximal, parents, "wrist")
    target = global_rotations(reference, parents, 10)[..., 8:10, :]
    produced = global_rotations(decoded, parents, 10)[..., 8:10, :]
    error = geom.quat_to_aa(product(inverse(target), produced)).norm(dim=-1)
    assert error.max() < 3e-6
    return {"charts": evidence, "wrist_invariance_max_rad": float(error.max()),
            "frames": len(ref)}


@torch.no_grad()
def cache_text(model, items):
    out, predicted_lengths = [], []
    for offset in range(0, len(items), 96):
        data = items[offset:offset+96]
        texts, langs = zip(*(text_input(row) for row in data), strict=True)
        languages = torch.tensor(langs, device=model.device)
        with precision_context(model.device, model.precision):
            features, mask = model.gen.text(list(texts), languages)
            log_length = model.gen.duration(features, mask, languages).float()
        length = (log_length + model.duration_bias).exp().round().clamp(40, 400).long()
        predicted_lengths.extend(length.cpu().tolist())
        for feat, valid in zip(features, mask, strict=True):
            out.append(feat[valid].to(dtype=torch.bfloat16, device="cpu").contiguous())
    return out, predicted_lengths


def batch_text(text, indices, device):
    features = [text[i] for i in indices]
    lengths = torch.tensor([len(f) for f in features], device=device)
    padded = nn.utils.rnn.pad_sequence(features, batch_first=True).to(device)
    return padded, valid_frames(lengths, padded.shape[1])


def batch_pose(data, indices, device):
    poses = [data[i] for i in indices]
    lengths = torch.tensor([len(f) for f in poses], device=device)
    padded = nn.utils.rnn.pad_sequence(poses, batch_first=True).to(device)
    return padded, valid_frames(lengths, padded.shape[1])


def predict(model, q, expr, t, valid, cond, device):
    feat = torch.cat((geom.matrix_to_6d(geom.quat_to_matrix(q)).flatten(-2), expr), dim=-1)
    with precision_context(device, "bf16"):
        return model(feat, t, valid, cond).float()


def make_condition(model, emb, mask, drop, device):
    lang = torch.zeros(len(mask), dtype=torch.long, device=device)  # DGS
    with precision_context(device, "bf16"):
        return model.condition(emb, mask, lang, drop)


def make_probe_model(objective, text_dim, device):
    endpoint = objective == "endpoint"
    model = LatentDiT(256 if endpoint else 133, text_dim,
                      width=256, depth=6, heads=4, ff=1024,
                      dropout=0.0).to(device)
    if not endpoint:
        model.inp = nn.Linear(256, 256).to(device)
        nn.init.xavier_uniform_(model.inp.weight)
        nn.init.zeros_(model.inp.bias)
    else:
        identity = torch.eye(3, device=device).expand(41, -1, -1)
        with torch.no_grad():
            model.final.linear.bias[:246].copy_(geom.matrix_to_6d(identity).flatten())
    return model


def task_space_loss(output, pose, valid, t, chart, fk, hand_mean, parents, landmarks, mode):
    selected = t >= .35
    if not selected.any():
        return output.sum() * 0
    seq_lengths = valid[selected].sum(-1)
    grid = torch.arange(1, 16, 2, device=t.device)
    indices = grid[None] * seq_lengths[:, None] // 16
    out_rotation = output[selected][torch.arange(len(indices), device=t.device)[:, None], indices]
    target = pose[selected][torch.arange(len(indices), device=t.device)[:, None], indices]
    target = target.flatten(0, 1)
    matrices = geom.rotation_6d_to_matrix(out_rotation[..., :246].reshape(-1, 41, 6))
    local = decode_chart(geom.aa_to_quat(geom.matrix_to_aa(matrices)), parents, chart)
    expr = target[:, 123:]  # Hold the nonmanual component fixed in the FK arms.
    pred = to_pose(local, expr, fk, hand_mean)
    wrist, tips = landmarks.positions(pred)
    with torch.no_grad():
        wrist_gt, tips_gt = landmarks.positions(target)
    placement = F.smooth_l1_loss(wrist, wrist_gt, beta=2)
    if mode == "whole":
        articulation = F.smooth_l1_loss(tips, tips_gt, beta=2)
    else:
        gt = from_pose(target, fk, hand_mean)
        world = global_rotations(local, parents, 10)
        gt_world = global_rotations(gt, parents, 10)
        new_wrist = [product(inverse(gt_world[:, parents[i]]), world[:, i]) for i in WRISTS]
        orientation = torch.cat((gt[:, :8], torch.stack(new_wrist, dim=1), gt[:, 10:]), dim=1)
        shape = torch.cat((gt[:, :10], local[:, 10:40], gt[:, 40:]), dim=1)
        _, isolated = landmarks.positions(to_pose(torch.cat((orientation, shape)),
                                                   expr.repeat(2, 1), fk, hand_mean))
        orientation_tips, shape_tips = isolated.chunk(2)
        articulation = .5 * (F.smooth_l1_loss(orientation_tips, tips_gt, beta=2)
                             + F.smooth_l1_loss(shape_tips, tips_gt, beta=2))
    return .5 * (placement + articulation)


def pair_pools(text, data, items, batch_size):
    buckets = defaultdict(dict)
    for i, (tokens, pose, row) in enumerate(zip(text, data, items, strict=True)):
        key = (len(pose), len(tokens) // 5)
        buckets[key].setdefault(normalized(row["text"]), []).append(i)
    return [tuple(rows.values()) for rows in buckets.values() if len(rows) >= batch_size]


def paired_batch(pools, size, rng):
    seen = pools[int(rng.integers(len(pools)))]
    positions = rng.choice(len(seen), size, replace=False)
    return [int(rng.choice(seen[i])) for i in positions]


def train_chart(chart, text, data, fk, hand_mean, parents, args, landmarks=None, pools=None):
    device = torch.device(fk.device)
    torch.manual_seed(args.seed)
    endpoint = args.objective == "endpoint"
    model = make_probe_model(args.objective, text[0].shape[-1], device)
    if args.resume_from:
        model.load_state_dict(torch.load(args.resume_from / f"{chart}_ema.pt",
                                         map_location="cpu", weights_only=True))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    lr = 5e-5 if args.resume_from else 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .99),
                            weight_decay=1e-5, fused=True)
    generator = torch.Generator(device=device).manual_seed(args.seed + 10)
    rng = np.random.default_rng(args.seed + 1)
    batches = []
    poses_by_length = np.argsort([len(p) for p in data])
    buckets = np.array_split(poses_by_length, min(12, len(poses_by_length)))
    train_started = time.perf_counter()
    for step in range(args.updates):
        boundary_step = pools is not None and rng.random() < .20
        if boundary_step:
            indices = paired_batch(pools, args.batch, rng)
        else:
            if not batches:
                for bucket in buckets:
                    perm = rng.permutation(bucket)
                    batches.extend(perm[i:i+args.batch] for i in range(0, len(perm), args.batch))
                rng.shuffle(batches)
            indices = batches.pop()
        pose, valid = batch_pose(data, indices, device)
        emb, mask = batch_text(text, indices, device)
        b = len(indices)
        t = torch.rand(b, device=device, generator=generator)
        if boundary_step:
            t.fill_(.2 if args.boundary == "early20" else 0)
        time_rot = t[:, None, None, None]
        time_expr = t[:, None, None]
        local0 = geom.uniform_hemisphere((*pose.shape[:2], 41), device, generator)
        if boundary_step:
            local0[1::2] = local0[::2].clone()
        local1 = from_pose(pose, fk, hand_mean)
        q0, q1 = (encode_chart(x, parents, chart) for x in (local0, local1))
        omega = geom.quat_to_aa(product(inverse(q0), q1))
        qt = product(q0, geom.aa_to_quat(time_rot*omega))
        e0 = torch.randn((*pose.shape[:2], 10), device=device, generator=generator)
        if boundary_step:
            e0[1::2] = e0[::2].clone()
        de = pose[..., 123:] - e0
        et = e0 + time_expr*de
        drop = torch.rand(b, device=device, generator=generator) < .10
        if boundary_step:
            drop.zero_()
        cond = make_condition(model, emb, mask, drop, device)
        output = predict(model, qt, et, t, valid, cond, device)
        if endpoint:
            target_rot = geom.matrix_to_6d(geom.quat_to_matrix(q1)).flatten(-2)
            rot_residual = output[..., :246] - target_rot
            rot_err = rot_residual.square().mean(-1)
            expr_err = (output[..., 246:] - pose[..., 123:]).square().mean(-1)
        else:
            rot_err = (output[..., :123] - omega.flatten(-2)).square().mean(-1)
            expr_err = (output[..., 123:] - de).square().mean(-1)
        loss = ((rot_err + EXPRESSION_WEIGHT*expr_err)*valid).sum() / valid.sum()
        if boundary_step and args.boundary == "paired":
            # Both members have the same unpadded length and the same noise state at t=0.
            difference = rot_residual[::2] - rot_residual[1::2]
            loss = loss + .25 * difference.square().mean()
        if landmarks is not None:
            geometric = task_space_loss(output, pose, valid, t, chart, fk, hand_mean,
                                        parents, landmarks, args.aux)
            plain, = torch.autograd.grad(loss, output, retain_graph=True)
            added, = torch.autograd.grad(geometric, output, retain_graph=True)
            scale = (.15 * plain.detach().norm() / added.detach().norm().clamp_min(1e-9))
            loss = loss + scale.clamp_max(1.0)*geometric
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = lr * lr_factor(step, min(120, args.updates//5),
                                                   args.updates, .10)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()],
                                 1-EMA_DECAY)
        if (step + 1) % 200 == 0 or step + 1 == args.updates:
            print(chart, step + 1, f"loss={float(loss.detach()):.4f}",
                  f"seconds={time.perf_counter()-train_started:.1f}", flush=True)
    return ema


@torch.no_grad()
def sample(model, text, items, lengths, chart, fk, hand_mean, parents, seed, steps, objective,
           null_text=False):
    device = torch.device(fk.device)
    rng = torch.Generator(device=device)
    poses = []
    for offset in range(0, len(items), 16):
        indices = list(range(offset, min(len(items), offset+16)))
        size = [lengths[i] for i in indices]
        ns = torch.tensor(size, device=device)
        valid = valid_frames(ns, max(size))
        emb, mask = batch_text(text, indices, device)
        drop = torch.full((len(indices),), null_text, dtype=torch.bool, device=device)
        cond = make_condition(model, emb, mask, drop, device)
        rotations, expressions = [], []
        for i, n in zip(indices, size, strict=True):
            dig = hashlib.blake2b(f"{seed}/{items[i]['name']}".encode(), digest_size=8).digest()
            rng.manual_seed(int.from_bytes(dig, "little"))
            rotations.append(geom.uniform_hemisphere((n, 41), device, rng))
            expressions.append(torch.randn((n, 10), device=device, generator=rng))
        local = nn.utils.rnn.pad_sequence(rotations, batch_first=True)
        q = encode_chart(local, parents, chart)
        expr = nn.utils.rnn.pad_sequence(expressions, batch_first=True)
        for k in range(steps):
            t = torch.full((len(indices),), k/steps, device=device)
            output = predict(model, q, expr, t, valid, cond, device)
            if objective == "endpoint":
                target_matrix = geom.rotation_6d_to_matrix(
                    output[..., :246].reshape(*output.shape[:2], 41, 6))
                relative = geom.quat_to_matrix(q).transpose(-1, -2) @ target_matrix
                angular = geom.matrix_to_aa(relative) / (steps - k)
                expr = expr + (output[..., 246:] - expr) / (steps - k)
            else:
                angular = output[..., :123].reshape(*output.shape[:2], 41, 3) / steps
                expr = expr + output[..., 123:] / steps
            q = geom.normalize(product(q, geom.aa_to_quat(angular)))
        local = decode_chart(q, parents, chart)
        pose = to_pose(local, expr, fk, hand_mean).cpu().numpy()
        poses.extend(p[:n].copy() for p, n in zip(pose, size, strict=True))
    return poses


def score_arm(preds, refs, fk, hand_mean, parents):
    rows = []
    joints = [0, *UPPER_BODY_IDX]
    idx = list(range(1, len(joints)))
    for pose, target in zip(preds, refs, strict=True):
        points, truth = fk(pose), fk(target)
        row = scores(points, truth)
        pi, ti = dtw_path(pairwise_part_cost(points[0][:, joints], truth[0][:, joints], wanted=idx))
        def world(x):
            raw = torch.as_tensor(x, device=fk.device)
            return global_rotations(from_pose(raw, fk, hand_mean), parents, 10)[:, 8:10]
        distance = geom.quat_to_aa(product(inverse(world(pose)[pi]), world(target)[ti]))
        row["aligned_wrist_deg"] = float(distance.norm(dim=-1).mean().rad2deg())
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument("--clips", type=int, default=96)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--train-clips", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--objective", choices=("velocity", "endpoint"), default="velocity")
    parser.add_argument("--charts", nargs="+", choices=CHARTS, default=ARMS)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--aux", choices=("none", "whole", "intervention"), default="none")
    parser.add_argument("--boundary", choices=("none", "early20", "zero", "paired"), default="none")
    args = parser.parse_args()
    if args.aux != "none" and args.objective != "endpoint":
        parser.error("--aux requires --objective endpoint")
    if args.boundary != "none" and (args.objective != "endpoint" or args.aux != "none"
                                    or args.batch % 2):
        parser.error("--boundary requires endpoint, no FK auxiliary and an even batch")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(3)
    logging.basicConfig(level=logging.INFO)
    fk = default_fk("cuda")
    if fk.mean is None:
        fk._load_stats()
    hand_mean = fk.layer.pose_mean[36:159].detach().float()
    parents = feature_parents(fk.layer)
    name, seed_dir, _ = RUNS[0]
    run = Path("outputs/runs") / f"morae_v2ctrl_{name}" / "morae_slp" / seed_dir
    cfg = load_yaml(run / "config.yaml")
    cfg["method"]["device"] = "cuda"
    cfg["method"]["export_predictions"] = False
    train, dev = (load_sign_smplx_split(cfg, split) for split in ("train", "val"))
    dev_ids = choose(cfg, dev, args.clips)
    train_ids = np.arange(len(train.inputs))
    if args.train_clips:
        train_ids = np.sort(np.random.default_rng(1515).permutation(train_ids)[:args.train_clips])
    items = [dev.inputs[i] for i in dev_ids]
    refs = [dev.targets[i] for i in dev_ids]
    data = [torch.from_numpy(train.targets[int(i)]) for i in train_ids]
    train_names = [train.inputs[i]["name"] for i in train_ids.tolist()]
    dev_names = [row["name"] for row in items]
    if args.resume_from:
        prior = json.loads((args.resume_from / "plan.json").read_text())
        if (prior["args"]["objective"] != args.objective or prior["train_ids"] != train_names
                or prior["dev_ids"] != dev_names or prior["source"] != str(run)):
            raise ValueError("Continuation requires the original data, objective and text checkpoint")
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    nfe = (5, 20) if args.boundary == "none" else (5,)
    plan = {"research_only": True, "split": "val", "source": str(run),
            "git": git_info(), "args": settings,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": str(torch.__version__), "nfe": nfe, "cond_drop": .10,
            "expr_weight": EXPRESSION_WEIGHT, "ema_decay": EMA_DECAY,
            "diT": {"width": 256, "layers": 6, "heads": 4, "ff": 1024},
            "train_ids": train_names, "dev_ids": dev_names,
            "math": chart_math(fk, parents, hand_mean, refs[0])}
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    baseline = Method(cfg, RunContext(run, args.seed, logging.getLogger("frozen")))
    baseline.load_checkpoint(run / "checkpoints/model.pt")
    train_items = [train.inputs[i] for i in train_ids]
    text_train, _ = cache_text(baseline, train_items)
    text_dev, lengths = cache_text(baseline, items)
    pools = None
    if args.boundary != "none":
        pools = pair_pools(text_train, data, train_items, args.batch)
        if not pools:
            raise ValueError("No exact-length, distinct-text pairing pools fit the requested batch")
        perm, _, _ = donors(baseline, items)
        plan["boundary"] = {"pool_count": len(pools), "batch_probability": .20,
                            "pair_weight": .25 if args.boundary == "paired" else 0,
                            "dev_donors": [items[i]["name"] for i in perm]}
        (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    del baseline
    landmarks = (None if args.aux == "none" else
                 SigningEndpointLoss(cfg["data"]["stats"]).to(fk.device))
    labels = [group("phoenix", row["name"]) for row in items]
    by_arm, results = {}, {}
    reference_kinematics = soke_kinematics(refs)
    for chart in args.charts:
        print(f"Starting {chart}, total seconds={time.perf_counter()-started:.1f}", flush=True)
        arm_started = time.perf_counter()
        model = train_chart(chart, text_train, data, fk, hand_mean, parents, args, landmarks, pools)
        atomic_save(model.state_dict(), args.output / f"{chart}_ema.pt")
        metrics = {}
        standard_speed = {}
        for steps in nfe:
            outputs = sample(model, text_dev, items, lengths, chart, fk, hand_mean, parents,
                             args.seed, steps, args.objective)
            rows = score_arm(outputs, refs, fk, hand_mean, parents)
            row = {key: np.array([v[key] for v in rows]) for key in rows[0]}
            metrics[str(steps)] = row
            kin = soke_kinematics(outputs)
            standard_speed[str(steps)] = {key: float(value.mean()/reference_kinematics[key].mean())
                                          for key, value in kin.items()}
            np.savez_compressed(args.output / f"{chart}_{steps}.npz", **row,
                                keys=[r["name"] for r in items], lengths=lengths, clusters=labels)
        by_arm[chart] = metrics
        results[chart] = {"wall_seconds": time.perf_counter()-arm_started,
                          "soke_kinematic_ratios": standard_speed,
                          "means": {n: {key: float(value.mean()) for key, value in row.items()}
                                    for n, row in metrics.items()}}
        if pools is not None:
            controls = {}
            for name in ("swap", "null"):
                eval_text = [text_dev[i] for i in perm] if name == "swap" else text_dev
                outputs = sample(model, eval_text, items, lengths, chart, fk, hand_mean, parents,
                                 args.seed, 5, args.objective, null_text=name == "null")
                rows = score_arm(outputs, refs, fk, hand_mean, parents)
                values = {key: np.array([r[key] for r in rows]) for key in rows[0]}
                controls[name] = {key: list(cluster_bootstrap_ci(
                    value-metrics["5"][key], labels, 4000)[:3]) for key, value in values.items()}
                np.savez_compressed(args.output / f"{chart}_{name}.npz", **values,
                                    keys=dev_names, lengths=lengths, clusters=labels)
            results[chart]["delta_vs_correct_mean_ci95"] = controls
        if chart != "local" and "local" in by_arm:
            results[chart]["paired_delta_vs_local_mean_ci95"] = {
                n: {key: [float(x) for x in cluster_bootstrap_ci(
                    value - by_arm["local"][n][key], labels, n_boot=4000)[:3]]
                    for key, value in row.items()} for n, row in metrics.items()}
        (args.output / "results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(chart, json.dumps(results[chart], allow_nan=False), flush=True)
    print(f"Completed in {time.perf_counter()-started:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
