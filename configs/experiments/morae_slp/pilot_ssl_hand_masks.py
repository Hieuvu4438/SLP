"""PHOENIX dev pilot comparing matched pose and JEPA pretraining for latent flow."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from configs.experiments.morae_slp.diagnose_generation import RUNS, choose, donors, group
from configs.experiments.morae_slp.wrist_chart_pilot import (
    batch_pose, batch_text, cache_text, feature_parents, make_condition, score_arm,
)
from methods.morae_slp.autoencoder import LatentSpace, autoencoder_losses
from methods.morae_slp.data import valid_frames
from methods.morae_slp.dit import LatentDiT
from methods.morae_slp.jepa import SignJEPA
from methods.morae_slp.layers import masked_mean
from methods.morae_slp.method import Method
from methods.morae_slp.stages import atomic_save
from methods.morae_slp.training import lr_factor
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_kinematics
from slp.evaluation.smplx_fk import default_fk
from slp.tracking.run import RunContext
from slp.utils.git import git_info

ARMS = ("clean_pose", "block_pose", "block_jepa", "joint_pose", "joint_jepa")
CONTRASTS = (
    ("block_pose", "clean_pose"), ("joint_pose", "clean_pose"),
    ("block_jepa", "block_pose"), ("joint_jepa", "joint_pose"),
    ("block_jepa", "joint_jepa"), ("block_pose", "joint_pose"),
    ("block_jepa", "clean_pose"), ("joint_jepa", "clean_pose"),
)
ENCODER = dict(width=128, depth=3, heads=4, mlp_ratio=2.,
               input_velocity=True, feature_layers=3)
CODEC = dict(latent_dim=32, encoder=ENCODER,
             compressor=dict(attn_width=128, heads=4, rope=True),
             decoder=dict(width=128, depth=2, heads=4))
AE_LOSS = dict(part_weights=[1., 1., 1., 1.], kl_weight=1e-4)


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def schedule(data, batch, seed):
    rng = np.random.default_rng(seed)
    buckets = np.array_split(np.argsort([len(row) for row in data], kind="stable"), 12)
    while True:
        batches = []
        for bucket in buckets:
            perm = rng.permutation(bucket)
            batches.extend(perm[i:i + batch].tolist() for i in range(0, len(perm), batch))
        rng.shuffle(batches)
        yield from batches


def hand_mask(pose, mode, rng):
    """Mask exactly 15 three-channel finger joints on each frame."""
    batch, frames = pose.shape[:2]
    device = pose.device
    if mode == "joint":
        order = torch.rand((batch, 30), device=device, generator=rng).argsort(dim=-1)
        joints = (order < 15)[:, None].expand(-1, frames, -1)
    else:
        span = 16
        side = torch.randint(0, 2, (batch, frames // span + 2), device=device, generator=rng)
        offset = torch.randint(0, span, (batch, 1), device=device, generator=rng)
        blocks = (torch.arange(frames, device=device)[None] + offset) // span
        joints = (side.gather(1, blocks)[..., None] ==
                  torch.arange(30, device=device).div(15, rounding_mode="floor"))
    masked = torch.zeros_like(pose, dtype=torch.bool)
    masked[..., 30:120] = joints.repeat_interleave(3, dim=-1)
    return masked


def step_optimizer(loss, model, optimizer, step, count, lr):
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.param_groups[0]["lr"] = lr * lr_factor(step, min(100, count // 10), count, .15)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def log_step(arm, stage, step, total, loss, start, **extra):
    if (step + 1) % 500 == 0 or step + 1 == total:
        print(json.dumps(dict(arm=arm, stage=stage, step=step + 1, loss=float(loss.detach()),
                              seconds=round(time.monotonic() - start, 1), **extra)), flush=True)


def pretrain(data, arm, args):
    torch.manual_seed(args.seed)
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 17)
    model = SignJEPA(**ENCODER, pred_width=128, pred_depth=1, pred_heads=4).cuda()
    # Use one prediction head shape and parameter initialization in every arm.
    model.predictor.out = nn.Linear(128, 133, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), fused=True, lr=5e-4)
    mode, objective = arm.split("_")
    start = time.monotonic()
    for i, idx in zip(range(args.pre), schedule(data, args.batch, args.seed), strict=False):
        pose, valid = batch_pose(data, idx, "cuda")
        u = model.inputs(pose, valid.sum(1))
        hidden = None if mode == "clean" else hand_mask(pose, mode, rng)
        if hidden is not None:
            # First differences must be hidden when either contributing frame is hidden.
            previous = F.pad(hidden[:, :-1], (0, 0, 1, 0), value=False)
            masked = torch.cat((hidden, hidden | previous), dim=-1)
            u = torch.where(masked, model.mask_value, u)
        with torch.autocast("cuda", torch.bfloat16):
            h, _ = model.online(u, valid)
            pred = model.predictor(h, valid).float()
            if objective == "jepa":
                with torch.no_grad():
                    target, _ = model.teacher(model.inputs(pose, valid.sum(1)), valid)
                    target = F.layer_norm(target.float(), (128,))
                loss = masked_mean(F.smooth_l1_loss(pred[..., :128], target, reduction="none"), valid)
            elif hidden is None:
                loss = masked_mean((pred - pose).square(), valid)
            else:
                weight = hidden & valid[..., None]
                loss = ((pred - pose).square() * weight).sum() / weight.sum()
        step_optimizer(loss, model, optimizer, i, args.pre, 5e-4)
        model.update_teacher(.99)
        if objective == "jepa" and (i + 1 == args.pre or (i + 1) % 500 == 0):
            std = float(target[valid].std(0).mean())
            log_step(arm, "pre", i, args.pre, loss, start, target_std=std)
        else:
            log_step(arm, "pre", i, args.pre, loss, start)
    return model


def fit_codec(data, arm, args, teacher):
    torch.manual_seed(args.seed + 1)
    codec = LatentSpace("jepa", **CODEC).cuda()
    codec.load_teacher(teacher)
    optimizer = torch.optim.AdamW(codec.trainable_parameters(), fused=True, lr=6e-4)
    start = time.monotonic()
    for i, idx in zip(range(args.codec), schedule(data, args.batch, args.seed + 1), strict=False):
        pose, valid = batch_pose(data, idx, "cuda")
        with torch.autocast("cuda", torch.bfloat16):
            loss = autoencoder_losses(codec, pose, valid.sum(1), AE_LOSS)["loss"]
        step_optimizer(loss, codec, optimizer, i, args.codec, 6e-4)
        log_step(arm, "codec", i, args.codec, loss, start)
    return codec.eval().requires_grad_(False)


@torch.no_grad()
def encode(data, codec, calibrate=False):
    out = [None] * len(data)
    order = np.argsort([len(row) for row in data], kind="stable")
    sum_z = torch.zeros(codec.latent_dim, device="cuda", dtype=torch.float64)
    square_z = torch.zeros_like(sum_z)
    n = 0
    for off in range(0, len(order), 32):
        idx = order[off:off + 32].tolist()
        pose, valid = batch_pose(data, idx, "cuda")
        sizes = valid.sum(1)
        with torch.autocast("cuda", torch.bfloat16):
            z, _ = codec.posterior(pose, sizes)
        lengths = sizes.tolist()
        if calibrate:
            frames = z[valid].double()
            sum_z += frames.sum(0)
            square_z += frames.square().sum(0)
            n += len(frames)
        for j, length in enumerate(lengths):
            out[idx[j]] = z[j, :length].cpu()
    if calibrate:
        codec.latent_mean.copy_(sum_z / n)
        codec.latent_std.copy_((square_z / n - (sum_z / n).square()).sqrt().clamp_min(1e-5))
        mean, std = codec.latent_mean.cpu(), codec.latent_std.cpu()
        out = [((row - mean) / std).bfloat16() for row in out]
    return out


def fit_flow(z_train, texts, arm, args):
    torch.manual_seed(args.seed + 2)
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 26)
    model = LatentDiT(CODEC["latent_dim"], texts[0].shape[-1], width=192, depth=4,
                      heads=4, ff=576, dropout=0.).cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), fused=True, lr=4e-4)
    start = time.monotonic()
    for i, idx in zip(range(args.flow), schedule(z_train, args.batch, args.seed + 2), strict=False):
        z, valid = batch_pose(z_train, idx, "cuda")
        emb, mask = batch_text(texts, idx, "cuda")
        noise = torch.randn(z.shape, device="cuda", generator=rng)
        t = torch.rand(len(idx), device="cuda", generator=rng)
        drop = torch.rand(len(idx), device="cuda", generator=rng) < .1
        x = torch.lerp(noise, z.float(), t[:, None, None])
        with torch.autocast("cuda", torch.bfloat16):
            cond = make_condition(model, emb, mask, drop, torch.device("cuda"))
            pred = model(x, t, valid, cond).float()
            loss = masked_mean((pred - (z.float() - noise)).square(), valid)
        step_optimizer(loss, model, optimizer, i, args.flow, 4e-4)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),
                                 [p.detach() for p in model.parameters()], .01)
        log_step(arm, "flow", i, args.flow, loss, start)
    return ema


@torch.inference_mode()
def generate(codec, model, text, items, lengths, args, swapped):
    noises = []
    for row, n in zip(items, lengths, strict=True):
        bits = hashlib.blake2b(f"{args.seed}/{row['name']}".encode(), digest_size=8).digest()
        rng = torch.Generator(device="cpu").manual_seed(int.from_bytes(bits, "little"))
        noises.append(torch.randn(n, codec.latent_dim, generator=rng))
    result = []
    for off in range(0, len(items), 16):
        ids = list(range(off, min(off + 16, len(items))))
        z, valid = batch_pose(noises, ids, "cuda")
        emb, mask = batch_text(text, [swapped[i] for i in ids], "cuda")
        sizes = valid.sum(1)
        cond = make_condition(model, emb, mask, torch.zeros(len(ids), device="cuda",
                                                              dtype=torch.bool), torch.device("cuda"))
        with torch.autocast("cuda", torch.bfloat16):
            for step in range(5):
                t = torch.full((len(ids),), step / 5, device="cuda")
                z = z + model(z, t, valid, cond).float() / 5
            poses = codec.decode_flow(z, sizes).cpu()
        result.extend(poses[j, :lengths[i]].numpy() for j, i in enumerate(ids))
    return result


@torch.inference_mode()
def reconstruct(codec, refs):
    data = [torch.from_numpy(row) for row in refs]
    latents = encode(data, codec)
    result = []
    for off in range(0, len(data), 16):
        ids = list(range(off, min(off + 16, len(data))))
        z, valid = batch_pose(latents, ids, "cuda")
        with torch.autocast("cuda", torch.bfloat16):
            poses = codec.decode(z, valid.sum(1)).cpu()
        result.extend(poses[j, :len(data[i])].numpy() for j, i in enumerate(ids))
    return result


def metrics(pred, refs, fk, hand_mean, parents):
    rows = score_arm(pred, refs, fk, hand_mean, parents)
    kin = soke_kinematics(pred)
    keys = ("hand_jpe", "hand_pa", "body_jpe", "hand_jpe_cm_per_step",
            "hand_pa_cm_per_step", "body_jpe_cm_per_step", "aligned_wrist_deg")
    return {**{k: np.array([row[k] for row in rows]) for k in keys}, **kin}


def ci(values, labels):
    mean, lo, hi, _ = cluster_bootstrap_ci(values, labels, n_boot=4000)
    return dict(delta=float(mean), ci95=[float(lo), float(hi)], clusters=len(set(labels)))


def summarize(arrays, labels, reference_kin, units):
    means, paired = {}, {}
    for arm, rows in arrays.items():
        means[arm] = {k: float(v.mean()) for k, v in rows.items()}
        means[arm].update({f"{k}_ratio": float(rows[k].mean() / v.mean())
                           for k, v in reference_kin.items()})
        for key in units:
            means[arm][f"swap_gap_{key}"] = ci(rows[f"swap_{key}"] - rows[key], labels)
    contrasts = []
    for a, b in CONTRASTS:
        if a in arrays and b in arrays:
            contrasts.append((f"{a}_minus_{b}", {key: arrays[a][key] - arrays[b][key]
                                                 for key in units}))
    if all(a in arrays for a in ("block_jepa", "block_pose", "joint_jepa", "joint_pose")):
        contrasts.append(("objective_mask_interaction", {
            k: (arrays["block_jepa"][k] - arrays["block_pose"][k]) -
               (arrays["joint_jepa"][k] - arrays["joint_pose"][k]) for k in units
        }))
    for name, diffs in contrasts:
        paired[name] = {k: ci(v, labels) for k, v in diffs.items()}
    return dict(arms=means, paired=paired)


def load_text(source, cfg, train, items, args):
    cache = args.output / "text_cache.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=True)
    base = Method(cfg, RunContext(source, args.seed, logging.getLogger("frozen")))
    base.load_checkpoint(source / "checkpoints/model.pt")
    text_train, _ = cache_text(base, train.inputs)
    text_dev, lengths = cache_text(base, items)
    swaps, counts, similarity = donors(base, items)
    data = text_train, text_dev, lengths, swaps.tolist(), counts.tolist(), similarity.tolist()
    atomic_save(data, cache)
    return data


def execute(args):
    source = Path("outputs/runs/morae_v2ctrl_phoenix_only/morae_slp") / RUNS[0][1]
    cfg = load_yaml(source / "config.yaml")
    cfg["method"]["device"] = "cuda"
    train, dev = (load_sign_smplx_split(cfg, split) for split in ("train", "val"))
    selected = choose(cfg, dev, args.clips)
    items = [dev.inputs[i] for i in selected]
    refs = [dev.targets[i] for i in selected]
    data = [torch.from_numpy(row) for row in train.targets]
    print(f"PHOENIX train={len(data)}, dev={len(refs)}", flush=True)
    fk = default_fk("cuda")
    if fk.mean is None:
        fk._load_stats()
    hand_mean = fk.layer.pose_mean[36:159].detach().float()
    parents = feature_parents(fk.layer)
    plan = {**vars(args), "output": str(args.output), "source": str(source), "git": git_info(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "train_size": len(data), "ids": [row["name"] for row in items]}
    plan["arms"] = list(plan["arms"])
    path = args.output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Existing results use a different plan or script")
    write_json(path, plan)
    txt_tr, txt_dev, lengths, swaps, counts, similarities = load_text(source, cfg, train, items, args)
    write_json(args.output / "caption_swaps.json",
               dict(indices=swaps, lengths=lengths, token_counts=counts, cosine=similarities))
    labels = [group("phoenix", row["name"]) for row in items]
    reference_kin = soke_kinematics(refs)
    units = ("hand_jpe", "hand_pa", "body_jpe", "hand_jpe_cm_per_step",
             "hand_pa_cm_per_step", "aligned_wrist_deg")
    arrays = {}
    for arm in args.arms:
        path = args.output / f"{arm}_scores.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as scores:
                arrays[arm] = dict(scores)
        else:
            print(f"Training {arm}", flush=True)
            teacher = pretrain(data, arm, args)
            codec = fit_codec(data, arm, args, teacher)
            del teacher
            z_train = encode(data, codec, calibrate=True)
            eig = torch.linalg.eigvalsh(torch.cov(torch.cat(z_train).float().T)).numpy()
            model = fit_flow(z_train, txt_tr, arm, args)
            del z_train
            atomic_save({"codec": codec.state_dict(), "flow": model.state_dict()},
                        args.output / f"{arm}.pt")
            pred = generate(codec, model, txt_dev, items, lengths, args, list(range(len(items))))
            wrong = generate(codec, model, txt_dev, items, lengths, args, swaps)
            recon = reconstruct(codec, refs)
            np.savez_compressed(args.output / f"{arm}_predictions.npz",
                                **{row["name"]: p for row, p in zip(items, pred, strict=True)})
            rows = metrics(pred, refs, fk, hand_mean, parents)
            rows.update({f"swap_{k}": v for k, v in metrics(wrong, refs, fk, hand_mean, parents).items()
                         if k in units})
            rows.update({f"recon_{k}": v for k, v in metrics(recon, refs, fk, hand_mean, parents).items()
                         if k in units})
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **rows)
            write_json(args.output / f"{arm}_spectrum.json", {"eigenvalues": eig.tolist()})
            temp.replace(path)
            arrays[arm] = rows
            del codec, model
        report = summarize(arrays, labels, reference_kin, units)
        write_json(args.output / "results.json", report)
        print(arm, json.dumps(report["arms"][arm]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    for name, default in (("pre", 1200), ("codec", 1400), ("flow", 2800),
                          ("batch", 24), ("clips", 128), ("seed", 0)):
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if min(args.pre, args.codec, args.flow, args.batch, args.clips) < 2 or args.seed < 0:
        parser.error("Use counts of at least two and a nonnegative seed")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Run each arm at most once")
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    if torch.cuda.mem_get_info()[0] < 9 * 1024**3:
        raise RuntimeError("The pilot requires at least 9 GiB of free GPU memory")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output.parent / ".ssl_hand_masks.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)


if __name__ == "__main__":
    main()
