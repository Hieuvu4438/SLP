"""Controlled scientific study driver for Method 6: PropFlow-Sign.

Strictly train/val only (ZERO test access):
  1. prepare      : Cache frozen mBART tokens (fp16), A4 latents (fp16), exact 3D SMPL-X states,
                    GT lengths, and A4 predicted lengths.
  2. fit-reader   : Fit train-only ContrastiveLinearPathReader if not already present (e.g., How2Sign).
  3. train-stage1 : Full-Model EMA Stage-1 training of PropFlowTransducer (Elastic Lexical-Duration +
                    3D Readout Anchor) + Anisotropic Clean-Sample Articulated Self-Flow (~4 min!).
  4. train-stage2 : Wide-Band Unbiased 3D Soft-DTW Divergence (band=18, zero direct_3d drag) +
                    4-Step Closed-Loop 3D Proprioceptive Geometric Feedback Rollout + Canonical Palm
                    Handshape + Global-Bank Contrastive Semantic Margin + Continuous Decoder Co-Adaptation.
  5. eval-val     : Full val evaluation (10 SOKE metrics + MaDiS SiCLIP + duration MAE & length ratio).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
import yaml
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
from methods.motion_alignment.articulated_bridge_field.bridge_path import fit_articulator_readouts
from methods.motion_alignment.articulated_bridge_field.semantic_reader import (
    ContrastiveLinearPathReader,
    multiscale_temporal_basis,
)
from methods.motion_alignment.articulated_bridge_field.soft_dtw import extract_articulated_3d_state
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.core.data import (
    MotionClipDataset,
    collate_motion_clips,
    masked_text_mean,
    normalize_sentence_text,
)
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.core.optim import ModelEMA, atomic_torch_save, cosine_warmup_lr_factor
from methods.motion_alignment.kineflow_llm import (
    ArticulatedKinematicFlowHead,
    ElasticDurationField,
    anchor_latent_objective,
    articulated_self_flow_loss,
    rollout_3d_phonological_loss,
    rollout_semantic_margin_loss,
)
from methods.motion_alignment.method import Method
from methods.motion_alignment.propflow_sign import PropFlowTransducer, build_propflow_flow_head
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed

_HAND_SENSOR_IDX = (4, 8, 12, 16, 20, 5)


def _pack_3d_state(state: dict[str, Tensor]) -> Tensor:
    return torch.cat(
        [
            state["body"].flatten(-2),
            state["lhand"].flatten(-2),
            state["rhand"].flatten(-2),
            state["wrist"].flatten(-2),
            state["palm"].flatten(-2),
        ],
        dim=-1,
    )


def _unpack_3d_state(packed: Tensor) -> dict[str, Tensor]:
    lead = packed.shape[:-1]
    return {
        "body": packed[..., 0:36].reshape(*lead, 12, 3),
        "lhand": packed[..., 36:99].reshape(*lead, 21, 3),
        "rhand": packed[..., 99:162].reshape(*lead, 21, 3),
        "wrist": packed[..., 162:177].reshape(*lead, 5, 3),
        "palm": packed[..., 177:183].reshape(*lead, 2, 3),
    }


def _extract_readout_points(packed: Tensor) -> tuple[Tensor, Tensor]:
    st = _unpack_3d_state(packed)
    body_pts = st["body"].flatten(-2)
    idx = list(_HAND_SENSOR_IDX)
    lh = st["lhand"][..., idx, :].flatten(-2)
    rh = st["rhand"][..., idx, :].flatten(-2)
    return body_pts, torch.cat([lh, rh], dim=-1)


def _collate(cache: dict, indices, dev: torch.device):
    ys = [cache["y"][i] for i in indices]
    ts = [cache["text"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    t_lens = torch.tensor([len(v) for v in ts], dtype=torch.long)
    mmask = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    tmask = (torch.arange(int(t_lens.max()))[None] < t_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    txt = pad_sequence(ts, batch_first=True).to(dev).float()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, mmask, txt, tmask, lang, state_packed, y_lens.to(dev)


@torch.no_grad()
def cmd_prepare(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load((args.a4 / "config.yaml").read_text())
    method = Method(cfg, SimpleNamespace(seed=cfg["seed"]))
    method.load(args.a4 / "checkpoints")
    method.ema_flow = None
    method.planner = None
    fk = DifferentiableSMPLXFK().to(dev).eval()
    args.out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        sp = load_sign_smplx_split(cfg, split)
        ds = MotionClipDataset([sp], preload_poses=(len(sp.inputs) <= 20000))
        cache = {
            "y": [],
            "text": [],
            "state3d": [],
            "name": [],
            "texts": [],
            "gt_frames": [],
            "a4_pred_frames": [],
            "lang": [],
            "stats": method.standardizer.metadata,
            "corpus": cfg["data"]["name"],
            "src": sp.meta["source"],
            "split": split,
            "seed": int(cfg["seed"]),
        }
        t0 = time.monotonic()
        for start in range(0, len(ds), 32):
            items = [ds[k] for k in range(start, min(len(ds), start + 32))]
            b = collate_motion_clips(items, multiple=4).to(dev)
            enc = method.codec.encode(b.poses, b.mask, sample_posterior=False)
            y = method.standardizer.transform(enc.mu, enc.token_mask)
            txt = method.text_encoder(b.texts, b.lang_ids, device=dev)
            pred_frames = method.duration_head.predict_frames(
                masked_text_mean(txt["tokens"], txt["mask"]), b.lang_ids, txt["lengths"]
            )
            j76, lh21, rh21 = fk.forward_sparse(b.poses[b.mask], chunk=1024)
            st_flat = _pack_3d_state(extract_articulated_3d_state(j76, lh21, rh21))
            st_tok = st_flat.reshape(-1, 2, 183).mean(dim=1).cpu().half()

            offset = 0
            for i, it in enumerate(items):
                s_len = it["length"] // 2
                l_len = int(txt["lengths"][i].item())
                cache["y"].append(y[i, :s_len].cpu().half())
                cache["state3d"].append(st_tok[offset : offset + s_len].clone())
                offset += s_len
                cache["text"].append(txt["tokens"][i, :l_len].cpu().half())
                cache["gt_frames"].append(int(it["length"]))
                cache["a4_pred_frames"].append(int(pred_frames[i].item()))
                cache["lang"].append(int(b.lang_ids[i].item()))
                cache["name"].append(it["key"][2])
                cache["texts"].append(it["text"])
            assert offset == len(st_tok)
            if (start // 32) % 60 == 0:
                print(f"prepare {split} {start}/{len(ds)} ({time.monotonic()-t0:.1f}s)", flush=True)
        atomic_torch_save(cache, args.out / f"{split}.pt")
        print(f"Saved {args.out / (split + '.pt')}: {len(ds)} clips in {time.monotonic()-t0:.1f}s", flush=True)


def cmd_fit_reader(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    set_seed(int(train["seed"]) + 11, True)

    _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
    labels_all = torch.tensor(classes, dtype=torch.long, device=dev)
    reader = ContrastiveLinearPathReader(
        text_dim=train["text"][0].shape[-1],
        latent_dim=96,
        bin_scales=(4, 8),
        embed_dim=256,
        hidden_dim=256,
        heads=4,
        dropout=0.15,
    ).to(dev)
    opt = torch.optim.AdamW(reader.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05)
    rng = np.random.default_rng(int(train["seed"]) + 11)
    n_tr, n_va = len(train["y"]), len(val["y"])

    def _eval_val_r1() -> float:
        reader.eval()
        ql, ml = [], []
        with torch.no_grad():
            for st in range(0, n_va, 64):
                ix = list(range(st, min(n_va, st + 64)))
                y, m, txt, tm, lg, _, _ = _collate(val, ix, dev)
                ql.append(reader.encode_text(txt, tm, lg))
                ml.append(reader.encode_motion_linear(y, m))
        qa, ma = torch.cat(ql, 0), torch.cat(ml, 0)
        sc = ma @ qa.T
        return float((sc.argmax(dim=1) == torch.arange(n_va, device=dev)).float().mean().item()) * 100.0

    best_r1 = -1.0
    best_sd = None
    t0 = time.monotonic()
    for step in range(args.steps):
        reader.train()
        opt.param_groups[0]["lr"] = 4e-4 * cosine_warmup_lr_factor(step, 200, args.steps, 0.05)
        idx = rng.choice(n_tr, size=min(128, n_tr), replace=False).tolist()
        y, m, txt, tm, lg, _, _ = _collate(train, idx, dev)
        opt.zero_grad(set_to_none=True)
        out = reader.contrastive_loss(y, m, txt, tm, lg, labels_all[idx])
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0 or step + 1 == args.steps:
            rfull = _eval_val_r1()
            print(f"reader step={step+1:4d} loss={out['loss'].item():.4f} val_R@1(full)={rfull:.2f}% ({time.monotonic()-t0:.1f}s)", flush=True)
            if rfull > best_r1:
                best_r1 = rfull
                best_sd = {k: v.detach().cpu().clone() for k, v in reader.state_dict().items()}

    assert best_sd is not None
    reader.load_state_dict(best_sd)
    reader.eval()
    fr, pr = [], []
    with torch.no_grad():
        for st in range(0, n_tr, 64):
            ix = list(range(st, min(n_tr, st + 64)))
            y, m, txt, tm, lg, _, _ = _collate(train, ix, dev)
            fr.append(reader.text_to_path_functional(txt, tm, lg).cpu())
            pr.append((multiscale_temporal_basis(m, reader.bin_scales) @ y).cpu())
    funcs_raw = torch.cat(fr, 0)
    pooled_y = torch.cat(pr, 0)
    gain = reader.calibrate_margin_gain(funcs_raw, pooled_y)
    atomic_torch_save(
        {
            "reader": reader.state_dict(),
            "functionals": (funcs_raw * gain).half(),
            "bin_scales": reader.bin_scales,
            "stats": train["stats"],
            "names": train["name"],
            "val_r1_full": best_r1,
            "margin_gain": gain,
        },
        args.folder / "contrastive_reader.pt",
    )
    print(f"Saved contrastive_reader.pt | val_R@1={best_r1:.2f}% | gain={gain:.4f}", flush=True)


def cmd_fit_pose3d_reader(args: argparse.Namespace) -> None:
    """Fit train-only ContrastiveLinearPathReader directly on standardized 183-D 3D SMPL-X states.

    Evaluating semantic alignment in 3D physical joint space AFTER codec.decode + SMPL-X FK
    makes latent-decoder co-adaptation shortcuts mathematically impossible!
    """
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    set_seed(int(train["seed"]) + 29, True)

    s3_cat = torch.cat([s.float() for s in train["state3d"]], dim=0)
    s3_mean = s3_cat.mean(dim=0)
    s3_std = s3_cat.std(dim=0).clamp_min(1e-3)
    s3_mean_dev = s3_mean.to(dev)
    s3_std_dev = s3_std.to(dev)

    _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
    labels_all = torch.tensor(classes, dtype=torch.long, device=dev)
    reader = ContrastiveLinearPathReader(
        text_dim=train["text"][0].shape[-1],
        latent_dim=183,
        bin_scales=(4, 8),
        embed_dim=256,
        hidden_dim=256,
        heads=4,
        dropout=0.15,
    ).to(dev)
    opt = torch.optim.AdamW(reader.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05)
    rng = np.random.default_rng(int(train["seed"]) + 29)
    n_tr, n_va = len(train["y"]), len(val["y"])

    def _eval_val_r1() -> float:
        reader.eval()
        ql, ml = [], []
        with torch.no_grad():
            for st in range(0, n_va, 64):
                ix = list(range(st, min(n_va, st + 64)))
                _, m, txt, tm, lg, s3, _ = _collate(val, ix, dev)
                s3n = ((s3 - s3_mean_dev) / s3_std_dev) * m.float().unsqueeze(-1)
                ql.append(reader.encode_text(txt, tm, lg))
                ml.append(reader.encode_motion_linear(s3n, m))
        qa, ma = torch.cat(ql, 0), torch.cat(ml, 0)
        sc = ma @ qa.T
        return float((sc.argmax(dim=1) == torch.arange(n_va, device=dev)).float().mean().item()) * 100.0

    best_r1 = -1.0
    best_sd = None
    t0 = time.monotonic()
    for step in range(args.steps):
        reader.train()
        opt.param_groups[0]["lr"] = 4e-4 * cosine_warmup_lr_factor(step, 200, args.steps, 0.05)
        idx = rng.choice(n_tr, size=min(128, n_tr), replace=False).tolist()
        _, m, txt, tm, lg, s3, _ = _collate(train, idx, dev)
        s3n = ((s3 - s3_mean_dev) / s3_std_dev) * m.float().unsqueeze(-1)
        opt.zero_grad(set_to_none=True)
        out = reader.contrastive_loss(s3n, m, txt, tm, lg, labels_all[idx])
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0 or step + 1 == args.steps:
            rfull = _eval_val_r1()
            print(
                f"pose3d-reader step={step+1:4d} loss={out['loss'].item():.4f} "
                f"val_R@1(full)={rfull:.2f}% ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            if rfull > best_r1:
                best_r1 = rfull
                best_sd = {k: v.detach().cpu().clone() for k, v in reader.state_dict().items()}

    assert best_sd is not None
    reader.load_state_dict(best_sd)
    reader.eval()
    fr, pr = [], []
    with torch.no_grad():
        for st in range(0, n_tr, 64):
            ix = list(range(st, min(n_tr, st + 64)))
            _, m, txt, tm, lg, s3, _ = _collate(train, ix, dev)
            s3n = ((s3 - s3_mean_dev) / s3_std_dev) * m.float().unsqueeze(-1)
            fr.append(reader.text_to_path_functional(txt, tm, lg).cpu())
            pr.append((multiscale_temporal_basis(m, reader.bin_scales) @ s3n).cpu())
    funcs_raw = torch.cat(fr, 0)
    pooled_s3 = torch.cat(pr, 0)
    gain = reader.calibrate_margin_gain(funcs_raw, pooled_s3)
    atomic_torch_save(
        {
            "reader": reader.state_dict(),
            "functionals": (funcs_raw * gain).half(),
            "bin_scales": reader.bin_scales,
            "s3_mean": s3_mean.cpu(),
            "s3_std": s3_std.cpu(),
            "stats": train["stats"],
            "names": train["name"],
            "val_r1_full": best_r1,
            "margin_gain": gain,
            "space": "pose3d_183",
        },
        args.folder / "pose3d_reader.pt",
    )
    print(f"Saved pose3d_reader.pt | val_R@1={best_r1:.2f}% | gain={gain:.4f}", flush=True)


def cmd_train_stage1(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    seed = int(train["seed"])
    set_seed(seed, True)

    y_all = torch.cat(train["y"], dim=0)
    s3_all = torch.cat(train["state3d"], dim=0)
    b_all, h_all = _extract_readout_points(s3_all)
    readouts = fit_articulator_readouts(y_all, b_all, h_all)
    readouts_dev = {k: tuple(t.to(dev) for t in v) for k, v in readouts.items()}

    arch = {
        "text_dim": int(train["text"][0].shape[-1]),
        "width": args.width,
        "heads": args.heads,
        "layers": args.layers,
        "text_layers": args.text_layers,
        "dropout": args.dropout,
        "text_token_drop": args.text_token_drop,
        "latent_dim": 96,
    }
    tr = PropFlowTransducer(**arch).to(dev)
    flow_arch = {
        "llm_dim": args.width,
        "latent_dim": 96,
        "width": args.width,
        "heads": args.heads,
        "layers": args.flow_layers,
        "dropout": 0.12,
        "sigma_body": args.sigma_body,
        "sigma_hand": args.sigma_hand,
    }
    fl = build_propflow_flow_head(
        width=args.width,
        heads=args.heads,
        layers=args.flow_layers,
        dropout=0.12,
        sigma_body=args.sigma_body,
        sigma_hand=args.sigma_hand,
    ).to(dev)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)

    n_tr_p = sum(p.numel() for p in tr.parameters())
    n_fl_p = sum(p.numel() for p in fl.parameters())
    print(f"PropFlow-Sign Stage 1 params={(n_tr_p+n_fl_p)/1e6:.2f}M (tr={n_tr_p/1e6:.2f}M, flow={n_fl_p/1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(
        list(tr.parameters()) + list(fl.parameters()),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        fused=(dev.type == "cuda"),
    )

    rng = np.random.default_rng(seed)
    lengths = np.asarray([len(v) for v in train["y"]])
    n_va = len(val["y"])
    gt_v = np.asarray(val["gt_frames"], dtype=np.float32)

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float, float]:
        ema_tr.module.eval()
        ema_fl.module.eval()
        tot_pos = tot_geo = tot_flw = 0.0
        pf_list = []
        for st in range(0, n_va, 48):
            ix = list(range(st, min(n_va, st + 48)))
            y, mmask, txt, tmask, lg, s3, _ = _collate(val, ix, dev)
            bp, hp = _extract_readout_points(s3)
            h_t, _ = ema_tr.module.encode_text(txt, tmask, lg)
            pf, psi = ema_tr.module.duration_field.predict_frames(h_t, tmask, lg, stride=2)
            pf_list.append(pf.cpu().numpy())
            out = ema_tr.module.decode_states(h_t, tmask, lg, mmask, text_phase=psi)
            ao = anchor_latent_objective(out["mu_anchor"], y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
            tot_pos += ao["pos"].item() * len(ix)
            tot_geo += ao["geo"].item() * len(ix)
            g = torch.Generator(device=dev).manual_seed(seed + st)
            noise = torch.randn(y.shape, device=dev, generator=g)
            yr = ema_fl.module.sample_rollout(out["z_kin"], out["mu_anchor"], mmask, noise=noise, steps=4, use_feedback=False)
            fo = anchor_latent_objective(yr, y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
            tot_flw += (fo["pos"].item() + 0.65 * fo["geo"].item()) * len(ix)
        mae = float(np.abs(np.concatenate(pf_list).astype(np.float32) - gt_v).mean())
        return tot_pos / n_va, tot_geo / n_va, tot_flw / n_va, mae

    best = float("inf")
    t0 = time.monotonic()
    for step in range(args.steps):
        if step % 8 == 0:
            ids = rng.integers(len(lengths), size=args.batch * 8)
            groups = ids[lengths[ids].argsort()].reshape(8, -1)
            rng.shuffle(groups)
        idx = groups[step % 8].tolist()

        tr.train()
        fl.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, 300, args.steps, 0.05)
        opt.zero_grad(set_to_none=True)

        y, mmask, txt, tmask, lg, s3, y_lens = _collate(train, idx, dev)
        bp, hp = _extract_readout_points(s3)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_t, dur_out = tr.encode_text(txt, tmask, lg)
            st_out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=dur_out["psi"].detach())
        loss_dur = ElasticDurationField.compute_loss(dur_out, y_lens, tmask)
        anc_out = anchor_latent_objective(st_out["mu_anchor"], y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
        sf_out = articulated_self_flow_loss(
            fl,
            ema_fl.module,
            y,
            st_out["z_kin"],
            st_out["mu_anchor"],
            mmask,
            p_asym=args.p_asym,
            rep_weight=args.rep_weight,
        )
        loss = anc_out["total"] + args.dur_weight * loss_dur + sf_out["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(tr.parameters()) + list(fl.parameters()), 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vp, vg, vf, vmae = _eval_val()
            score = 0.5 * (vp + 0.65 * vg) + 0.5 * vf
            print(
                f"pf-s1 step={step+1:4d} pos={anc_out['pos'].item():.4f} flw={sf_out['x1'].item():.4f} "
                f"| val_pos={vp:.4f} val_geo={vg:.4f} val_flw={vf:.4f} val_MAE={vmae:.2f}f best={min(best, score):.4f} "
                f"({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            if score < best:
                best = score
                atomic_torch_save(
                    {
                        "transducer": ema_tr.module.state_dict(),
                        "flow_head": ema_fl.module.state_dict(),
                        "arch": arch,
                        "flow_arch": flow_arch,
                        "readouts": {k: tuple(t.cpu() for t in v) for k, v in readouts.items()},
                        "stats": train["stats"],
                        "seed": seed,
                        "step": step + 1,
                        "val_score": score,
                        "val_mae_frames": vmae,
                    },
                    args.folder / f"{args.out_name}.pt",
                )


def cmd_train_stage2(args: argparse.Namespace) -> None:
    """Wide-Band Unbiased 3D Soft-DTW Rollout + 3D Proprioceptive Feedback + Continuous Decoder Co-Adaptation."""
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    ck = torch.load(args.folder / f"{args.init}.pt", map_location="cpu", weights_only=True)
    a4_state = torch.load(args.a4 / "checkpoints/model.pt", map_location="cpu", weights_only=True)
    seed = int(ck["seed"]) + 137
    set_seed(seed, True)

    codec = build_codec(a4_state["hparams"]["codec"]).to(dev).eval()
    codec.load_state_dict(a4_state["codec"], strict=True)
    codec.requires_grad_(False)
    frozen_codec = None
    dec_params: list[torch.nn.Parameter] = []
    if args.coadapt_decoder:
        frozen_codec = copy.deepcopy(codec).eval()
        frozen_codec.requires_grad_(False)
        for n, p in codec.named_parameters():
            if n.startswith(("dec_", "readout")):
                p.requires_grad_(True)
                dec_params.append(p)
        print(f"Continuous Decoder Co-Adaptation enabled: {sum(p.numel() for p in dec_params)/1e6:.2f}M params", flush=True)
    ema_dec = ModelEMA(codec, decay=0.995) if dec_params else None

    scale = LatentStandardizer(dim=codec.latent_dim).to(dev)
    scale.load_state_dict(a4_state["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tr = PropFlowTransducer(**ck["arch"]).to(dev)
    tr.load_state_dict(ck["transducer"], strict=True)
    tr.duration_field.requires_grad_(False)  # keep Stage-1 optimal Elastic Duration locked!
    fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev)
    fl.load_state_dict(ck["flow_head"], strict=True)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)

    # Train-only ContrastiveLinearPathReader functionals (supports either latent 96-D or 3D physical 183-D space!)
    use_sem = args.semantic_weight > 0.0 and args.reader_ckpt is not None
    funcs_all = labels_all = val_funcs_sub = val_labels_sub = None
    s3_mean_dev = s3_std_dev = None
    reader_space = "latent_96"
    bin_scales = (4, 8)
    val_sub = np.linspace(0, len(val["y"]) - 1, min(144, len(val["y"])), dtype=int).tolist()
    if use_sem:
        r_ck = torch.load(args.reader_ckpt, map_location="cpu", weights_only=True)
        assert r_ck["names"] == train["name"] and r_ck["stats"] == train["stats"]
        reader_space = str(r_ck.get("space", "latent_96"))
        funcs_all = r_ck["functionals"].to(dev)
        bin_scales = tuple(r_ck["bin_scales"])
        if reader_space == "pose3d_183":
            s3_mean_dev = r_ck["s3_mean"].to(dev).float()
            s3_std_dev = r_ck["s3_std"].to(dev).float()
        _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
        labels_all = torch.tensor(classes, dtype=torch.long, device=dev)

        r_dim = 183 if reader_space == "pose3d_183" else 96
        reader = ContrastiveLinearPathReader(
            text_dim=val["text"][0].shape[-1],
            latent_dim=r_dim,
            bin_scales=bin_scales,
            embed_dim=256,
            hidden_dim=256,
            heads=4,
            dropout=0.15,
        ).to(dev).eval()
        reader.load_state_dict(r_ck["reader"], strict=True)
        gain = float(r_ck["margin_gain"])
        vf_rows = []
        with torch.no_grad():
            for st_i in range(0, len(val_sub), 48):
                ix = val_sub[st_i : st_i + 48]
                _, _, txt_v, tm_v, lg_v, _, _ = _collate(val, ix, dev)
                vf_rows.append((reader.text_to_path_functional(txt_v, tm_v, lg_v) * gain).half())
        val_funcs_sub = torch.cat(vf_rows, dim=0)
        _, vcls = np.unique([normalize_sentence_text(val["texts"][i]) for i in val_sub], return_inverse=True)
        val_labels_sub = torch.tensor(vcls, dtype=torch.long, device=dev)
        del reader
        print(f"Loaded semantic reader ({reader_space}) from {args.reader_ckpt}", flush=True)

    main_params = [p for p in tr.parameters() if p.requires_grad] + list(fl.parameters())
    pgroups = [{"params": main_params, "lr": args.lr, "weight_decay": 0.04}]
    if dec_params:
        pgroups.append({"params": dec_params, "lr": args.dec_lr, "weight_decay": 0.02})
    opt = torch.optim.AdamW(pgroups, betas=(0.9, 0.95), fused=(dev.type == "cuda"))

    rng = np.random.default_rng(seed)
    lengths = np.asarray([len(v) for v in train["y"]])

    @torch.no_grad()
    def _val_rollout_score() -> tuple[float, float, float]:
        ema_tr.module.eval()
        ema_fl.module.eval()
        eval_codec = ema_dec.module if ema_dec is not None else codec
        eval_codec.eval()
        g = torch.Generator(device=dev).manual_seed(seed + 777)
        tot_dtw = tot_dyn = tot_sem = 0.0
        cnt = 0
        for st_i in range(0, len(val_sub), 12):
            ix = val_sub[st_i : st_i + 12]
            y_v, m_v, txt_v, tm_v, lg_v, s3_v, _ = _collate(val, ix, dev)
            gt_v = _unpack_3d_state(s3_v)
            h_tv, dur_v = ema_tr.module.encode_text(txt_v, tm_v, lg_v)
            st_v = ema_tr.module.decode_states(h_tv, tm_v, lg_v, m_v, text_phase=dur_v["psi"])
            noise_v = torch.randn(y_v.shape, device=dev, generator=g)
            y_r = ema_fl.module.sample_rollout(
                st_v["z_kin"],
                st_v["mu_anchor"],
                m_v,
                noise=noise_v,
                steps=args.steps_ode,
                sigma_body=args.sigma_body,
                sigma_hand=args.sigma_hand,
                codec=eval_codec,
                scale=scale,
                fk=fk,
                use_feedback=not args.no_feedback,
                detach_feedback=True,
            )
            r3d = rollout_3d_phonological_loss(
                y_r,
                y_v,
                gt_v,
                m_v,
                eval_codec,
                scale,
                fk,
                phase_offset=0,
                band=args.band,
                w_body=args.w_body,
                w_hand=args.w_hand,
                direct_weight=args.direct_weight,
                handshape_weight=args.handshape_weight,
                dynamics_weight=args.dynamics_weight,
                latent_anchor_weight=args.lat_anchor_weight,
            )
            tot_dtw += float(r3d["soft_dtw"].item()) * len(ix)
            tot_dyn += float(r3d["dynamics"].item()) * len(ix)
            if val_funcs_sub is not None and val_labels_sub is not None:
                if reader_space == "pose3d_183" and s3_mean_dev is not None and s3_std_dev is not None:
                    sem_in_v = ((_pack_3d_state(r3d["pred_state"]) - s3_mean_dev) / s3_std_dev) * m_v.float().unsqueeze(-1)
                else:
                    sem_in_v = y_r
                sv = rollout_semantic_margin_loss(
                    sem_in_v,
                    m_v,
                    val_funcs_sub[st_i : st_i + len(ix)],
                    val_labels_sub[st_i : st_i + len(ix)],
                    val_funcs_sub,
                    val_labels_sub,
                    bin_scales=bin_scales,
                    top_k_neg=8,
                    margin=args.semantic_margin,
                )
                tot_sem += float(sv["loss"].item()) * len(ix)
            cnt += len(ix)
        return tot_dtw / max(1, cnt), tot_dyn / max(1, cnt), tot_sem / max(1, cnt)

    best_val = float("inf")
    best_step = 0
    best_tr = copy.deepcopy(ema_tr.module.state_dict())
    best_fl = copy.deepcopy(ema_fl.module.state_dict())
    best_dec = (
        {k: v.detach().cpu().clone() for k, v in ema_dec.module.state_dict().items() if k.startswith(("dec_", "readout"))}
        if ema_dec is not None
        else None
    )
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        tr.train()
        fl.train()
        codec.eval()
        fac = cosine_warmup_lr_factor(step, 80, args.steps, 0.10)
        opt.param_groups[0]["lr"] = args.lr * fac
        if dec_params:
            opt.param_groups[1]["lr"] = args.dec_lr * fac

        opt.zero_grad(set_to_none=True)
        sdtw_acc = hs_acc = dyn_acc = sem_val = 0.0
        for _ in range(accum):
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = rng.integers(8)
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, mmask, txt, tmask, lg, s3, _ = _collate(train, idx, dev)
            gt_state = _unpack_3d_state(s3)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                h_t, dur_out = tr.encode_text(txt, tmask, lg)
                st_out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=dur_out["psi"].detach())

            y_roll = fl.sample_rollout(
                st_out["z_kin"],
                st_out["mu_anchor"],
                mmask,
                steps=args.steps_ode,
                sigma_body=args.sigma_body,
                sigma_hand=args.sigma_hand,
                codec=codec,
                scale=scale,
                fk=fk,
                use_feedback=not args.no_feedback,
                detach_feedback=True,
            )
            r3d = rollout_3d_phonological_loss(
                y_roll,
                y,
                gt_state,
                mmask,
                codec,
                scale,
                fk,
                phase_offset=step % 2,
                band=args.band,
                w_body=args.w_body,
                w_hand=args.w_hand,
                direct_weight=args.direct_weight,
                handshape_weight=args.handshape_weight,
                dynamics_weight=args.dynamics_weight,
                latent_anchor_weight=args.lat_anchor_weight,
            )
            loss = r3d["total"]
            if args.anc_weight > 0.0:
                loss = loss + args.anc_weight * anchor_latent_objective(st_out["mu_anchor"], y, mmask)["total"]
            if args.sf_weight > 0.0:
                sf_loss = articulated_self_flow_loss(
                    fl, ema_fl.module, y, st_out["z_kin"], st_out["mu_anchor"], mmask, p_asym=args.p_asym, rep_weight=0.08
                )["total"]
                loss = loss + args.sf_weight * sf_loss

            if frozen_codec is not None:
                z_gt = scale.inverse(y, mmask)
                with torch.no_grad():
                    pose_ref = frozen_codec.decode(z_gt, mmask).float()
                pose_adapt = codec.decode(z_gt, mmask).float()
                fmask = mmask.repeat_interleave(int(codec.stride), dim=1).float().unsqueeze(-1)
                loss_rec = (F.smooth_l1_loss(pose_adapt, pose_ref, beta=0.1, reduction="none") * fmask).sum() / (
                    fmask.sum() * 133.0
                ).clamp_min(1.0)
                loss = loss + args.rec_anchor_weight * loss_rec

            if use_sem and funcs_all is not None and labels_all is not None:
                if reader_space == "pose3d_183" and s3_mean_dev is not None and s3_std_dev is not None:
                    sem_in = ((_pack_3d_state(r3d["pred_state"]) - s3_mean_dev) / s3_std_dev) * mmask.float().unsqueeze(-1)
                else:
                    sem_in = y_roll
                sem_out = rollout_semantic_margin_loss(
                    sem_in,
                    mmask,
                    funcs_all[idx],
                    labels_all[idx],
                    funcs_all,
                    labels_all,
                    bin_scales=bin_scales,
                    top_k_neg=8,
                    margin=args.semantic_margin,
                )
                loss = loss + args.semantic_weight * sem_out["loss"]
                sem_val += float(sem_out["loss"].item()) / accum

            (loss / accum).backward()
            sdtw_acc += float(r3d["soft_dtw"].item()) / accum
            hs_acc += float(r3d["handshape"].item()) / accum
            dyn_acc += float(r3d["dynamics"].item()) / accum

        torch.nn.utils.clip_grad_norm_(main_params + dec_params, 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)
        if ema_dec is not None:
            ema_dec.update(codec)

        if step == 0 or (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vdtw, vdyn, vsem = _val_rollout_score()
            vscore = vdtw + 0.35 * vdyn + (args.val_sem_weight * vsem if val_funcs_sub is not None else 0.0)
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                best_tr = {k: v.detach().cpu().clone() for k, v in ema_tr.module.state_dict().items()}
                best_fl = {k: v.detach().cpu().clone() for k, v in ema_fl.module.state_dict().items()}
                if ema_dec is not None:
                    best_dec = {
                        k: v.detach().cpu().clone()
                        for k, v in ema_dec.module.state_dict().items()
                        if k.startswith(("dec_", "readout"))
                    }
            print(
                f"pf-s2 step={step+1:4d} sdtw={sdtw_acc:.4f} hs={hs_acc:.4f} dyn={dyn_acc:.4f} sem={sem_val:.4f} "
                f"| val_sdtw={vdtw:.4f} val_dyn={vdyn:.4f} val_sem={vsem:.4f} best={best_val:.4f}@{best_step} "
                f"({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    out_ck = dict(ck)
    out_ck.update(
        transducer=best_tr,
        flow_head=best_fl,
        decoder=best_dec,
        stage2_steps=args.steps,
        selected_step=best_step,
        val_rollout_score=best_val,
        band=args.band,
        coadapt_decoder=bool(args.coadapt_decoder),
    )
    atomic_torch_save(out_ck, args.folder / f"{args.out_name}.pt")
    print(f"Saved {args.folder / (args.out_name + '.pt')} (best step {best_step})", flush=True)


@torch.no_grad()
def cmd_eval_val(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    ck = torch.load(args.folder / f"{args.arm}.pt", map_location="cpu", weights_only=True)
    a4_state = torch.load(args.a4 / "checkpoints/model.pt", map_location="cpu", weights_only=True)
    cfg = yaml.safe_load((args.a4 / "config.yaml").read_text())

    codec = build_codec(a4_state["hparams"]["codec"]).to(dev).eval()
    codec.load_state_dict(a4_state["codec"], strict=True)
    if ck.get("decoder") is not None:
        codec.load_state_dict(ck["decoder"], strict=False)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev)
    scale.load_state_dict(a4_state["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval() if (args.mode == "flow" and not args.no_feedback) else None

    tr = PropFlowTransducer(**ck["arch"]).to(dev).eval()
    tr.load_state_dict(ck["transducer"], strict=True)
    fl = None
    if args.mode == "flow":
        fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev).eval()
        fl.load_state_dict(ck["flow_head"], strict=True)

    n_val = len(val["name"])
    src = val.get("src", "phoenix")
    seed = int(ck.get("seed", 0))
    preds: list[np.ndarray] = []
    used_frames: list[int] = []

    for st in range(0, n_val, 32):
        ix = list(range(st, min(n_val, st + 32)))
        _, _, txt, tmask, lg, _, _ = _collate(val, ix, dev)
        h_t, _ = tr.encode_text(txt, tmask, lg)
        el_f, psi = tr.duration_field.predict_frames(h_t, tmask, lg, stride=int(codec.stride))
        if args.use_a4_duration:
            frames = torch.tensor([val["a4_pred_frames"][i] for i in ix], dtype=torch.long, device=dev)
        else:
            frames = el_f
        used_frames.extend(frames.cpu().tolist())
        tok_lens = (frames // int(codec.stride)).clamp_min(2)
        mmask = torch.arange(int(tok_lens.max()), device=dev)[None] < tok_lens[:, None]
        out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=psi)

        if args.mode == "anchor" or fl is None:
            y = out["mu_anchor"]
        else:
            noises = []
            for idx_i, ln in zip(ix, tok_lens.tolist(), strict=True):
                g = torch.Generator().manual_seed(stable_sample_seed(f"{src}:{val['name'][idx_i]}", seed, args.draw))
                noises.append(torch.randn(ln, 96, generator=g))
            noise = pad_sequence(noises, batch_first=True).to(dev)
            y = fl.sample_rollout(
                out["z_kin"],
                out["mu_anchor"],
                mmask,
                noise=noise,
                steps=args.steps_ode,
                sigma_body=args.sigma_body,
                sigma_hand=args.sigma_hand,
                vel_scale=args.vel_scale,
                codec=codec,
                scale=scale,
                fk=fk,
                use_feedback=not args.no_feedback,
                detach_feedback=True,
            )
        poses = codec.decode(scale.inverse(y, mmask), mmask).float().cpu().numpy()
        for row, nf in zip(poses, frames.tolist(), strict=True):
            preds.append(row[:nf].copy())

    tag = args.tag or f"{args.arm}_{args.mode}"
    npz_path = args.folder / f"{tag}.npz"
    np.savez(npz_path, **dict(zip(val["name"], preds, strict=True)))

    sp_val = load_sign_smplx_split(cfg, "val")
    targets = [sp_val.targets[i] for i in range(len(sp_val.inputs))]
    metrics_list = [
        "soke_dtw_jpe_body",
        "soke_dtw_jpe_hand",
        "soke_dtw_jpe_all",
        "soke_dtw_pa_jpe_body",
        "soke_dtw_pa_jpe_body_ua",
        "soke_dtw_pa_jpe_hand",
        "soke_speed_ratio_body",
        "soke_speed_ratio_hand",
        "soke_accel_ratio_body",
        "soke_accel_ratio_hand",
    ]
    scores = evaluate(preds, targets, metrics_list)
    gt_f = np.asarray([len(t) for t in targets], dtype=np.float32)
    uf = np.asarray(used_frames, dtype=np.float32)
    scores["dur_mae_frames"] = float(np.abs(uf - gt_f).mean())
    scores["dur_len_ratio"] = float(uf.mean() / gt_f.mean())

    siclip_out = args.folder / f"{tag}_siclip.json"
    corpus_key = {"phoenix_smplx": "phoenix", "csl_smplx": "csl", "how2sign_smplx_soke": "how2sign"}[
        cfg["data"]["name"]
    ]
    subprocess.run(
        [
            "third_party/MaDiS/.venv/bin/python",
            "configs/experiments/morae_slp/score_ssl_siclip.py",
            "--corpus",
            corpus_key,
            "--archive",
            f"{tag}={npz_path}",
            "--output",
            str(siclip_out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    clip_json = json.loads(siclip_out.read_text())
    scores.update(clip_json["scores"][tag]["recall"])
    if not args.keep_npz:
        npz_path.unlink(missing_ok=True)
        siclip_out.unlink(missing_ok=True)

    res_path = args.folder / f"{tag}_val_metrics.json"
    res_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"[{tag}] " + json.dumps(scores, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("a4", type=Path)
    p1.add_argument("out", type=Path)

    p2 = sub.add_parser("fit-reader")
    p2.add_argument("folder", type=Path)
    p2.add_argument("--steps", type=int, default=2400)

    p2b = sub.add_parser("fit-pose3d-reader")
    p2b.add_argument("folder", type=Path)
    p2b.add_argument("--steps", type=int, default=2400)

    p3 = sub.add_parser("train-stage1")
    p3.add_argument("folder", type=Path)
    p3.add_argument("--out-name", default="s1_pf")
    p3.add_argument("--steps", type=int, default=4000)
    p3.add_argument("--batch", type=int, default=48)
    p3.add_argument("--interval", type=int, default=400)
    p3.add_argument("--lr", type=float, default=3e-4)
    p3.add_argument("--width", type=int, default=320)
    p3.add_argument("--heads", type=int, default=8)
    p3.add_argument("--layers", type=int, default=4)
    p3.add_argument("--text-layers", type=int, default=2)
    p3.add_argument("--flow-layers", type=int, default=4)
    p3.add_argument("--dropout", type=float, default=0.18)
    p3.add_argument("--text-token-drop", type=float, default=0.12)
    p3.add_argument("--sigma-body", type=float, default=0.28)
    p3.add_argument("--sigma-hand", type=float, default=0.55)
    p3.add_argument("--dur-weight", type=float, default=0.15)
    p3.add_argument("--p-asym", type=float, default=0.35)
    p3.add_argument("--rep-weight", type=float, default=0.15)

    p4 = sub.add_parser("train-stage2")
    p4.add_argument("folder", type=Path)
    p4.add_argument("a4", type=Path)
    p4.add_argument("--init", default="s1_pf")
    p4.add_argument("--out-name", default="s2_pf_3d")
    p4.add_argument("--reader-ckpt", type=Path, default=None)
    p4.add_argument("--steps", type=int, default=2000)
    p4.add_argument("--batch", type=int, default=8)
    p4.add_argument("--grad-accum", type=int, default=2)
    p4.add_argument("--interval", type=int, default=200)
    p4.add_argument("--lr", type=float, default=1.2e-4)
    p4.add_argument("--dec-lr", type=float, default=3e-5)
    p4.add_argument("--steps-ode", type=int, default=4)
    p4.add_argument("--sigma-body", type=float, default=0.25)
    p4.add_argument("--sigma-hand", type=float, default=0.50)
    p4.add_argument("--band", type=int, default=18)
    p4.add_argument("--w-body", type=float, default=0.40)
    p4.add_argument("--w-hand", type=float, default=0.44)
    p4.add_argument("--direct-weight", type=float, default=0.0)
    p4.add_argument("--anc-weight", type=float, default=0.04)
    p4.add_argument("--sf-weight", type=float, default=0.08)
    p4.add_argument("--lat-anchor-weight", type=float, default=0.04)
    p4.add_argument("--handshape-weight", type=float, default=0.25)
    p4.add_argument("--dynamics-weight", type=float, default=0.60)
    p4.add_argument("--semantic-weight", type=float, default=0.25)
    p4.add_argument("--val-sem-weight", type=float, default=0.25)
    p4.add_argument("--semantic-margin", type=float, default=2.0)
    p4.add_argument("--p-asym", type=float, default=0.35)
    p4.add_argument("--rec-anchor-weight", type=float, default=1.5)
    p4.add_argument("--coadapt-decoder", action="store_true")
    p4.add_argument("--no-feedback", action="store_true")

    p5 = sub.add_parser("eval-val")
    p5.add_argument("folder", type=Path)
    p5.add_argument("a4", type=Path)
    p5.add_argument("--arm", required=True)
    p5.add_argument("--mode", choices=["anchor", "flow"], default="flow")
    p5.add_argument("--steps-ode", type=int, default=4)
    p5.add_argument("--sigma-body", type=float, default=0.25)
    p5.add_argument("--sigma-hand", type=float, default=0.50)
    p5.add_argument("--vel-scale", type=float, default=1.0)
    p5.add_argument("--draw", type=int, default=0)
    p5.add_argument("--use-a4-duration", action="store_true")
    p5.add_argument("--no-feedback", action="store_true")
    p5.add_argument("--tag", default=None)
    p5.add_argument("--keep-npz", action="store_true")

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "fit-reader":
        cmd_fit_reader(args)
    elif args.cmd == "fit-pose3d-reader":
        cmd_fit_pose3d_reader(args)
    elif args.cmd == "train-stage1":
        cmd_train_stage1(args)
    elif args.cmd == "train-stage2":
        cmd_train_stage2(args)
    elif args.cmd == "eval-val":
        cmd_eval_val(args)


if __name__ == "__main__":
    main()
