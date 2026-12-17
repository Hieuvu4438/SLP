"""Controlled research loop driver for Articulated Semantic-Bridge Path Field (BridgePathField).

Stages (strictly train/val only; zero test access):
  1. prepare      : Cache frozen A4 latents, mBART text tokens, predicted lengths, and exact
                    3D articulated states (12 body + 2x21 hands + 5 wrist rels + 2 palm normals).
  2. fit-reader   : Train train-only Nonlinear-Text / Linear-Path Contrastive Functional Reader.
  3. train-moment : Stage 1 distributional pre-fit (mean + 3D body/hand readouts + multi-lag moments).
  4. train-risk   : Stage 2 end-to-end 1-pass 3D Articulated Banded Soft-DTW Divergence +
                    multi-scale kinematics + Exact Analytical Gaussian Semantic Shortfall.
  5. eval-val     : Evaluate full val split (SOKE DTW-JPE/PA-JPE/Speed/Accel + independent SiCLIP).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor
import yaml
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.data import (
    MotionClipDataset,
    collate_motion_clips,
    masked_text_mean,
    normalize_sentence_text,
)
from methods.motion_alignment.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.method import Method
from methods.motion_alignment.models.bridge_path import (
    BridgePathField,
    bridge_moment_objective,
    condition_articulator_bridge,
    fit_articulator_readouts,
)
from methods.motion_alignment.models.flow import stable_sample_seed
from methods.motion_alignment.models.semantic_reader import (
    ContrastiveLinearPathReader,
    exact_gaussian_semantic_shortfall,
    exact_gaussian_semantic_shortfall_global_bank,
    multiscale_temporal_basis,
)
from methods.motion_alignment.models.soft_dtw import (
    articulated_soft_dtw_divergence,
    extract_articulated_3d_state,
)
from methods.motion_alignment.training.optim import ModelEMA, atomic_torch_save, cosine_warmup_lr_factor
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed

# Compact 36-D hand sensor indices (2x6 key points: 5 fingertips + index MCP per hand)
_HAND_SENSOR_IDX = (4, 8, 12, 16, 20, 5)


def _pack_3d_state(state: dict[str, Tensor]) -> Tensor:
    """Pack articulated 3D state dict -> [N, 183] tensor (12+21+21+5+2 = 61 x 3)."""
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
    """Unpack [..., 183] tensor -> articulated 3D state dict."""
    lead = packed.shape[:-1]
    body = packed[..., 0:36].reshape(*lead, 12, 3)
    lhand = packed[..., 36:99].reshape(*lead, 21, 3)
    rhand = packed[..., 99:162].reshape(*lead, 21, 3)
    wrist = packed[..., 162:177].reshape(*lead, 5, 3)
    palm = packed[..., 177:183].reshape(*lead, 2, 3)
    return {"body": body, "lhand": lhand, "rhand": rhand, "wrist": wrist, "palm": palm}


def _extract_readout_points(packed: Tensor) -> tuple[Tensor, Tensor]:
    """Return (body_pts [..., 36], hand_pts [..., 36]) from packed [..., 183] state."""
    st = _unpack_3d_state(packed)
    body_pts = st["body"].flatten(-2)  # [..., 36]
    idx = list(_HAND_SENSOR_IDX)
    lh = st["lhand"][..., idx, :].flatten(-2)  # [..., 18]
    rh = st["rhand"][..., idx, :].flatten(-2)  # [..., 18]
    return body_pts, torch.cat([lh, rh], dim=-1)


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
            "name": [],
            "texts": [],
            "length": [],
            "lang": [],
            "state3d": [],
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
            # Compute exact 3D state for all valid frames, then pair-average to token rate (s=2)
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
                cache["length"].append(int(pred_frames[i].item()) // 2)
                cache["lang"].append(int(b.lang_ids[i].item()))
                cache["name"].append(it["key"][2])
                cache["texts"].append(it["text"])
            assert offset == len(st_tok)
            if (start // 32) % 50 == 0:
                print(f"prepare {split} {start}/{len(ds)} ({time.monotonic()-t0:.1f}s)", flush=True)
        atomic_torch_save(cache, args.out / f"{split}.pt")
        print(f"Saved {args.out / (split + '.pt')}: {len(ds)} clips in {time.monotonic()-t0:.1f}s", flush=True)


def _collate_cache(cache: dict, indices, dev: torch.device):
    ys = [cache["y"][i] for i in indices]
    ts = [cache["text"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    t_lens = torch.tensor([len(v) for v in ts], dtype=torch.long)
    m = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    tm = (torch.arange(int(t_lens.max()))[None] < t_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    text = pad_sequence(ts, batch_first=True).to(dev).float()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, m, text, tm, lang, state_packed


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
        latent_dim=train["y"][0].shape[-1],
        bin_scales=(4, 8),
        embed_dim=256,
        hidden_dim=256,
        heads=4,
        dropout=0.15,
    ).to(dev)
    opt = torch.optim.AdamW(reader.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05)
    rng = np.random.default_rng(int(train["seed"]) + 11)
    n_tr = len(train["y"])
    n_va = len(val["y"])

    def _eval_val_r1() -> tuple[float, float]:
        reader.eval()
        q_list, m_list = [], []
        with torch.no_grad():
            for st in range(0, n_va, 64):
                ix = list(range(st, min(n_va, st + 64)))
                y, m, txt, tm, lang, _ = _collate_cache(val, ix, dev)
                q_list.append(reader.encode_text(txt, tm, lang))
                m_list.append(reader.encode_motion_linear(y, m))
        q_all = torch.cat(q_list, dim=0)
        m_all = torch.cat(m_list, dim=0)
        # Evaluate in-batch R@1 (batch 45) & full-val R@1
        r1_45 = []
        for st in range(0, n_va, 45):
            sc = m_all[st : st + 45] @ q_all[st : st + 45].T
            r1_45.append((sc.argmax(dim=1) == torch.arange(len(sc), device=dev)).float().mean().item())
        full_sc = m_all @ q_all.T
        full_r1 = (full_sc.argmax(dim=1) == torch.arange(n_va, device=dev)).float().mean().item()
        return float(np.mean(r1_45)) * 100.0, float(full_r1) * 100.0

    best_r1 = -1.0
    best_state = None
    t0 = time.monotonic()
    for step in range(args.steps):
        reader.train()
        opt.param_groups[0]["lr"] = 4e-4 * cosine_warmup_lr_factor(step, 200, args.steps, 0.05)
        idx = rng.choice(n_tr, size=min(args.batch, n_tr), replace=False).tolist()
        y, m, txt, tm, lang, _ = _collate_cache(train, idx, dev)
        opt.zero_grad(set_to_none=True)
        out = reader.contrastive_loss(y, m, txt, tm, lang, labels_all[idx])
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0 or step + 1 == args.steps:
            r45, rfull = _eval_val_r1()
            print(
                f"reader step={step+1:4d} loss={out['loss'].item():.4f} tr_acc={out['acc'].item()*100:.1f}% "
                f"val_R@1(b45)={r45:.2f}% val_R@1(full)={rfull:.2f}% ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            if rfull > best_r1:
                best_r1 = rfull
                best_state = {k: v.detach().cpu().clone() for k, v in reader.state_dict().items()}

    assert best_state is not None
    reader.load_state_dict(best_state)
    reader.eval()
    # Precompute & calibrate train functionals F_phi(c)
    f_rows, p_rows = [], []
    with torch.no_grad():
        for st in range(0, n_tr, 64):
            ix = list(range(st, min(n_tr, st + 64)))
            y, m, txt, tm, lang, _ = _collate_cache(train, ix, dev)
            f_rows.append(reader.text_to_path_functional(txt, tm, lang).cpu())
            p_rows.append((multiscale_temporal_basis(m, reader.bin_scales) @ y).cpu())
    funcs_raw = torch.cat(f_rows, dim=0)
    pooled_y = torch.cat(p_rows, dim=0)
    gain = reader.calibrate_margin_gain(funcs_raw, pooled_y)
    funcs_cal = funcs_raw * gain
    atomic_torch_save(
        {
            "reader": reader.state_dict(),
            "functionals": funcs_cal.half(),
            "bin_scales": reader.bin_scales,
            "stats": train["stats"],
            "names": train["name"],
            "val_r1_full": best_r1,
            "margin_gain": gain,
        },
        args.folder / "contrastive_reader.pt",
    )
    print(f"Saved contrastive_reader.pt | best val_R@1(full)={best_r1:.2f}% | gain={gain:.4f}", flush=True)


def cmd_train_moment(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    seed = int(train["seed"])
    set_seed(seed, True)

    # Fit exact train-only body (36D) and hand (36D) affine physical readouts
    y_all = torch.cat(train["y"], dim=0)
    s3_all = torch.cat(train["state3d"], dim=0)
    b_all, h_all = _extract_readout_points(s3_all)
    readouts = fit_articulator_readouts(y_all, b_all, h_all)
    readouts_dev = {k: tuple(t.to(dev) for t in v) for k, v in readouts.items()}

    net = BridgePathField(
        text_dim=train["text"][0].shape[-1],
        width=args.width,
        heads=args.heads,
        layers=args.layers,
        text_layers=args.text_layers,
        k_global=8,
        k_local=4,
        radius=14,
        dropout=args.dropout,
        text_token_drop=args.text_token_drop,
    ).to(dev)
    ema = ModelEMA(net, decay=0.995)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"BridgePathField params={n_params/1e6:.2f}M | train={len(train['y'])} val={len(val['y'])}", flush=True)

    covs = net.lag_covariances((0, 1, 3, 6))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    rng = np.random.default_rng(seed)
    lengths = np.asarray([len(v) for v in train["y"]])
    n_val = len(val["y"])

    def _eval_batch(model, cache, idx):
        y, m, txt, tm, lang, s3 = _collate_cache(cache, idx, dev)
        bp, hp = _extract_readout_points(s3)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            mu, load = model(txt, tm, lang, m)
        return bridge_moment_objective(mu, load, y, bp, hp, m, readouts_dev, covs)

    best = float("inf")
    t0 = time.monotonic()
    for step in range(args.steps):
        if step % 8 == 0:
            ids = rng.integers(len(lengths), size=args.batch * 8)
            groups = ids[lengths[ids].argsort()].reshape(8, -1)
            rng.shuffle(groups)
        net.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, min(300, args.steps // 10), args.steps, 0.05)
        opt.zero_grad(set_to_none=True)
        loss, parts = _eval_batch(net, train, groups[step % 8])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        ema.update(net)

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            ema.module.eval()
            acc = torch.zeros(5, device=dev)
            with torch.no_grad():
                for lo in range(0, n_val, args.batch):
                    ix = list(range(lo, min(n_val, lo + args.batch)))
                    _, vp = _eval_batch(ema.module, val, ix)
                    acc += len(ix) * vp
            vm = (acc / n_val).tolist()
            score = vm[0] + 0.65 * vm[1]
            print(
                f"moment step={step+1:4d} tr_pos={parts[0]:.4f} tr_geo={parts[1]:.4f} "
                f"val_pos={vm[0]:.4f} val_geo={vm[1]:.4f} val_score={score:.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            if score < best:
                best = score
                atomic_torch_save(
                    {
                        "net": ema.module.state_dict(),
                        "arch": {
                            "text_dim": int(train["text"][0].shape[-1]),
                            "width": args.width,
                            "heads": args.heads,
                            "layers": args.layers,
                            "text_layers": args.text_layers,
                            "k_global": 8,
                            "k_local": 4,
                            "radius": 14,
                            "dropout": args.dropout,
                            "text_token_drop": args.text_token_drop,
                        },
                        "readouts": {k: tuple(t.cpu() for t in v) for k, v in readouts.items()},
                        "stats": train["stats"],
                        "seed": seed,
                        "step": step + 1,
                        "val_score": score,
                    },
                    args.folder / f"{args.name}.pt",
                )


def cmd_train_risk(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    ck = torch.load(args.folder / f"{args.init}.pt", map_location="cpu", weights_only=True)
    a4_state = torch.load(args.a4 / "checkpoints/model.pt", map_location="cpu", weights_only=True)

    from methods.motion_alignment.models import LatentStandardizer, build_codec

    codec = build_codec(a4_state["hparams"]["codec"]).to(dev).eval()
    codec.load_state_dict(a4_state["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev)
    scale.load_state_dict(a4_state["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    net = BridgePathField(**ck["arch"]).to(dev)
    net.load_state_dict(ck["net"], strict=True)
    ema = ModelEMA(net, decay=0.995)

    readouts_dev = {k: tuple(t.to(dev) for t in v) for k, v in ck["readouts"].items()}
    covs = net.lag_covariances((0, 1, 3, 6))

    use_sem = args.semantic_weight > 0.0
    funcs_all = None
    labels_all = None
    val_funcs_sub = None
    val_labels_sub = None
    bin_scales = (4, 8)
    seed = int(ck["seed"]) + 73
    set_seed(seed, True)
    rng = np.random.default_rng(seed)
    lengths = np.asarray([len(v) for v in train["y"]])
    val_sub = np.linspace(0, len(val["y"]) - 1, min(144, len(val["y"])), dtype=int).tolist()
    if use_sem:
        r_ck = torch.load(args.folder / "contrastive_reader.pt", map_location="cpu", weights_only=True)
        assert r_ck["names"] == train["name"] and r_ck["stats"] == train["stats"]
        funcs_all = r_ck["functionals"].to(dev)
        bin_scales = tuple(r_ck["bin_scales"])
        _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
        labels_all = torch.tensor(classes, dtype=torch.long, device=dev)
        # Precompute calibrated val text functionals using the frozen train-only reader (zero test/external leakage)
        reader = ContrastiveLinearPathReader(
            text_dim=train["text"][0].shape[-1],
            latent_dim=train["y"][0].shape[-1],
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
            for st in range(0, len(val_sub), 48):
                ix = val_sub[st : st + 48]
                _, _, txt_v, tm_v, lang_v, _ = _collate_cache(val, ix, dev)
                vf_rows.append((reader.text_to_path_functional(txt_v, tm_v, lang_v) * gain).half())
        val_funcs_sub = torch.cat(vf_rows, dim=0)
        _, vclasses = np.unique([normalize_sentence_text(val["texts"][i]) for i in val_sub], return_inverse=True)
        val_labels_sub = torch.tensor(vclasses, dtype=torch.long, device=dev)
        del reader

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.04)
    t0 = time.monotonic()

    @torch.no_grad()
    def _val_risk_score() -> tuple[float, float, float]:
        ema.module.eval()
        g = torch.Generator(device=dev).manual_seed(seed + 555)
        tot_dtw = 0.0
        tot_dyn = 0.0
        tot_sem = 0.0
        cnt = 0
        for st in range(0, len(val_sub), 16):
            ix = val_sub[st : st + 16]
            y_v, m_v, txt_v, tm_v, lang_v, s3_v = _collate_cache(val, ix, dev)
            gt_v = _unpack_3d_state(s3_v)
            mu_v, load_v = ema.module(txt_v, tm_v, lang_v, m_v)
            noise_v = torch.randn(
                len(y_v), ema.module.n_drivers, y_v.shape[1] + 2 * ema.module.radius, device=dev, generator=g
            )
            samp_v = ema.module.realize(mu_v, load_v, noise_v, temperature=args.temperature)
            pose_v = codec.decode(scale.inverse(samp_v, m_v), m_v).float()
            pose_sv = pose_v[:, 0::2]
            j76, lh21, rh21 = fk.forward_sparse(pose_sv.reshape(-1, 133), chunk=1024)
            bsz_v, sl_v = pose_sv.shape[:2]
            pred_v = extract_articulated_3d_state(
                j76.view(bsz_v, sl_v, 76, 3), lh21.view(bsz_v, sl_v, 21, 3), rh21.view(bsz_v, sl_v, 21, 3)
            )
            dv = articulated_soft_dtw_divergence(
                pred_v, gt_v, m_v, gamma=args.gamma, band=args.band,
                w_body=args.w_body, w_hand=args.w_hand, w_wrist=args.w_wrist, w_palm=args.w_palm,
                part_dtw_weight=args.part_dtw_weight,
                handshape_weight=args.handshape_weight,
                use_divergence=not args.no_divergence,
            )
            tot_dtw += float(dv["soft_dtw"].item()) * len(ix)
            tot_dyn += float(dv["dynamics"].item()) * len(ix)
            if use_sem and val_funcs_sub is not None and val_labels_sub is not None:
                sv = exact_gaussian_semantic_shortfall_global_bank(
                    mu_v,
                    lambda f: ema.module.pullback(load_v, f),
                    m_v,
                    val_funcs_sub[st : st + len(ix)],
                    val_labels_sub[st : st + len(ix)],
                    val_funcs_sub,
                    val_labels_sub,
                    bin_scales=bin_scales,
                    temperature=args.temperature,
                    top_k_neg=8,
                    margin=args.semantic_margin,
                )
                tot_sem += float(sv["loss"].item()) * len(ix)
            cnt += len(ix)
        return tot_dtw / max(1, cnt), tot_dyn / max(1, cnt), tot_sem / max(1, cnt)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
    best_step = 0

    for step in range(args.steps):
        if step % 12 == 0:
            ids = rng.integers(len(lengths), size=args.batch * 12)
            groups = ids[lengths[ids].argsort()].reshape(12, -1)
            rng.shuffle(groups)
        idx = groups[step % 12]
        y, m, txt, tm, lang, s3 = _collate_cache(train, idx, dev)
        bp, hp = _extract_readout_points(s3)
        gt_state = _unpack_3d_state(s3)

        net.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, 80, args.steps, 0.10)
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            mu, load = net(txt, tm, lang, m)
            noise = torch.randn(len(y), net.n_drivers, y.shape[1] + 2 * net.radius, device=dev)
            sample = net.realize(mu, load, noise, temperature=args.temperature)
            pose = codec.decode(scale.inverse(sample, m), m).float()

        pose_s = pose[:, step % 2 :: 2]  # [B, S, 133]
        j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
        bsz, s_len = pose_s.shape[:2]
        pred_state = extract_articulated_3d_state(
            j76.view(bsz, s_len, 76, 3), lh21.view(bsz, s_len, 21, 3), rh21.view(bsz, s_len, 21, 3)
        )

        dtw_out = articulated_soft_dtw_divergence(
            pred_state,
            gt_state,
            m,
            gamma=args.gamma,
            band=args.band,
            w_body=args.w_body,
            w_hand=args.w_hand,
            w_wrist=args.w_wrist,
            w_palm=args.w_palm,
            part_dtw_weight=args.part_dtw_weight,
            handshape_weight=args.handshape_weight,
            use_divergence=not args.no_divergence,
        )
        law, _ = bridge_moment_objective(mu, load, y, bp, hp, m, readouts_dev, covs)

        # Mild latent handshape anchor on realized sample prevents PA-hand distortion
        hand_res = (sample[..., 24:72] - y.float()[..., 24:72]).square().mean(dim=-1)
        hand_anchor = ((hand_res * m.float()).sum(dim=1) / m.float().sum(dim=1).clamp_min(1.0)).mean()

        loss = (
            dtw_out["soft_dtw"]
            + args.direct_weight * dtw_out["direct_3d"]
            + args.dynamics_weight * dtw_out["dynamics"]
            + args.law_weight * law
            + args.hand_anchor * hand_anchor
        )
        sem_val = 0.0
        if use_sem and funcs_all is not None and labels_all is not None:
            row = labels_all[idx]
            if args.global_negatives:
                sem_out = exact_gaussian_semantic_shortfall_global_bank(
                    mu,
                    lambda f: net.pullback(load, f),
                    m,
                    funcs_all[idx],
                    row,
                    funcs_all,
                    labels_all,
                    bin_scales=bin_scales,
                    temperature=args.temperature,
                    top_k_neg=8,
                    margin=args.semantic_margin,
                )
            else:
                pos_mask = row[:, None] == row[None, :]
                sem_out = exact_gaussian_semantic_shortfall(
                    mu,
                    lambda f: net.pullback(load, f),
                    m,
                    funcs_all[idx],
                    pos_mask,
                    bin_scales=bin_scales,
                    temperature=args.temperature,
                    top_k_neg=6,
                    margin=args.semantic_margin,
                )
            loss = loss + args.semantic_weight * sem_out["loss"]
            sem_val = float(sem_out["loss"].detach().item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        ema.update(net)

        if step == 0 or (step + 1) % 200 == 0 or step + 1 == args.steps:
            vdtw, vdyn, vsem = _val_risk_score()
            vscore = vdtw + 0.35 * vdyn + args.val_sem_weight * vsem
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
            print(
                f"risk step={step+1:4d} sdtw={dtw_out['soft_dtw'].item():.4f} hs={dtw_out['handshape'].item():.4f} "
                f"dyn={dtw_out['dynamics'].item():.4f} sem={sem_val:.4f} law={law.item():.4f} "
                f"| val_sdtw={vdtw:.4f} val_dyn={vdyn:.4f} val_sem={vsem:.4f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    out_ck = dict(ck)
    out_ck.update(
        net=best_state,
        risk_steps=args.steps,
        selected_step=best_step,
        val_risk_score=best_val,
        temperature=args.temperature,
        semantic_weight=args.semantic_weight,
        semantic_margin=args.semantic_margin,
        dynamics_weight=args.dynamics_weight,
        gamma=args.gamma,
        band=args.band,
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

    from methods.motion_alignment.models import LatentStandardizer, build_codec

    codec = build_codec(a4_state["hparams"]["codec"]).to(dev).eval()
    codec.load_state_dict(a4_state["codec"], strict=True)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev)
    scale.load_state_dict(a4_state["standardizer"], strict=True)

    net = BridgePathField(**ck["arch"]).to(dev).eval()
    net.load_state_dict(ck["net"], strict=True)
    readouts_dev = {k: tuple(t.to(dev) for t in v) for k, v in ck["readouts"].items()}

    n_val = len(val["name"])
    src = val.get("src", "phoenix")
    seed = int(ck["seed"])
    preds: list[np.ndarray] = []

    for start in range(0, n_val, 32):
        ix = list(range(start, min(n_val, start + 32)))
        lengths = [val["length"][i] for i in ix]
        m = (torch.arange(max(lengths))[None] < torch.tensor(lengths)[:, None]).to(dev)
        ts = [val["text"][i] for i in ix]
        tm = (torch.arange(max(map(len, ts)))[None] < torch.tensor(list(map(len, ts)))[:, None]).to(dev)
        txt = pad_sequence(ts, batch_first=True).to(dev).float()
        lang = torch.tensor([val["lang"][i] for i in ix], dtype=torch.long, device=dev)

        mu, load = net(txt, tm, lang, m)
        noises = []
        for idx_i, ln in zip(ix, lengths, strict=True):
            s_id = stable_sample_seed(f"{src}:{val['name'][idx_i]}", seed, args.draw)
            g = torch.Generator().manual_seed(s_id)
            noises.append(torch.randn(ln + 2 * net.radius, net.n_drivers, generator=g))
        noise = pad_sequence(noises, batch_first=True).transpose(1, 2).to(dev)

        if args.bridge:
            h = condition_articulator_bridge(
                load,
                m,
                net.bank,
                noise,
                readouts_dev,
                bins_body=args.bins_body,
                bins_hand=args.bins_hand,
                slack_body=args.slack_body,
                slack_hand=args.slack_hand,
            )
            delta = (load @ h.unsqueeze(-1)).squeeze(-1)
        else:
            delta = (load @ net.drive_filters(noise).unsqueeze(-1)).squeeze(-1)
        t_body = float(args.temperature)
        t_hand = float(args.temp_hand) if args.temp_hand is not None else t_body
        if t_hand != t_body and delta.shape[-1] == 96:
            scale_t = delta.new_tensor([t_body] * 24 + [t_hand] * 48 + [t_body] * 24)
            y = mu + delta * scale_t
        else:
            y = mu + t_body * delta

        poses = codec.decode(scale.inverse(y, m), m).cpu().numpy()
        for row, ln in zip(poses, lengths, strict=True):
            preds.append(row[: ln * codec.stride].copy())

    tag = args.tag or f"{args.arm}_t{args.temperature:g}" + (
        f"_br{args.slack_body:g}_{args.slack_hand:g}" if args.bridge else ""
    )
    npz_path = args.folder / f"{tag}.npz"
    np.savez(npz_path, **dict(zip(val["name"], preds, strict=True)))

    # Evaluate ALL 10 official SOKE metrics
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

    # Independent MaDiS SiCLIP evaluation (in MaDiS venv)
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
    p2.add_argument("--batch", type=int, default=128)

    p3 = sub.add_parser("train-moment")
    p3.add_argument("folder", type=Path)
    p3.add_argument("--name", default="b0_moment")
    p3.add_argument("--steps", type=int, default=4000)
    p3.add_argument("--batch", type=int, default=48)
    p3.add_argument("--interval", type=int, default=400)
    p3.add_argument("--lr", type=float, default=3e-4)
    p3.add_argument("--width", type=int, default=256)
    p3.add_argument("--heads", type=int, default=8)
    p3.add_argument("--layers", type=int, default=3)
    p3.add_argument("--text-layers", type=int, default=2)
    p3.add_argument("--dropout", type=float, default=0.20)
    p3.add_argument("--text-token-drop", type=float, default=0.10)

    p4 = sub.add_parser("train-risk")
    p4.add_argument("folder", type=Path)
    p4.add_argument("a4", type=Path)
    p4.add_argument("--init", default="b0_moment")
    p4.add_argument("--out-name", default="b2_risk_sem")
    p4.add_argument("--steps", type=int, default=1600)
    p4.add_argument("--batch", type=int, default=12)
    p4.add_argument("--lr", type=float, default=1.2e-4)
    p4.add_argument("--temperature", type=float, default=0.60)
    p4.add_argument("--gamma", type=float, default=0.12)
    p4.add_argument("--band", type=int, default=8)
    p4.add_argument("--w-body", type=float, default=0.40)
    p4.add_argument("--w-hand", type=float, default=0.42)
    p4.add_argument("--w-wrist", type=float, default=0.13)
    p4.add_argument("--w-palm", type=float, default=0.05)
    p4.add_argument("--part-dtw-weight", type=float, default=0.35)
    p4.add_argument("--handshape-weight", type=float, default=0.25)
    p4.add_argument("--direct-weight", type=float, default=0.10)
    p4.add_argument("--dynamics-weight", type=float, default=0.55)
    p4.add_argument("--law-weight", type=float, default=0.22)
    p4.add_argument("--hand-anchor", type=float, default=0.12)
    p4.add_argument("--semantic-weight", type=float, default=0.18)
    p4.add_argument("--val-sem-weight", type=float, default=0.25)
    p4.add_argument("--semantic-margin", type=float, default=2.0)
    p4.add_argument("--global-negatives", action="store_true")
    p4.add_argument("--no-divergence", action="store_true")

    p5 = sub.add_parser("eval-val")
    p5.add_argument("folder", type=Path)
    p5.add_argument("a4", type=Path)
    p5.add_argument("--arm", required=True)
    p5.add_argument("--temperature", type=float, default=0.55)
    p5.add_argument("--temp-hand", type=float, default=None)
    p5.add_argument("--bridge", action="store_true")
    p5.add_argument("--bins-body", type=int, default=4)
    p5.add_argument("--bins-hand", type=int, default=3)
    p5.add_argument("--slack-body", type=float, default=0.18)
    p5.add_argument("--slack-hand", type=float, default=0.25)
    p5.add_argument("--draw", type=int, default=0)
    p5.add_argument("--tag", default=None)
    p5.add_argument("--keep-npz", action="store_true")

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "fit-reader":
        cmd_fit_reader(args)
    elif args.cmd == "train-moment":
        cmd_train_moment(args)
    elif args.cmd == "train-risk":
        cmd_train_risk(args)
    elif args.cmd == "eval-val":
        cmd_eval_val(args)


if __name__ == "__main__":
    main()
