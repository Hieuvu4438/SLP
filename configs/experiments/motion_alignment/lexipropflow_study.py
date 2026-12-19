"""Controlled scientific study driver for Method 8: LexiPropFlow (Single-Encoder mBART).

Directly resolves long-sentence cross-attention blurring, chest-box amplitude collapse on long
clauses, and coarse semantic binning across CSL-Daily, PHOENIX-2014T, and How2Sign:
  1. fit-reader-fine : Train-only ContrastiveLinearPathReader with fine-scale bin_scales=(4, 8, 16).
  2. train-s2        : Train single-encoder (frozen mBART) LexiPropFlowTransducer (width=512,
                       Multi-Scale Text Conv + Lexical-Scale Adaptive Monotonic Cross-Attention +
                       corpus-calibrated ElasticDurationField) + 4-Step Anisotropic Flow Head.
  3. finetune-lexi   : Stage-3 4-Step 3D Proprioceptive Rollout with:
                       - Proportional-Band Unbiased 3D Soft-DTW (band = max(18, 0.22 * S))
                       - Self-Supervised 3D Phonological Saliency-Weighted Stroke Loss
                       - Local-Windowed (24-tok ~ 2s) + Global 3D Kinematic Envelope Loss
                       - Strictly Proper 3D Energy-Score Repulsion (M=2 paired rollouts)
                       - Unconditional-Null Dropout (p_uncond=0.10) for On-Manifold Mid-Step CFG
                       - Dual-Anchor + Rollout Global-Bank Fine-Scale (4, 8, 16) Semantic Margin.
  4. eval-val        : Full 10 SOKE metrics + MaDiS SiCLIP + Duration + Anti-Collapse Realism Audit
                       + optional Test-Time 3D Medoid-MBR Reranking (--mbr-k).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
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
from methods.motion_alignment.core.data import normalize_sentence_text
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.core.optim import ModelEMA, atomic_torch_save, cosine_warmup_lr_factor
from methods.motion_alignment.kineflow_llm import (
    ArticulatedKinematicFlowHead,
    ElasticDurationField,
    anchor_latent_objective,
    articulated_self_flow_loss,
)
from methods.motion_alignment.lexipropflow import (
    LexiPropFlowTransducer,
    build_lexipropflow_flow_head,
    lexi_rollout_3d_loss,
    windowed_kinematic_envelope_loss,
)
from methods.motion_alignment.unipropflow import (
    compute_realism_audit,
    dual_semantic_margin_loss,
    energy_score_repulsion_loss,
    make_null_text,
    sample_rollout_cfg,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed

CORPORA = {
    "phoenix": ("configs/data/phoenix_smplx.yaml",),
    "csl": ("configs/data/csl_smplx.yaml",),
    "how2sign": ("configs/data/how2sign_smplx_soke.yaml",),
}


def _unpack_3d_state(packed: torch.Tensor) -> dict[str, torch.Tensor]:
    lead = packed.shape[:-1]
    return {
        "body": packed[..., 0:36].reshape(*lead, 12, 3),
        "lhand": packed[..., 36:99].reshape(*lead, 21, 3),
        "rhand": packed[..., 99:162].reshape(*lead, 21, 3),
        "wrist": packed[..., 162:177].reshape(*lead, 5, 3),
        "palm": packed[..., 177:183].reshape(*lead, 2, 3),
    }


def _extract_readout_points(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    st = _unpack_3d_state(packed)
    idx = [4, 8, 12, 16, 20, 5]
    return st["body"].flatten(-2), torch.cat([st["lhand"][..., idx, :].flatten(-2), st["rhand"][..., idx, :].flatten(-2)], dim=-1)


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


def cmd_fit_reader_fine(args: argparse.Namespace) -> None:
    """Fit train-only Fine-Scale ContrastiveLinearPathReader with bin_scales=(4, 8, 16)."""
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    set_seed(19, True)

    _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
    labels_all = torch.tensor(classes, dtype=torch.long, device=dev)
    scales = (4, 8, 16)
    reader = ContrastiveLinearPathReader(
        text_dim=train["text"][0].shape[-1],
        latent_dim=96,
        bin_scales=scales,
        embed_dim=320,
        hidden_dim=320,
        heads=8,
        dropout=0.15,
    ).to(dev)
    opt = torch.optim.AdamW(reader.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05)
    rng = np.random.default_rng(19)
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
        return float(((ma @ qa.T).argmax(dim=1) == torch.arange(n_va, device=dev)).float().mean().item()) * 100.0

    best_r1, best_sd = -1.0, None
    t0 = time.monotonic()
    for step in range(args.steps):
        reader.train()
        opt.param_groups[0]["lr"] = 4e-4 * cosine_warmup_lr_factor(step, 200, args.steps, 0.05)
        idx = rng.choice(n_tr, size=min(160, n_tr), replace=False).tolist()
        y, m, txt, tm, lg, _, _ = _collate(train, idx, dev)
        opt.zero_grad(set_to_none=True)
        out = reader.contrastive_loss(y, m, txt, tm, lg, labels_all[idx])
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()
        if (step + 1) % 400 == 0 or step + 1 == args.steps:
            rfull = _eval_val_r1()
            print(f"fine-reader step={step+1:4d} loss={out['loss'].item():.4f} val_R@1={rfull:.2f}% ({time.monotonic()-t0:.1f}s)", flush=True)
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
    funcs_raw, pooled_y = torch.cat(fr, 0), torch.cat(pr, 0)
    gain = reader.calibrate_margin_gain(funcs_raw, pooled_y)
    out_p = args.out_dir / "fine_reader.pt"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(
        {
            "reader": reader.state_dict(),
            "reader_cfg": {"embed_dim": 320, "hidden_dim": 320, "heads": 8, "dropout": 0.15},
            "functionals": (funcs_raw * gain).half(),
            "bin_scales": scales,
            "stats": train["stats"],
            "names": train["name"],
            "val_r1_full": best_r1,
            "margin_gain": gain,
        },
        out_p,
    )
    print(f"Saved {out_p} | val_R@1={best_r1:.2f}% | gain={gain:.4f}", flush=True)


def cmd_train_s2(args: argparse.Namespace) -> None:
    """Stage 2: Train Single-Encoder mBART LexiPropFlowTransducer + 4-Step Flow Head (corpus-calibrated)."""
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(0, True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)

    rng = np.random.default_rng(0)
    ix_r = rng.choice(len(train["y"]), size=min(5000, len(train["y"])), replace=False)
    bp_r, hp_r = _extract_readout_points(torch.cat([train["state3d"][i] for i in ix_r], dim=0))
    readouts = fit_articulator_readouts(torch.cat([train["y"][i] for i in ix_r], dim=0), bp_r, hp_r)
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
    flow_arch = {
        "llm_dim": args.width,
        "latent_dim": 96,
        "width": args.width,
        "heads": args.heads,
        "layers": args.flow_layers,
        "dropout": 0.12,
        "sigma_body": 0.28,
        "sigma_hand": 0.55,
    }
    tr = LexiPropFlowTransducer(**arch).to(dev)
    fl = build_lexipropflow_flow_head(
        width=args.width,
        heads=args.heads,
        layers=args.flow_layers,
        dropout=0.12,
        sigma_body=0.28,
        sigma_hand=0.55,
    ).to(dev)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)
    print(f"LexiPropFlow (single-encoder mBART) params={(sum(p.numel() for p in tr.parameters())+sum(p.numel() for p in fl.parameters()))/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(
        list(tr.parameters()) + list(fl.parameters()),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        fused=(dev.type == "cuda"),
    )
    lengths = np.asarray([len(v) for v in train["y"]])
    val_sub = np.linspace(0, len(val["y"]) - 1, min(400, len(val["y"])), dtype=int).tolist()

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float]:
        ema_tr.module.eval()
        ema_fl.module.eval()
        t_pos = t_flw = t_dur = 0.0
        for st in range(0, len(val_sub), 48):
            ix = val_sub[st : st + 48]
            y, m, txt, tm, lg, s3, y_lens = _collate(val, ix, dev)
            bp, hp = _extract_readout_points(s3)
            h_t, dur = ema_tr.module.encode_text(txt, tm, lg)
            t_dur += float((dur["total_dur"] - y_lens.float()).abs().mean().item()) * 2.0 * len(ix)
            out = ema_tr.module.decode_states(h_t, tm, lg, m, text_phase=dur["psi"])
            ao = anchor_latent_objective(out["mu_anchor"], y, m, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
            t_pos += (ao["pos"].item() + 0.65 * ao["geo"].item()) * len(ix)
            g = torch.Generator(device=dev).manual_seed(st)
            yr = ema_fl.module.sample_rollout(out["z_kin"], out["mu_anchor"], m, noise=torch.randn(y.shape, device=dev, generator=g), steps=4, use_feedback=False)
            fo = anchor_latent_objective(yr, y, m, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
            t_flw += (fo["pos"].item() + 0.65 * fo["geo"].item()) * len(ix)
        n = len(val_sub)
        return t_pos / n, t_flw / n, t_dur / n

    best = float("inf")
    best_tr = copy.deepcopy(ema_tr.module.state_dict())
    best_fl = copy.deepcopy(ema_fl.module.state_dict())
    t0 = time.monotonic()
    for step in range(args.steps):
        cands = rng.integers(len(lengths), size=args.batch * 4)
        cands = cands[lengths[cands].argsort()]
        bkt = int(rng.integers(4))
        idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()

        tr.train()
        fl.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, 400, args.steps, 0.05)
        opt.zero_grad(set_to_none=True)

        y, mmask, txt, tmask, lg, s3, y_lens = _collate(train, idx, dev)
        bp, hp = _extract_readout_points(s3)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_t, dur_out = tr.encode_text(txt, tmask, lg)
            st_out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=dur_out["psi"].detach())
        loss_dur = ElasticDurationField.compute_loss(dur_out, y_lens, tmask)
        anc_out = anchor_latent_objective(st_out["mu_anchor"], y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
        sf_out = articulated_self_flow_loss(fl, ema_fl.module, y, st_out["z_kin"], st_out["mu_anchor"], mmask, p_asym=0.35, rep_weight=0.15)
        loss = anc_out["total"] + 0.20 * loss_dur + sf_out["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(tr.parameters()) + list(fl.parameters()), 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vp, vf, vdur = _eval_val()
            sc = 0.5 * (vp + vf)
            print(f"lexi-s2 step={step+1:5d} tr={anc_out['pos'].item():.3f} | val_anc={vp:.4f} val_flw={vf:.4f} dur_mae={vdur:.1f}f ({time.monotonic()-t0:.1f}s)", flush=True)
            if sc < best:
                best = sc
                best_tr = {k: v.detach().cpu().clone() for k, v in ema_tr.module.state_dict().items()}
                best_fl = {k: v.detach().cpu().clone() for k, v in ema_fl.module.state_dict().items()}
                atomic_torch_save(
                    {
                        "transducer": best_tr,
                        "flow_head": best_fl,
                        "arch": arch,
                        "flow_arch": flow_arch,
                        "readouts": {k: tuple(t.cpu() for t in v) for k, v in readouts.items()},
                        "stats": train["stats"],
                        "seed": 0,
                        "val_score": best,
                        "step": step + 1,
                    },
                    args.out_dir / f"{args.out_name}.pt",
                )
    print(f"Saved {args.out_dir / (args.out_name + '.pt')} | best={best:.4f}", flush=True)


def cmd_pretrain_multi(args: argparse.Namespace) -> None:
    """Multilingually pretrain LexiPropFlow (width=384) across all 56,429 Continuous-GET clips."""
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(0, True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus_names = ("phoenix", "csl", "how2sign")
    trains = {c: torch.load(args.uni_root / c / "train.pt", map_location="cpu", weights_only=True) for c in corpus_names}
    vals = {c: torch.load(args.uni_root / c / "val.pt", map_location="cpu", weights_only=True) for c in corpus_names}

    rng = np.random.default_rng(0)
    y_sub, b_sub, h_sub = [], [], []
    for c in corpus_names:
        ix = rng.choice(len(trains[c]["y"]), size=min(4000, len(trains[c]["y"])), replace=False)
        y_sub.append(torch.cat([trains[c]["y"][i] for i in ix], dim=0))
        bp, hp = _extract_readout_points(torch.cat([trains[c]["state3d"][i] for i in ix], dim=0))
        b_sub.append(bp)
        h_sub.append(hp)
    readouts = fit_articulator_readouts(torch.cat(y_sub, 0), torch.cat(b_sub, 0), torch.cat(h_sub, 0))
    readouts_dev = {k: tuple(t.to(dev) for t in v) for k, v in readouts.items()}
    del y_sub, b_sub, h_sub

    arch = {
        "text_dim": int(trains["phoenix"]["text"][0].shape[-1]),
        "width": args.width,
        "heads": args.heads,
        "layers": args.layers,
        "text_layers": args.text_layers,
        "dropout": args.dropout,
        "text_token_drop": args.text_token_drop,
        "latent_dim": 96,
    }
    flow_arch = {
        "llm_dim": args.width,
        "latent_dim": 96,
        "width": args.width,
        "heads": args.heads,
        "layers": args.flow_layers,
        "dropout": 0.12,
        "sigma_body": 0.28,
        "sigma_hand": 0.55,
    }
    tr = LexiPropFlowTransducer(**arch).to(dev)
    fl = build_lexipropflow_flow_head(
        width=args.width, heads=args.heads, layers=args.flow_layers, dropout=0.12, sigma_body=0.28, sigma_hand=0.55
    ).to(dev)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)
    print(f"Multilingual LexiPropFlow params={(sum(p.numel() for p in tr.parameters())+sum(p.numel() for p in fl.parameters()))/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(list(tr.parameters()) + list(fl.parameters()), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(dev.type == "cuda"))
    counts = np.array([len(trains[c]["y"]) for c in corpus_names], dtype=np.float64)
    probs = (counts**0.65) / (counts**0.65).sum()
    lens_map = {c: np.asarray([len(v) for v in trains[c]["y"]]) for c in corpus_names}

    @torch.no_grad()
    def _eval_macro() -> float:
        ema_tr.module.eval()
        ema_fl.module.eval()
        tot = []
        for c in corpus_names:
            va = vals[c]
            sub = np.linspace(0, len(va["y"]) - 1, min(240, len(va["y"])), dtype=int).tolist()
            tp = tf = 0.0
            for st in range(0, len(sub), 48):
                ix = sub[st : st + 48]
                y, m, txt, tm, lg, s3, _ = _collate(va, ix, dev)
                bp, hp = _extract_readout_points(s3)
                h_t, dur = ema_tr.module.encode_text(txt, tm, lg)
                out = ema_tr.module.decode_states(h_t, tm, lg, m, text_phase=dur["psi"])
                ao = anchor_latent_objective(out["mu_anchor"], y, m, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
                tp += (ao["pos"].item() + 0.65 * ao["geo"].item()) * len(ix)
                g = torch.Generator(device=dev).manual_seed(st)
                yr = ema_fl.module.sample_rollout(out["z_kin"], out["mu_anchor"], m, noise=torch.randn(y.shape, device=dev, generator=g), steps=4, use_feedback=False)
                fo = anchor_latent_objective(yr, y, m, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
                tf += (fo["pos"].item() + 0.65 * fo["geo"].item()) * len(ix)
            tot.append(0.5 * (tp + tf) / len(sub))
        return float(np.mean(tot))

    best = float("inf")
    t0 = time.monotonic()
    for step in range(args.steps):
        c = corpus_names[int(rng.choice(3, p=probs))]
        lengths = lens_map[c]
        cands = rng.integers(len(lengths), size=args.batch * 4)
        cands = cands[lengths[cands].argsort()]
        bkt = int(rng.integers(4))
        idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
        tr.train()
        fl.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, 400, args.steps, 0.05)
        opt.zero_grad(set_to_none=True)
        y, mmask, txt, tmask, lg, s3, y_lens = _collate(trains[c], idx, dev)
        bp, hp = _extract_readout_points(s3)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_t, dur_out = tr.encode_text(txt, tmask, lg)
            st_out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=dur_out["psi"].detach())
        loss_dur = ElasticDurationField.compute_loss(dur_out, y_lens, tmask)
        anc_out = anchor_latent_objective(st_out["mu_anchor"], y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
        sf_out = articulated_self_flow_loss(fl, ema_fl.module, y, st_out["z_kin"], st_out["mu_anchor"], mmask, p_asym=0.35, rep_weight=0.15)
        (anc_out["total"] + 0.15 * loss_dur + sf_out["total"]).backward()
        torch.nn.utils.clip_grad_norm_(list(tr.parameters()) + list(fl.parameters()), 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)
        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            macro = _eval_macro()
            print(f"lexi-multi step={step+1:5d} tr={anc_out['pos'].item():.3f} | macro={macro:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)
            if macro < best:
                best = macro
                atomic_torch_save(
                    {
                        "transducer": {k: v.detach().cpu().clone() for k, v in ema_tr.module.state_dict().items()},
                        "flow_head": {k: v.detach().cpu().clone() for k, v in ema_fl.module.state_dict().items()},
                        "arch": arch,
                        "flow_arch": flow_arch,
                        "readouts": {k: tuple(t.cpu() for t in v) for k, v in readouts.items()},
                        "stats": trains["phoenix"]["stats"],
                        "seed": 0,
                        "val_macro": best,
                        "step": step + 1,
                    },
                    args.out_dir / f"{args.out_name}.pt",
                )


def cmd_finetune_lexi(args: argparse.Namespace) -> None:
    """Stage 3: Long-Horizon Saliency + Proportional-Band Soft-DTW + Windowed Envelope + Energy-Score + CFG."""
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    seed = int(args.seed)
    set_seed(seed, True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tr = LexiPropFlowTransducer(**ck["arch"]).to(dev)
    tr.load_state_dict(ck["transducer"], strict=True)
    tr.duration_field.requires_grad_(False)
    fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev)
    fl.load_state_dict(ck["flow_head"], strict=True)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)

    r_ck = torch.load(args.reader_pt, map_location="cpu", weights_only=True)
    assert r_ck["names"] == train["name"] and r_ck["stats"] == train["stats"]
    funcs_all = r_ck["functionals"].to(dev)
    bin_scales = tuple(r_ck["bin_scales"])
    rcfg = r_ck.get("reader_cfg", {"embed_dim": 256, "hidden_dim": 256, "heads": 4, "dropout": 0.15})
    _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
    labels_all = torch.tensor(classes, dtype=torch.long, device=dev)

    val_sub = np.linspace(0, len(val["y"]) - 1, min(144, len(val["y"])), dtype=int).tolist()
    reader = ContrastiveLinearPathReader(
        text_dim=val["text"][0].shape[-1],
        latent_dim=96,
        bin_scales=bin_scales,
        **rcfg,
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

    params = [p for p in tr.parameters() if p.requires_grad] + list(fl.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.04, fused=(dev.type == "cuda"))
    rng = np.random.default_rng(seed)
    lengths = np.asarray([len(v) for v in train["y"]])
    use_energy = float(args.energy_beta) > 0.0
    use_env = float(args.envelope_weight) > 0.0

    @torch.no_grad()
    def _val_score() -> dict[str, float]:
        ema_tr.module.eval()
        ema_fl.module.eval()
        g = torch.Generator(device=dev).manual_seed(seed + 777)
        tot_dtw = tot_dyn = tot_sem = tot_env = tot_amp_w = tot_amp_h = 0.0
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
                steps=4,
                sigma_body=args.sigma_body,
                sigma_hand=args.sigma_hand,
                codec=codec,
                scale=scale,
                fk=fk,
                use_feedback=True,
                detach_feedback=True,
            )
            r3d = lexi_rollout_3d_loss(
                y_r,
                y_v,
                gt_v,
                m_v,
                codec,
                scale,
                fk,
                phase_offset=0,
                min_band=18,
                band_frac=0.22,
                dynamics_weight=args.dynamics_weight,
                saliency_weight=args.saliency_weight,
                latent_anchor_weight=args.lat_anchor_weight,
            )
            env_v = windowed_kinematic_envelope_loss(r3d["pred_state"], gt_v, m_v, under_weight=args.under_weight)
            sv = dual_semantic_margin_loss(
                st_v["mu_anchor"],
                y_r,
                m_v,
                val_funcs_sub[st_i : st_i + len(ix)],
                val_labels_sub[st_i : st_i + len(ix)],
                val_funcs_sub,
                val_labels_sub,
                bin_scales=bin_scales,
                top_k_neg=8,
                margin=2.0,
                anchor_share=args.anchor_sem_share,
            )
            tot_dtw += float(r3d["soft_dtw"].item()) * len(ix)
            tot_dyn += float(r3d["dynamics"].item()) * len(ix)
            tot_sem += float(sv["loss"].item()) * len(ix)
            tot_env += float(env_v["total"].item()) * len(ix)
            tot_amp_w += float(env_v["amp_wrist_ratio"].item()) * len(ix)
            tot_amp_h += float(env_v["amp_hand_ratio"].item()) * len(ix)
            cnt += len(ix)
        d = max(1, cnt)
        return {"dtw": tot_dtw / d, "dyn": tot_dyn / d, "sem": tot_sem / d, "env": tot_env / d, "amp_w": tot_amp_w / d, "amp_h": tot_amp_h / d}

    best_val, best_step = float("inf"), 0
    best_tr = copy.deepcopy(ema_tr.module.state_dict())
    best_fl = copy.deepcopy(ema_fl.module.state_dict())
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        tr.train()
        fl.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, 100, args.steps, 0.08)
        opt.zero_grad(set_to_none=True)
        sdtw_acc = env_acc = rep_acc = sem_acc = 0.0

        for _ in range(accum):
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = int(rng.integers(8))
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, mmask, txt, tmask, lg, s3, _ = _collate(train, idx, dev)
            gt_st = _unpack_3d_state(s3)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                h_t, dur_out = tr.encode_text(txt, tmask, lg)
                st_out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=dur_out["psi"].detach())

            y_r1 = fl.sample_rollout(
                st_out["z_kin"], st_out["mu_anchor"], mmask, steps=4,
                sigma_body=args.sigma_body, sigma_hand=args.sigma_hand,
                codec=codec, scale=scale, fk=fk, use_feedback=True, detach_feedback=True,
            )
            r3d_1 = lexi_rollout_3d_loss(
                y_r1, y, gt_st, mmask, codec, scale, fk, phase_offset=step % 2,
                min_band=18, band_frac=0.22, dynamics_weight=args.dynamics_weight,
                saliency_weight=args.saliency_weight, latent_anchor_weight=args.lat_anchor_weight,
            )
            env_1 = windowed_kinematic_envelope_loss(r3d_1["pred_state"], gt_st, mmask, under_weight=args.under_weight)
            loss_3d = r3d_1["total"]
            loss_env = env_1["total"]
            loss_rep = loss_3d.new_zeros(())
            pair_d = 0.0

            sem_1 = dual_semantic_margin_loss(
                st_out["mu_anchor"], y_r1, mmask, funcs_all[idx], labels_all[idx],
                funcs_all, labels_all, bin_scales=bin_scales, top_k_neg=8, margin=2.0, anchor_share=args.anchor_sem_share,
            )
            loss_sem = sem_1["loss"]

            if use_energy:
                y_r2 = fl.sample_rollout(
                    st_out["z_kin"], st_out["mu_anchor"], mmask, steps=4,
                    sigma_body=args.sigma_body, sigma_hand=args.sigma_hand,
                    codec=codec, scale=scale, fk=fk, use_feedback=True, detach_feedback=True,
                )
                r3d_2 = lexi_rollout_3d_loss(
                    y_r2, y, gt_st, mmask, codec, scale, fk, phase_offset=step % 2,
                    min_band=18, band_frac=0.22, dynamics_weight=args.dynamics_weight,
                    saliency_weight=args.saliency_weight, latent_anchor_weight=args.lat_anchor_weight,
                )
                env_2 = windowed_kinematic_envelope_loss(r3d_2["pred_state"], gt_st, mmask, under_weight=args.under_weight)
                rep = energy_score_repulsion_loss(r3d_1["pred_state"], r3d_2["pred_state"], gt_st, mmask, beta=args.energy_beta, cap_ratio=args.energy_cap)
                loss_3d = 0.5 * (r3d_1["total"] + r3d_2["total"])
                loss_env = 0.5 * (env_1["total"] + env_2["total"])
                loss_rep = rep["loss"]
                pair_d = float(rep["pair_dist_norm"].item())
                sem_2 = dual_semantic_margin_loss(
                    st_out["mu_anchor"], y_r2, mmask, funcs_all[idx], labels_all[idx],
                    funcs_all, labels_all, bin_scales=bin_scales, top_k_neg=8, margin=2.0, anchor_share=args.anchor_sem_share,
                )
                loss_sem = 0.5 * (sem_1["loss"] + sem_2["loss"])

            if float(args.uncond_drop) > 0.0:
                drop_mask = torch.rand(y.shape[0], device=dev) < float(args.uncond_drop)
                if drop_mask.any():
                    ntxt, nmask = make_null_text(txt, tmask)
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        h_u, dur_u = tr.encode_text(ntxt, nmask, lg)
                        st_u = tr.decode_states(h_u, nmask, lg, mmask, text_phase=dur_u["psi"].detach())
                    dm3 = drop_mask[:, None, None]
                    z_sf = torch.where(dm3, st_u["z_kin"], st_out["z_kin"])
                    mu_sf = torch.where(dm3, st_u["mu_anchor"], st_out["mu_anchor"])
                else:
                    z_sf, mu_sf = st_out["z_kin"], st_out["mu_anchor"]
            else:
                z_sf, mu_sf = st_out["z_kin"], st_out["mu_anchor"]

            anc_l = anchor_latent_objective(mu_sf, y, mmask)["total"]
            sf_l = articulated_self_flow_loss(fl, ema_fl.module, y, z_sf, mu_sf, mmask, p_asym=0.35, rep_weight=0.08)["total"]
            loss = (
                loss_3d
                + (float(args.envelope_weight) * loss_env if use_env else 0.0)
                + loss_rep
                + 0.08 * anc_l
                + 0.16 * sf_l
                + float(args.semantic_weight) * loss_sem
            )
            (loss / accum).backward()
            sdtw_acc += float(r3d_1["soft_dtw"].item()) / accum
            env_acc += float(loss_env.item()) / accum
            rep_acc += pair_d / accum
            sem_acc += float(loss_sem.item()) / accum

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)

        if step == 0 or (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vs = _val_score()
            vscore = vs["dtw"] + 0.35 * vs["dyn"] + float(args.val_sem_weight) * vs["sem"] + float(args.val_env_weight) * vs["env"]
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                best_tr = {k: v.detach().cpu().clone() for k, v in ema_tr.module.state_dict().items()}
                best_fl = {k: v.detach().cpu().clone() for k, v in ema_fl.module.state_dict().items()}
                out_ck = dict(ck)
                out_ck.update(transducer=best_tr, flow_head=best_fl, finetune_steps=args.steps, selected_step=best_step, val_rollout_score=best_val)
                atomic_torch_save(out_ck, args.out_dir / f"{args.out_name}.pt")
            print(
                f"lexi-ft step={step+1:4d} sdtw={sdtw_acc:.4f} env={env_acc:.4f} pairD={rep_acc:.3f} sem={sem_acc:.4f} "
                f"| val_sdtw={vs['dtw']:.4f} val_env={vs['env']:.4f} ampW/H={vs['amp_w']:.2f}/{vs['amp_h']:.2f} "
                f"val_sem={vs['sem']:.4f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
    print(f"Finished {args.out_dir / (args.out_name + '.pt')} (best step {best_step})", flush=True)


@torch.no_grad()
def cmd_eval_val(args: argparse.Namespace) -> None:
    """Full val evaluation: 10 SOKE metrics + MaDiS SiCLIP + Duration + Realism Audit + optional MBR."""
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = yaml.safe_load(Path(CORPORA[args.corpus][0]).read_text())

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tr = LexiPropFlowTransducer(**ck["arch"]).to(dev).eval()
    tr.load_state_dict(ck["transducer"], strict=True)
    fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev).eval()
    fl.load_state_dict(ck["flow_head"], strict=True)

    n_val = len(val["name"])
    src = val.get("src", args.corpus)

    def _run_draw(draw_idx: int) -> tuple[list[np.ndarray], list[int]]:
        preds: list[np.ndarray] = []
        used_frames: list[int] = []
        for st in range(0, n_val, 32):
            ix = list(range(st, min(n_val, st + 32)))
            _, _, txt, tmask, lg, _, _ = _collate(val, ix, dev)
            h_t, _ = tr.encode_text(txt, tmask, lg)
            el_f, psi = tr.duration_field.predict_frames(h_t, tmask, lg, stride=int(codec.stride))
            frames = torch.tensor([val["a4_pred_frames"][i] for i in ix], dtype=torch.long, device=dev) if args.use_a4_duration else el_f
            used_frames.extend(frames.cpu().tolist())
            tok_lens = (frames // int(codec.stride)).clamp_min(2)
            mmask = torch.arange(int(tok_lens.max()), device=dev)[None] < tok_lens[:, None]
            out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=psi)

            z_u = mu_u = None
            if float(args.cfg_scale) != 1.0:
                ntxt, nmask = make_null_text(txt, tmask)
                h_u, dur_u = tr.encode_text(ntxt, nmask, lg)
                st_u = tr.decode_states(h_u, nmask, lg, mmask, text_phase=dur_u["psi"])
                z_u, mu_u = st_u["z_kin"], st_u["mu_anchor"]

            noises = []
            for idx_i, ln in zip(ix, tok_lens.tolist(), strict=True):
                g = torch.Generator().manual_seed(stable_sample_seed(f"{src}:{val['name'][idx_i]}", 0, draw_idx))
                noises.append(torch.randn(ln, 96, generator=g))
            noise = pad_sequence(noises, batch_first=True).to(dev)
            y = sample_rollout_cfg(
                fl, out["z_kin"], out["mu_anchor"], mmask,
                z_uncond=z_u, mu_uncond=mu_u, cfg_scale=float(args.cfg_scale),
                noise=noise, steps=4, sigma_body=args.sigma_body, sigma_hand=args.sigma_hand,
                codec=codec, scale=scale, fk=None if args.no_feedback else fk,
                use_feedback=not args.no_feedback, detach_feedback=True,
            )
            poses = codec.decode(scale.inverse(y, mmask), mmask).float().cpu().numpy()
            for row, nf in zip(poses, frames.tolist(), strict=True):
                preds.append(row[:nf].copy())
        return preds, used_frames

    k_mbr = max(1, int(args.mbr_k))
    draws = [_run_draw(k) for k in range(max(2, k_mbr))]
    used_frames = draws[0][1]
    preds_d2 = draws[1][0]
    if k_mbr > 1:
        preds = []
        for i in range(n_val):
            seqs = torch.as_tensor(np.stack([draws[k][0][i][::2] for k in range(k_mbr)], 0), dtype=torch.float32, device=dev)
            k_, s_, _ = seqs.shape
            j76, lh21, rh21 = fk.forward_sparse(seqs.reshape(-1, 133), chunk=2048)
            st = extract_articulated_3d_state(j76.view(k_, s_, 76, 3), lh21.view(k_, s_, 21, 3), rh21.view(k_, s_, 21, 3))
            feat = torch.cat([st["body"].flatten(-2) / 0.10, st["wrist"].flatten(-2) / 0.10, st["lhand"][:, :, [4,8,12,16,20], :].flatten(-2) / 0.04, st["rhand"][:, :, [4,8,12,16,20], :].flatten(-2) / 0.04], dim=-1)
            dmat = torch.cdist(feat.reshape(k_, -1), feat.reshape(k_, -1)) / (s_**0.5)
            preds.append(draws[int(dmat.mean(dim=1).argmin().item())][0][i])
    else:
        preds = draws[0][0]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    npz_path = args.out_dir / f"{tag}.npz"
    np.savez(npz_path, **dict(zip(val["name"], preds, strict=True)))

    sp_val = load_sign_smplx_split(cfg, "val")
    targets = [sp_val.targets[i] for i in range(len(sp_val.inputs))]
    scores = evaluate(
        preds, targets,
        [
            "soke_dtw_jpe_body", "soke_dtw_jpe_hand", "soke_dtw_jpe_all",
            "soke_dtw_pa_jpe_body", "soke_dtw_pa_jpe_body_ua", "soke_dtw_pa_jpe_hand",
            "soke_speed_ratio_body", "soke_speed_ratio_hand", "soke_accel_ratio_body", "soke_accel_ratio_hand",
        ],
    )
    gt_f = np.asarray([len(t) for t in targets], dtype=np.float32)
    uf = np.asarray(used_frames, dtype=np.float32)
    scores["dur_mae_frames"] = float(np.abs(uf - gt_f).mean())
    scores["dur_len_ratio"] = float(uf.mean() / gt_f.mean())
    scores.update(compute_realism_audit(preds, targets, fk, preds_draw2=preds_d2, device=dev))

    siclip_out = args.out_dir / f"{tag}_siclip.json"
    subprocess.run(
        ["third_party/MaDiS/.venv/bin/python", "configs/experiments/morae_slp/score_ssl_siclip.py", "--corpus", args.corpus, "--archive", f"{tag}={npz_path}", "--output", str(siclip_out)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    scores.update(json.loads(siclip_out.read_text())["scores"][tag]["recall"])
    npz_path.unlink(missing_ok=True)
    siclip_out.unlink(missing_ok=True)
    (args.out_dir / f"{tag}_val_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(f"[{tag}] " + json.dumps(scores, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("fit-reader-fine")
    p1.add_argument("folder", type=Path)
    p1.add_argument("out_dir", type=Path)
    p1.add_argument("--steps", type=int, default=3200)

    p2 = sub.add_parser("train-s2")
    p2.add_argument("folder", type=Path)
    p2.add_argument("out_dir", type=Path)
    p2.add_argument("--out-name", default="s2_lexi_512")
    p2.add_argument("--steps", type=int, default=10000)
    p2.add_argument("--batch", type=int, default=64)
    p2.add_argument("--interval", type=int, default=1000)
    p2.add_argument("--lr", type=float, default=2.5e-4)
    p2.add_argument("--width", type=int, default=512)
    p2.add_argument("--heads", type=int, default=8)
    p2.add_argument("--layers", type=int, default=6)
    p2.add_argument("--text-layers", type=int, default=3)
    p2.add_argument("--flow-layers", type=int, default=4)
    p2.add_argument("--dropout", type=float, default=0.16)
    p2.add_argument("--text-token-drop", type=float, default=0.10)

    p2b = sub.add_parser("pretrain-multi")
    p2b.add_argument("uni_root", type=Path)
    p2b.add_argument("out_dir", type=Path)
    p2b.add_argument("--out-name", default="s2_lexi_multi_384")
    p2b.add_argument("--steps", type=int, default=6000)
    p2b.add_argument("--batch", type=int, default=64)
    p2b.add_argument("--interval", type=int, default=1000)
    p2b.add_argument("--lr", type=float, default=3e-4)
    p2b.add_argument("--width", type=int, default=384)
    p2b.add_argument("--heads", type=int, default=8)
    p2b.add_argument("--layers", type=int, default=6)
    p2b.add_argument("--text-layers", type=int, default=3)
    p2b.add_argument("--flow-layers", type=int, default=4)
    p2b.add_argument("--dropout", type=float, default=0.16)
    p2b.add_argument("--text-token-drop", type=float, default=0.12)

    p3 = sub.add_parser("finetune-lexi")
    p3.add_argument("folder", type=Path)
    p3.add_argument("out_dir", type=Path)
    p3.add_argument("codec_pt", type=Path)
    p3.add_argument("init_ckpt", type=Path)
    p3.add_argument("reader_pt", type=Path)
    p3.add_argument("--out-name", default="s3_lexi_sharp")
    p3.add_argument("--steps", type=int, default=3600)
    p3.add_argument("--batch", type=int, default=6)
    p3.add_argument("--grad-accum", type=int, default=2)
    p3.add_argument("--interval", type=int, default=300)
    p3.add_argument("--lr", type=float, default=1.0e-4)
    p3.add_argument("--seed", type=int, default=313)
    p3.add_argument("--sigma-body", type=float, default=0.28)
    p3.add_argument("--sigma-hand", type=float, default=0.55)
    p3.add_argument("--dynamics-weight", type=float, default=0.55)
    p3.add_argument("--saliency-weight", type=float, default=0.16)
    p3.add_argument("--lat-anchor-weight", type=float, default=0.05)
    p3.add_argument("--envelope-weight", type=float, default=0.35)
    p3.add_argument("--under-weight", type=float, default=0.70)
    p3.add_argument("--energy-beta", type=float, default=0.22)
    p3.add_argument("--energy-cap", type=float, default=0.60)
    p3.add_argument("--uncond-drop", type=float, default=0.10)
    p3.add_argument("--semantic-weight", type=float, default=0.40)
    p3.add_argument("--val-sem-weight", type=float, default=0.25)
    p3.add_argument("--val-env-weight", type=float, default=0.25)
    p3.add_argument("--anchor-sem-share", type=float, default=0.45)

    p4 = sub.add_parser("eval-val")
    p4.add_argument("folder", type=Path)
    p4.add_argument("out_dir", type=Path)
    p4.add_argument("codec_pt", type=Path)
    p4.add_argument("ckpt", type=Path)
    p4.add_argument("--corpus", choices=list(CORPORA), required=True)
    p4.add_argument("--sigma-body", type=float, default=0.28)
    p4.add_argument("--sigma-hand", type=float, default=0.55)
    p4.add_argument("--cfg-scale", type=float, default=1.15)
    p4.add_argument("--mbr-k", type=int, default=1)
    p4.add_argument("--use-a4-duration", action="store_true")
    p4.add_argument("--no-feedback", action="store_true")
    p4.add_argument("--tag", required=True)

    args = ap.parse_args()
    if args.cmd == "fit-reader-fine":
        cmd_fit_reader_fine(args)
    elif args.cmd == "train-s2":
        cmd_train_s2(args)
    elif args.cmd == "pretrain-multi":
        cmd_pretrain_multi(args)
    elif args.cmd == "finetune-lexi":
        cmd_finetune_lexi(args)
    elif args.cmd == "eval-val":
        cmd_eval_val(args)


if __name__ == "__main__":
    main()
