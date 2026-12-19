"""First-Principles Study Driver for BiDiFlow-LLM (28-Layer Bidirectional Qwen3-0.6B Continuous Masked Flow).

ZERO loss soup — ONLY 3 clean, mathematically unified objectives:
  1. Bidirectional Continuous Masked x1-Flow Matching (50% uniform LogitNormal time + 50% per-patch
     Diffusion-Forcing random masked time) from a Temporally-Smooth Gaussian Process Prior (ell=1.15).
  2. End-to-End 3D SMPL-X FK + SO(3) Canonical Palm Handshape alignment through the frozen lossless codec.
  3. ElasticDurationField loss on bidirectional Qwen3 text representations.
  + p_uncond=0.12 unconditional prompt dropout for True 28-Layer Bidirectional Limited-Interval CFG.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
from methods.motion_alignment.articulated_bridge_field.soft_dtw import (
    articulated_soft_dtw_divergence,
    extract_articulated_3d_state,
    hand_canonical_frame,
)
from methods.motion_alignment.bidiflow_llm import (
    PATCH_DIM,
    BiDiFlowLLM,
    make_geo_feedback_fn,
    pack_stride4_patches,
    sample_smooth_gp_noise,
    unpack_stride4_patches,
)
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.core.optim import atomic_torch_save, cosine_warmup_lr_factor
from methods.motion_alignment.kineflow_llm import ElasticDurationField
from methods.motion_alignment.kineflow_llm.qwen_backbone import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter
from methods.motion_alignment.unipropflow import (
    compute_realism_audit,
    energy_score_repulsion_loss,
    kinematic_envelope_loss,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.evaluation.smplx_fk import SMPLXJoints
from slp.utils.seed import set_seed

CORPORA = {
    "phoenix": "configs/data/phoenix_smplx.yaml",
    "csl": "configs/data/csl_smplx.yaml",
    "how2sign": "configs/data/how2sign_smplx_soke.yaml",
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


def _collate(cache: dict, indices, tok: Qwen3TokenizerAdapter, dev: torch.device):
    ys = [cache["y"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    texts = [cache["texts"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    mmask = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    tids, tmask = tok.encode_batch(texts, device=dev)
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, state_packed, mmask, tids, tmask, lang, y_lens.to(dev)


@torch.no_grad()
def _physical_audit(preds: list[np.ndarray], targets: list[np.ndarray]) -> dict[str, float]:
    fk_cpu = SMPLXJoints(device="cpu")
    sub = np.linspace(0, len(preds) - 1, min(100, len(preds)), dtype=int).tolist()
    jerk_w, hf_w, lf_w, biman_v, idle_l = [], [], [], [], []
    for i in sub:
        pr, gt = preds[i], targets[i]
        gb = fk_cpu(gt)[0]
        pb = fk_cpu(pr)[0]
        gw, pw = gb[:, [20, 21]].numpy(), pb[:, [20, 21]].numpy()
        gwr, pwr = gw - gb[:, 12:13].numpy(), pw - pb[:, 12:13].numpy()
        if len(gt) >= 6 and len(pr) >= 6:
            jerk_w.append(np.linalg.norm(np.diff(pw, n=3, axis=0), axis=-1).mean() / max(np.linalg.norm(np.diff(gw, n=3, axis=0), axis=-1).mean(), 1e-6))

        def _sp(x):
            xc = x - x.mean(0, keepdims=True)
            f = np.fft.rfftfreq(len(x), d=1.0 / 25.0)
            s = np.fft.rfft(xc, axis=0)
            p = (np.abs(s) ** 2).mean((1, 2)) / max(len(x), 1)
            s_lp = s.copy()
            s_lp[f > 3.0] = 0
            xlp = np.fft.irfft(s_lp, n=len(x), axis=0)
            return float(p[f > 4.0].sum()), float(np.sqrt((xlp**2).sum(-1).mean()))

        hg, lg = _sp(gwr)
        hp, lp = _sp(pwr)
        hf_w.append(hp / max(hg, 1e-7))
        lf_w.append(lp / max(lg, 1e-4))
        idx = np.linspace(0, len(pr) - 1, len(gt)).round().astype(int)
        pwa = pwr[idx]
        biman_v.append(float(np.linalg.norm((pwa[:, 0] - pwa[:, 1]) - (gwr[:, 0] - gwr[:, 1]), axis=-1).mean() * 100.0))
        im = gwr[:, 0, 1] < -0.35
        if im.sum() >= 3:
            idle_l.append(float((pwa[im, 0, 1] - gwr[im, 0, 1]).mean() * 100.0))
    return {
        "jerk_wrist_ratio": float(np.mean(jerk_w)),
        "hf_gt4Hz_pwr_ratio": float(np.mean(hf_w)),
        "lf_lt3Hz_amp_ratio": float(np.mean(lf_w)),
        "biman_vec_err_cm": float(np.mean(biman_v)),
        "idle_lhand_lift_cm": float(np.mean(idle_l)) if idle_l else 0.0,
    }


def cmd_train(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    model_cfg = {
        "lora_r": args.lora_r,
        "lora_alpha": float(args.lora_r * 2),
        "lora_dropout": 0.05,
        "gp_ell": args.gp_ell,
    }
    model = BiDiFlowLLM(DEFAULT_QWEN_PATH, **model_cfg).to(dev)
    if args.init_ckpt is not None:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(ck0["model"])
        print(f"Loaded init weights from {args.init_ckpt}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" not in n]
    print(f"BiDiFlow-LLM trainable params={sum(p.numel() for p in trainable)/1e6:.2f}M (Qwen3-0.6B 28L Bidirectional LoRA r={args.lora_r})", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.02},
            {"params": head_p, "lr": args.head_lr, "weight_decay": 0.04},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    lengths = np.asarray([len(v) for v in train["y"]])
    rng = np.random.default_rng(int(args.seed))
    val_sub = np.linspace(0, len(val["y"]) - 1, min(192, len(val["y"])), dtype=int).tolist()
    part_w = torch.tensor([1.0] * 24 + [1.35] * 48 + [0.65] * 24, device=dev)
    part_w = (part_w / part_w.mean()).repeat(2)  # [192]

    def _compute_step(y, s3, mmask, tids, tmask, lg, y_lens, *, with_fk: bool, with_dur: bool, drop_p: float):
        bsz, sl, _ = y.shape
        p_clean, pm, _ = pack_stride4_patches(y, mmask)  # [B, M, 192]
        m_len = p_clean.shape[1]
        pmf = pm.float()

        # Pure uniform flow time per clip: 25% exact t=0.0 (forces 28L Qwen3 to read text 100%, ZERO clean-neighbor shortcut!)
        # + 75% uniform t in [0, 0.96] for sharp multi-modal denoising from Smooth GP Prior!
        t_u = torch.rand(bsz, 1, device=dev) * 0.96
        force_zero = (torch.rand(bsz, 1, device=dev) < 0.25) if model.training else torch.zeros(bsz, 1, device=dev, dtype=torch.bool)
        t_clip = torch.where(force_zero, torch.zeros_like(t_u), t_u)
        t_patch = t_clip.expand(bsz, m_len)

        # Smooth GP prior (unit marginal variance, kills >4 Hz white-noise jitter!)
        eps = sample_smooth_gp_noise((bsz, m_len, PATCH_DIM), device=dev, ell=model.gp_ell)
        y_t = ((1.0 - t_patch[:, :, None]) * eps + t_patch[:, :, None] * p_clean) * pmf[:, :, None]

        drop_m = (torch.rand(bsz, device=dev) < float(drop_p)) if (drop_p > 0.0 and model.training) else None
        out = model.forward_flow(tids, tmask, lg, y_t, t_patch, pm, drop_text_mask=drop_m)
        x1_hat = out["x1_hat"]  # [B, M, 192]

        # 1. Clean-sample x1 flow loss (weighted gently on masked/noisy patches where t < 0.98)
        need_w = ((1.0 - 0.5 * t_patch) * pmf)
        err_x1 = ((x1_hat - p_clean).square() * part_w[None, None, :]).mean(dim=-1)
        loss_x1 = (err_x1 * need_w).sum() / need_w.sum().clamp_min(1.0)

        # Temporal velocity consistency on unpacked stride-2 sequence
        y_hat = unpack_stride4_patches(x1_hat, sl)
        mf = mmask.float()
        if sl > 1:
            vm = (mmask[:, 1:] & mmask[:, :-1]).float()
            pw96 = part_w[:96]
            dv = (((y_hat[:, 1:] - y_hat[:, :-1]) - (y[:, 1:] - y[:, :-1])).square() * pw96[None, None, :]).mean(dim=-1)
            loss_vel = (dv * vm).sum() / vm.sum().clamp_min(1.0)
        else:
            loss_vel = loss_x1.new_zeros(())

        # 2. Exact 3D SMPL-X FK + Canonical Palm Handshape Loss through frozen lossless decoder!
        loss_fk = loss_x1.new_zeros(())
        if with_fk:
            pose_p = codec.decode(scale.inverse(y_hat, mmask), mmask).float()
            pose_s = pose_p[:, 0::2]
            j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
            pst = extract_articulated_3d_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3))
            gst = _unpack_3d_state(s3)
            den = mf.sum(dim=1).clamp_min(1.0)

            def _e3(a: torch.Tensor, g: torch.Tensor, sc: float) -> torch.Tensor:
                d = ((a - g).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
                return ((d * mf).sum(dim=1) / den).mean()

            p_hc = torch.cat([hand_canonical_frame(pst["lhand"]), hand_canonical_frame(pst["rhand"])], dim=-2)
            g_hc = torch.cat([hand_canonical_frame(gst["lhand"]), hand_canonical_frame(gst["rhand"])], dim=-2)
            loss_fk = (
                0.35 * _e3(pst["body"], gst["body"], 0.12)
                + 0.30 * _e3(pst["wrist"], gst["wrist"], 0.12)
                + 0.35 * _e3(p_hc, g_hc, 0.035)
            )

        # 3. Clean ElasticDurationField loss on text-only bidirectional Qwen3 pass
        loss_dur = loss_x1.new_zeros(())
        if with_dur:
            dur_out = model.predict_duration(tids, tmask, lg)
            loss_dur = ElasticDurationField.compute_loss(dur_out, y_lens, tmask)

        total = loss_x1 + 0.35 * loss_vel + float(args.fk_weight) * loss_fk + 0.12 * loss_dur
        return {"total": total, "x1": loss_x1, "fk": loss_fk, "dur": loss_dur}

    @torch.no_grad()
    def _eval_val() -> tuple[float, float]:
        model.eval()
        vdtw = vdyn = 0.0
        for st in range(0, len(val_sub), 12):
            ix = val_sub[st : st + 12]
            y, s3, mm, tids, tm, lg, yl = _collate(val, ix, tok, dev)
            _, pm, _ = pack_stride4_patches(y, mm)
            p_gen = model.sample(tids, tm, lg, pm, steps=8, cfg_scale=1.5, seed=st)
            y_gen = unpack_stride4_patches(p_gen, y.shape[1])
            pose_p = codec.decode(scale.inverse(y_gen, mm), mm).float()[:, 0::2]
            j76, lh21, rh21 = fk.forward_sparse(pose_p.reshape(-1, 133), chunk=1024)
            bsz, sl = pose_p.shape[:2]
            pst = extract_articulated_3d_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3))
            gst = _unpack_3d_state(s3)
            dtw_o = articulated_soft_dtw_divergence(pst, gst, mm, gamma=0.12, band=18, handshape_weight=0.25, use_divergence=True)
            vdtw += float(dtw_o["soft_dtw"].item()) * len(ix)
            vdyn += float(dtw_o["dynamics"].item()) * len(ix)
        return vdtw / len(val_sub), vdyn / len(val_sub)

    best_val = float("inf")
    best_step = 0
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        model.train()
        fac = cosine_warmup_lr_factor(step, 300, args.steps, 0.08)
        opt.param_groups[0]["lr"] = args.lora_lr * fac
        opt.param_groups[1]["lr"] = args.head_lr * fac
        opt.zero_grad(set_to_none=True)

        tx1 = tfk = 0.0
        do_fk = (step >= 200) and ((step + 1) % int(args.fk_every) == 0)
        do_dur = step % 4 == 0
        for _ in range(accum):
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = int(rng.integers(8))
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, s3, mm, tids, tm, lg, yl = _collate(train, idx, tok, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                out = _compute_step(y, s3, mm, tids, tm, lg, yl, with_fk=do_fk, with_dur=do_dur, drop_p=args.uncond_drop)
            (out["total"] / accum).backward()
            tx1 += float(out["x1"].item()) / accum
            tfk += float(out["fk"].item()) / accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vdtw, vdyn = _eval_val()
            vscore = vdtw + 0.35 * vdyn
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                atomic_torch_save(
                    {
                        "model": model.trainable_state_dict(),
                        "model_cfg": model_cfg,
                        "stats": train["stats"],
                        "seed": int(args.seed),
                        "step": best_step,
                        "val_score": best_val,
                    },
                    args.out_dir / f"{args.out_name}.pt",
                )
            print(
                f"bidiflow step={step+1:5d} tr_x1={tx1:.4f} tr_fk={tfk:.4f} "
                f"| val_sdtw={vdtw:.4f} val_dyn={vdyn:.4f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


def cmd_train_multi(args: argparse.Namespace) -> None:
    """Unified Multilingual Stage 1 training over all 3 corpora (PHOENIX + CSL-Daily + How2Sign = 56,429 clips)."""
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = ["phoenix", "csl", "how2sign"]
    trains = {c: torch.load(args.root / c / "train.pt", map_location="cpu", weights_only=True) for c in names}
    vals = {c: torch.load(args.root / c / "val.pt", map_location="cpu", weights_only=True) for c in names}
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    model_cfg = {
        "lora_r": args.lora_r,
        "lora_alpha": float(args.lora_r * 2),
        "lora_dropout": 0.05,
        "gp_ell": args.gp_ell,
    }
    model = BiDiFlowLLM(DEFAULT_QWEN_PATH, **model_cfg).to(dev)
    if args.init_ckpt is not None:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(ck0["model"])
        print(f"Loaded multilingual init weights from {args.init_ckpt}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.02},
            {"params": head_p, "lr": args.head_lr, "weight_decay": 0.04},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    lens_map = {c: np.asarray([len(v) for v in trains[c]["y"]]) for c in names}
    counts = np.asarray([len(lens_map[c]) for c in names], dtype=np.float64)
    probs = (counts**0.65) / (counts**0.65).sum()
    print(f"Unified Multilingual BiDiFlow-LLM Stage 1: counts={counts.astype(int).tolist()}, probs={np.round(probs, 3).tolist()}", flush=True)

    rng = np.random.default_rng(int(args.seed))
    val_subs = {c: np.linspace(0, len(vals[c]["y"]) - 1, min(64, len(vals[c]["y"])), dtype=int).tolist() for c in names}
    part_w = torch.tensor([1.0] * 24 + [1.35] * 48 + [0.65] * 24, device=dev)
    part_w = (part_w / part_w.mean()).repeat(2)

    @torch.no_grad()
    def _eval_val_multi() -> dict[str, float]:
        model.eval()
        res = {}
        for c in names:
            vdtw = 0.0
            for st in range(0, len(val_subs[c]), 16):
                ix = val_subs[c][st : st + 16]
                y, s3, mm, tids, tm, lg, _ = _collate(vals[c], ix, tok, dev)
                _, pm, _ = pack_stride4_patches(y, mm)
                p_gen = model.sample(tids, tm, lg, pm, steps=6, cfg_scale=1.5, seed=st)
                y_gen = unpack_stride4_patches(p_gen, y.shape[1]) * mm.float().unsqueeze(-1)
                pose_p = codec.decode(scale.inverse(y_gen, mm), mm).float()[:, 0::2]
                j76, lh21, rh21 = fk.forward_sparse(pose_p.reshape(-1, 133), chunk=1024)
                bsz, sl = pose_p.shape[:2]
                pst = extract_articulated_3d_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3))
                gst = _unpack_3d_state(s3)
                dtw_o = articulated_soft_dtw_divergence(pst, gst, mm, gamma=0.12, band=18, handshape_weight=0.25, use_divergence=True)
                vdtw += float(dtw_o["soft_dtw"].item()) * len(ix)
            res[c] = vdtw / len(val_subs[c])
        res["macro"] = float(np.mean([res[c] for c in names]))
        return res

    best_val = float("inf")
    best_step = 0
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        model.train()
        fac = cosine_warmup_lr_factor(step, 400, args.steps, 0.08)
        opt.param_groups[0]["lr"] = args.lora_lr * fac
        opt.param_groups[1]["lr"] = args.head_lr * fac
        opt.zero_grad(set_to_none=True)

        tx1 = tfk = 0.0
        do_fk = (step >= 200) and ((step + 1) % int(args.fk_every) == 0)
        do_dur = step % 4 == 0
        for _ in range(accum):
            c = names[int(rng.choice(len(names), p=probs))]
            lengths = lens_map[c]
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = int(rng.integers(8))
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, s3, mm, tids, tm, lg, yl = _collate(trains[c], idx, tok, dev)
            bsz, sl, _ = y.shape
            p_clean, pm, _ = pack_stride4_patches(y, mm)
            m_len = p_clean.shape[1]
            pmf = pm.float()

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                t_u = torch.rand(bsz, 1, device=dev) * 0.96
                t_clip = torch.where(torch.rand(bsz, 1, device=dev) < 0.25, torch.zeros_like(t_u), t_u)
                t_patch = t_clip.expand(bsz, m_len)
                eps = sample_smooth_gp_noise((bsz, m_len, PATCH_DIM), device=dev, ell=model.gp_ell)
                y_t = ((1.0 - t_patch[:, :, None]) * eps + t_patch[:, :, None] * p_clean) * pmf[:, :, None]
                drop_m = torch.rand(bsz, device=dev) < float(args.uncond_drop)
                x1_hat = model.forward_flow(tids, tm, lg, y_t, t_patch, pm, drop_text_mask=drop_m)["x1_hat"]
                need_w = (1.0 - 0.5 * t_patch) * pmf
                loss_x1 = (((x1_hat - p_clean).square() * part_w[None, None, :]).mean(dim=-1) * need_w).sum() / need_w.sum().clamp_min(1.0)
                y_hat = unpack_stride4_patches(x1_hat, sl)
                mf = mm.float()
                if sl > 1:
                    vm = (mm[:, 1:] & mm[:, :-1]).float()
                    dv = (((y_hat[:, 1:] - y_hat[:, :-1]) - (y[:, 1:] - y[:, :-1])).square() * part_w[:96][None, None, :]).mean(dim=-1)
                    loss_vel = (dv * vm).sum() / vm.sum().clamp_min(1.0)
                else:
                    loss_vel = loss_x1.new_zeros(())
                loss_fk = loss_x1.new_zeros(())
                if do_fk:
                    pose_p = codec.decode(scale.inverse(y_hat, mm), mm).float()[:, 0::2]
                    j76, lh21, rh21 = fk.forward_sparse(pose_p.reshape(-1, 133), chunk=1024)
                    pst = extract_articulated_3d_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3))
                    gst = _unpack_3d_state(s3)
                    den = mf.sum(dim=1).clamp_min(1.0)

                    def _e3(a: torch.Tensor, g: torch.Tensor, sc: float) -> torch.Tensor:
                        d = ((a - g).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
                        return ((d * mf).sum(dim=1) / den).mean()

                    p_hc = torch.cat([hand_canonical_frame(pst["lhand"]), hand_canonical_frame(pst["rhand"])], dim=-2)
                    g_hc = torch.cat([hand_canonical_frame(gst["lhand"]), hand_canonical_frame(gst["rhand"])], dim=-2)
                    loss_fk = 0.35 * _e3(pst["body"], gst["body"], 0.12) + 0.30 * _e3(pst["wrist"], gst["wrist"], 0.12) + 0.35 * _e3(p_hc, g_hc, 0.035)
                loss_dur = ElasticDurationField.compute_loss(model.predict_duration(tids, tm, lg), yl, tm) if do_dur else loss_x1.new_zeros(())
                total = loss_x1 + 0.35 * loss_vel + float(args.fk_weight) * loss_fk + 0.12 * loss_dur

            (total / accum).backward()
            tx1 += float(loss_x1.item()) / accum
            tfk += float(loss_fk.item()) / accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vr = _eval_val_multi()
            if vr["macro"] < best_val:
                best_val = vr["macro"]
                best_step = step + 1
                atomic_torch_save(
                    {
                        "model": model.trainable_state_dict(),
                        "model_cfg": model_cfg,
                        "stats": trains["csl"]["stats"],
                        "seed": int(args.seed),
                        "step": best_step,
                        "val_score": best_val,
                        "val_per_corpus": vr,
                    },
                    args.out_dir / f"{args.out_name}.pt",
                )
            print(
                f"multi step={step+1:5d} tr_x1={tx1:.4f} tr_fk={tfk:.4f} "
                f"| val(ph={vr['phoenix']:.3f}, csl={vr['csl']:.3f}, h2s={vr['how2sign']:.3f}, macro={vr['macro']:.3f}) "
                f"best={best_val:.3f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


def cmd_stage2(args: argparse.Namespace) -> None:
    """Stage 2: Differentiable K-step Smooth-GP Rollout + Strictly Proper M=2 3D Energy-Score Soft-DTW."""
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    model_cfg = dict(ck0["model_cfg"])
    if args.enable_geo_feedback:
        model_cfg["use_geo_feedback"] = True
    model = BiDiFlowLLM(DEFAULT_QWEN_PATH, **model_cfg).to(dev)
    model.load_trainable_state_dict(ck0["model"], allow_new_geo=bool(args.enable_geo_feedback))
    if args.grad_ckpt and hasattr(model.qwen, "gradient_checkpointing_enable"):
        model.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print(
        f"BiDiFlow-LLM Stage 2 initialized from {args.init_ckpt} "
        f"(rollout_steps={args.rollout_steps}, geo_fb={model.use_geo_feedback}, batch={args.batch}x{args.grad_accum}, grad_ckpt={args.grad_ckpt}, es_beta={args.es_beta}, env_w={args.env_weight})",
        flush=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.02},
            {"params": head_p, "lr": args.head_lr, "weight_decay": 0.04},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    lengths = np.asarray([len(v) for v in train["y"]])
    rng = np.random.default_rng(int(args.seed))
    val_sub = np.linspace(0, len(val["y"]) - 1, min(192, len(val["y"])), dtype=int).tolist()
    part_w = torch.tensor([1.0] * 24 + [1.35] * 48 + [0.65] * 24, device=dev)
    part_w = (part_w / part_w.mean()).repeat(2)

    def _decode_state(p_gen: torch.Tensor, sl: int, mmask: torch.Tensor) -> dict[str, torch.Tensor]:
        y_hat = unpack_stride4_patches(p_gen, sl) * mmask.float().unsqueeze(-1)
        pose_p = codec.decode(scale.inverse(y_hat, mmask), mmask).float()[:, 0::2]
        j76, lh21, rh21 = fk.forward_sparse(pose_p.reshape(-1, 133), chunk=1024)
        bsz = pose_p.shape[0]
        return extract_articulated_3d_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3))

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float]:
        model.eval()
        vdtw = vdyn = vamp = 0.0
        for st in range(0, len(val_sub), 12):
            ix = val_sub[st : st + 12]
            y, s3, mm, tids, tm, lg, _ = _collate(val, ix, tok, dev)
            _, pm, _ = pack_stride4_patches(y, mm)
            geo_fn_v = make_geo_feedback_fn(codec, scale, fk, mm) if model.use_geo_feedback else None
            p_gen = model.sample(tids, tm, lg, pm, steps=args.rollout_steps, cfg_scale=1.5, seed=st, geo_fn=geo_fn_v)
            pst = _decode_state(p_gen, y.shape[1], mm)
            gst = _unpack_3d_state(s3)
            dtw_o = articulated_soft_dtw_divergence(pst, gst, mm, gamma=0.12, band=18, handshape_weight=0.30, use_divergence=True)
            env_o = kinematic_envelope_loss(pst, gst, mm)
            vdtw += float(dtw_o["soft_dtw"].item()) * len(ix)
            vdyn += float(dtw_o["dynamics"].item()) * len(ix)
            vamp += float(env_o["amp_wrist_ratio"].item()) * len(ix)
        n = len(val_sub)
        return vdtw / n, vdyn / n, vamp / n

    # Baseline eval before step 1 so we directly verify Stage-2 improvement!
    b_dtw, b_dyn, b_amp = _eval_val()
    best_val = b_dtw + 0.30 * b_dyn
    best_step = 0
    print(f"stage2 step=    0 (init) | val_sdtw={b_dtw:.4f} val_dyn={b_dyn:.4f} amp_w={b_amp:.3f} best={best_val:.4f}@0", flush=True)

    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        model.train()
        fac = cosine_warmup_lr_factor(step, 100, args.steps, 0.10)
        opt.param_groups[0]["lr"] = args.lora_lr * fac
        opt.param_groups[1]["lr"] = args.head_lr * fac
        opt.zero_grad(set_to_none=True)

        tdtw = trep = tenv = tfl = 0.0
        do_dur = (step % 4 == 0)
        for _ in range(accum):
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = int(rng.integers(8))
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, s3, mm, tids, tm, lg, yl = _collate(train, idx, tok, dev)
            bsz, sl, _ = y.shape
            p_clean, pm, _ = pack_stride4_patches(y, mm)
            m_len = p_clean.shape[1]
            pmf = pm.float()
            gst = _unpack_3d_state(s3)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                # 1. Strictly Proper M=2 Differentiable K-step Smooth-GP 3D Energy-Score Soft-DTW Rollout
                # Stack both independent draws into [2*B] for a single vectorized Qwen + FK + Soft-DTW pass!
                tids2 = tids.repeat(2, 1)
                tm2 = tm.repeat(2, 1)
                lg2 = lg.repeat(2)
                pm2 = pm.repeat(2, 1)
                mm2 = mm.repeat(2, 1)
                geo_fn_tr = make_geo_feedback_fn(codec, scale, fk, mm2) if model.use_geo_feedback else None
                p_ab = model.rollout_differentiable(
                    tids2, tm2, lg2, pm2, steps=args.rollout_steps, detach_steps=args.detach_steps, geo_fn=geo_fn_tr
                )
                st_ab = _decode_state(p_ab, sl, mm2)
                gst2 = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in gst.items()}

                dab = articulated_soft_dtw_divergence(
                    st_ab, gst2, mm2, gamma=0.12, band=18, handshape_weight=args.handshape_weight, use_divergence=True
                )
                l_dtw = dab["soft_dtw"] + 0.30 * dab["dynamics"]

                st_a = {k: v[:bsz] for k, v in st_ab.items()}
                st_b = {k: v[bsz:] for k, v in st_ab.items()}
                if args.es_beta > 0.0:
                    l_rep = energy_score_repulsion_loss(st_a, st_b, gst, mm, beta=args.es_beta)["loss"]
                else:
                    l_rep = l_dtw.new_zeros(())

                if args.env_weight > 0.0:
                    l_env = kinematic_envelope_loss(st_ab, gst2, mm2, under_weight=0.60)["total"]
                else:
                    l_env = l_dtw.new_zeros(())

                # 2. Smooth-GP Flow + Unconditional CFG Anchor (preserves CFG score & smooth field!)
                t_u = torch.rand(bsz, 1, device=dev) * 0.96
                t_clip = torch.where(torch.rand(bsz, 1, device=dev) < 0.25, torch.zeros_like(t_u), t_u)
                t_patch = t_clip.expand(bsz, m_len)
                eps = sample_smooth_gp_noise((bsz, m_len, PATCH_DIM), device=dev, ell=model.gp_ell)
                y_t = ((1.0 - t_patch[:, :, None]) * eps + t_patch[:, :, None] * p_clean) * pmf[:, :, None]
                drop_m = torch.rand(bsz, device=dev) < float(args.uncond_drop)
                x1_hat = model.forward_flow(tids, tm, lg, y_t, t_patch, pm, drop_text_mask=drop_m)["x1_hat"]
                need_w = (1.0 - 0.5 * t_patch) * pmf
                l_flow = (((x1_hat - p_clean).square() * part_w[None, None, :]).mean(dim=-1) * need_w).sum() / need_w.sum().clamp_min(1.0)

                # 3. Lightweight Duration Anchor
                l_dur = ElasticDurationField.compute_loss(model.predict_duration(tids, tm, lg), yl, tm) if do_dur else l_dtw.new_zeros(())

                total = l_dtw + l_rep + float(args.env_weight) * l_env + float(args.flow_weight) * l_flow + 0.08 * l_dur

            (total / accum).backward()
            tdtw += float(l_dtw.item()) / accum
            trep += float(l_rep.item()) / accum
            tenv += float(l_env.item()) / accum
            tfl += float(l_flow.item()) / accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if (step + 1) % 50 == 0 and (step + 1) % args.interval != 0:
            print(
                f"stage2 step={step+1:5d} dtw={tdtw:.4f} rep={trep:.4f} env={tenv:.4f} fl={tfl:.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vdtw, vdyn, vamp = _eval_val()
            vscore = vdtw + 0.30 * vdyn
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                atomic_torch_save(
                    {
                        "model": model.trainable_state_dict(),
                        "model_cfg": model_cfg,
                        "stats": train["stats"],
                        "seed": int(args.seed),
                        "step": best_step,
                        "val_score": best_val,
                        "stage": 2,
                        "rollout_steps": int(args.rollout_steps),
                    },
                    args.out_dir / f"{args.out_name}.pt",
                )
            print(
                f"stage2 step={step+1:5d} dtw={tdtw:.4f} rep={trep:.4f} env={tenv:.4f} fl={tfl:.4f} "
                f"| val_sdtw={vdtw:.4f} val_dyn={vdyn:.4f} amp_w={vamp:.3f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


@torch.no_grad()
def cmd_eval_val(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = yaml.safe_load(Path(CORPORA[args.corpus]).read_text())

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    model = BiDiFlowLLM(DEFAULT_QWEN_PATH, **ck["model_cfg"]).to(dev).eval()
    model.load_trainable_state_dict(ck["model"])

    n_val = len(val["name"])
    src = val.get("src", args.corpus)

    def _run_draw(draw_idx: int):
        preds, used_frames = [], []
        for st in range(0, n_val, 32):
            ix = list(range(st, min(n_val, st + 32)))
            texts = [val["texts"][i] for i in ix]
            tids, tmask = tok.encode_batch(texts, device=dev)
            lg = torch.tensor([val["lang"][i] for i in ix], dtype=torch.long, device=dev)
            if args.use_a4_duration:
                frames = torch.tensor([val["a4_pred_frames"][i] for i in ix], dtype=torch.long, device=dev)
            else:
                dur = model.predict_duration(tids, tmask, lg)
                units = torch.round(dur["total_dur"] / 2.0).long().clamp(8, 110)
                frames = units * 4
            used_frames.extend(frames.cpu().tolist())
            tok_lens = (frames // 2).clamp_min(4)
            patch_lens = (tok_lens + 1) // 2
            pmask = torch.arange(int(patch_lens.max()), device=dev)[None] < patch_lens[:, None]
            mmask = torch.arange(int(tok_lens.max()), device=dev)[None] < tok_lens[:, None]

            noises = []
            for idx_i, pln in zip(ix, patch_lens.tolist(), strict=True):
                g = torch.Generator(device=dev).manual_seed(stable_sample_seed(f"{src}:{val['name'][idx_i]}", 0, draw_idx))
                noises.append(sample_smooth_gp_noise((1, pln, PATCH_DIM), device=dev, ell=model.gp_ell, generator=g)[0])
            noise = pad_sequence(noises, batch_first=True).to(dev)
            geo_fn_ev = make_geo_feedback_fn(codec, scale, fk, mmask) if model.use_geo_feedback else None
            p_gen = model.sample(tids, tmask, lg, pmask, steps=args.steps_ode, cfg_scale=args.cfg_scale, noise=noise, geo_fn=geo_fn_ev)
            y_gen = unpack_stride4_patches(p_gen, int(tok_lens.max())) * mmask.float().unsqueeze(-1)
            poses = codec.decode(scale.inverse(y_gen, mmask), mmask).float().cpu().numpy()
            for row, nf in zip(poses, frames.tolist(), strict=True):
                preds.append(row[:nf].copy())
        return preds, used_frames

    preds, used_frames = _run_draw(0)
    preds_d2, _ = _run_draw(1)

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
    scores.update(_physical_audit(preds, targets))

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

    p1 = sub.add_parser("train")
    p1.add_argument("folder", type=Path)
    p1.add_argument("out_dir", type=Path)
    p1.add_argument("codec_pt", type=Path)
    p1.add_argument("--init-ckpt", type=Path, default=None)
    p1.add_argument("--out-name", default="bidiflow_qwen")
    p1.add_argument("--steps", type=int, default=10000)
    p1.add_argument("--batch", type=int, default=8)
    p1.add_argument("--grad-accum", type=int, default=2)
    p1.add_argument("--interval", type=int, default=500)
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--lora-r", type=int, default=32)
    p1.add_argument("--lora-lr", type=float, default=1.5e-4)
    p1.add_argument("--head-lr", type=float, default=3.0e-4)
    p1.add_argument("--gp-ell", type=float, default=1.15)
    p1.add_argument("--uncond-drop", type=float, default=0.12)
    p1.add_argument("--fk-weight", type=float, default=0.40)
    p1.add_argument("--fk-every", type=int, default=2)

    pm = sub.add_parser("train-multi")
    pm.add_argument("root", type=Path)
    pm.add_argument("out_dir", type=Path)
    pm.add_argument("codec_pt", type=Path)
    pm.add_argument("--init-ckpt", type=Path, default=None)
    pm.add_argument("--out-name", default="bidiflow_qwen_multi")
    pm.add_argument("--steps", type=int, default=14000)
    pm.add_argument("--batch", type=int, default=8)
    pm.add_argument("--grad-accum", type=int, default=2)
    pm.add_argument("--interval", type=int, default=1000)
    pm.add_argument("--seed", type=int, default=0)
    pm.add_argument("--lora-r", type=int, default=32)
    pm.add_argument("--lora-lr", type=float, default=1.5e-4)
    pm.add_argument("--head-lr", type=float, default=3.0e-4)
    pm.add_argument("--gp-ell", type=float, default=1.15)
    pm.add_argument("--uncond-drop", type=float, default=0.12)
    pm.add_argument("--fk-weight", type=float, default=0.40)
    pm.add_argument("--fk-every", type=int, default=2)

    p_s2 = sub.add_parser("stage2")
    p_s2.add_argument("folder", type=Path)
    p_s2.add_argument("out_dir", type=Path)
    p_s2.add_argument("codec_pt", type=Path)
    p_s2.add_argument("init_ckpt", type=Path)
    p_s2.add_argument("--out-name", default="bidiflow_qwen_s2")
    p_s2.add_argument("--steps", type=int, default=1200)
    p_s2.add_argument("--batch", type=int, default=8)
    p_s2.add_argument("--grad-accum", type=int, default=1)
    p_s2.add_argument("--interval", type=int, default=150)
    p_s2.add_argument("--grad-ckpt", action="store_true")
    p_s2.add_argument("--seed", type=int, default=0)
    p_s2.add_argument("--lora-lr", type=float, default=6.0e-5)
    p_s2.add_argument("--head-lr", type=float, default=1.2e-4)
    p_s2.add_argument("--rollout-steps", type=int, default=4)
    p_s2.add_argument("--detach-steps", type=int, default=0)
    p_s2.add_argument("--es-beta", type=float, default=0.18)
    p_s2.add_argument("--env-weight", type=float, default=0.16)
    p_s2.add_argument("--flow-weight", type=float, default=0.35)
    p_s2.add_argument("--handshape-weight", type=float, default=0.30)
    p_s2.add_argument("--enable-geo-feedback", action="store_true")
    p_s2.add_argument("--uncond-drop", type=float, default=0.12)

    p2 = sub.add_parser("eval-val")
    p2.add_argument("folder", type=Path)
    p2.add_argument("out_dir", type=Path)
    p2.add_argument("codec_pt", type=Path)
    p2.add_argument("ckpt", type=Path)
    p2.add_argument("--corpus", choices=list(CORPORA), required=True)
    p2.add_argument("--steps-ode", type=int, default=10)
    p2.add_argument("--cfg-scale", type=float, default=1.75)
    p2.add_argument("--use-a4-duration", action="store_true")
    p2.add_argument("--tag", required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "train-multi":
        cmd_train_multi(args)
    elif args.cmd == "stage2":
        cmd_stage2(args)
    elif args.cmd == "eval-val":
        cmd_eval_val(args)


if __name__ == "__main__":
    main()
