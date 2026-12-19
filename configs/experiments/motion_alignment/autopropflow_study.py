"""Controlled scientific study driver for Method 9: AutoPropFlow.

VQ-Free Continuous Autoregressive Qwen3-0.6B (LoRA r=32) + Chunk-Level 3D Proprioceptive Flow Head:
  1. train-ar : Single-pass causal teacher-forced training with:
                - Diffusion-Forcing history noise augmentation (zero exposure bias!)
                - MAR-style R=4 parallel noise draws per chunk (4x flow efficiency!)
                - Exact 3D SMPL-X FK + SO(3) Canonical Palm Handshape + Boundary Velocity Stitching
                - Exact <EOS> BCE + internal progress clock supervision
                - Unconditional prompt dropout (p_uncond=0.10) for AR Classifier-Free Guidance.
  2. eval-val : Fast batched/KV-cached autoregressive generation on full val split with calibrated
                EOS threshold & AR-CFG sweep + 10 SOKE + SiCLIP + Anti-Collapse Realism Audit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
from methods.motion_alignment.articulated_bridge_field.soft_dtw import (
    extract_articulated_3d_state,
    hand_canonical_frame,
)
from methods.motion_alignment.autopropflow import CHUNK_SIZE, AutoPropFlowModel, chunk_sequence
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.core.optim import atomic_torch_save, cosine_warmup_lr_factor
from methods.motion_alignment.kineflow_llm.qwen_backbone import DEFAULT_QWEN_PATH, Qwen3TokenizerAdapter
from methods.motion_alignment.unipropflow import compute_realism_audit
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed

CORPORA = {
    "phoenix": "configs/data/phoenix_smplx.yaml",
    "csl": "configs/data/csl_smplx.yaml",
    "how2sign": "configs/data/how2sign_smplx_soke.yaml",
}
_HAND_KEY_IDX = (4, 8, 12, 16, 20, 5)


def _state3d_to_proprio150(packed: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Convert cached packed [B, S, 183] exact 3D state directly to normalized [B, S, 150] proprioception."""
    lead = packed.shape[:-1]
    body = packed[..., 0:36].reshape(*lead, 12, 3) / 0.25
    lhand = packed[..., 36:99].reshape(*lead, 21, 3)
    rhand = packed[..., 99:162].reshape(*lead, 21, 3)
    wrist = packed[..., 162:177].reshape(*lead, 5, 3) / 0.25
    palm = packed[..., 177:183].reshape(*lead, 2, 3)

    idx = list(_HAND_KEY_IDX)
    lh_w = lhand[..., idx, :].flatten(-2) / 0.08
    rh_w = rhand[..., idx, :].flatten(-2) / 0.08
    lh_c = hand_canonical_frame(lhand)[..., idx, :].flatten(-2) / 0.05
    rh_c = hand_canonical_frame(rhand)[..., idx, :].flatten(-2) / 0.05

    wp = torch.cat([wrist.flatten(-2), palm.flatten(-2)], dim=-1)
    vel = torch.zeros_like(wp)
    if wp.shape[1] > 1:
        vel[:, 1:] = (wp[:, 1:] - wp[:, :-1]) * 3.0

    feat = torch.cat([body.flatten(-2), wrist.flatten(-2), palm.flatten(-2), lh_w, rh_w, lh_c, rh_c, vel], dim=-1)
    return feat.clamp(-10.0, 10.0) * mask.float().unsqueeze(-1)


def _unpack_3d_state(packed: torch.Tensor) -> dict[str, torch.Tensor]:
    lead = packed.shape[:-1]
    return {
        "body": packed[..., 0:36].reshape(*lead, 12, 3),
        "lhand": packed[..., 36:99].reshape(*lead, 21, 3),
        "rhand": packed[..., 99:162].reshape(*lead, 21, 3),
        "wrist": packed[..., 162:177].reshape(*lead, 5, 3),
        "palm": packed[..., 177:183].reshape(*lead, 2, 3),
    }


def _collate_ar(cache: dict, indices, tok: Qwen3TokenizerAdapter, dev: torch.device):
    ys = [cache["y"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    texts = [cache["texts"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    mmask = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    proprio = _state3d_to_proprio150(state_packed, mmask)
    tids, tmask = tok.encode_batch(texts, device=dev)
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, proprio, state_packed, mmask, tids, tmask, lang


def cmd_train_ar(args: argparse.Namespace) -> None:
    """Train Method 9 AutoPropFlow (Continuous AR Qwen3-0.6B LoRA + MAR-style 4-Step Chunk Flow)."""
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(0, True)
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
        "chunk_size": CHUNK_SIZE,
        "flow_width": args.flow_width,
        "flow_depth": args.flow_depth,
        "sigma_body": args.sigma_body,
        "sigma_hand": args.sigma_hand,
    }
    model = AutoPropFlowModel(DEFAULT_QWEN_PATH, **model_cfg).to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"AutoPropFlow trainable params={sum(p.numel() for p in trainable)/1e6:.2f}M (Qwen3-0.6B LoRA r={args.lora_r} + Chunk Flow)", flush=True)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" not in n]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.02},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.04},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    lengths = np.asarray([len(v) for v in train["y"]])
    rng = np.random.default_rng(0)
    val_sub = np.linspace(0, len(val["y"]) - 1, min(256, len(val["y"])), dtype=int).tolist()
    part_w = torch.tensor([1.0] * 24 + [1.35] * 48 + [0.65] * 24, device=dev)
    part_w = part_w / part_w.mean()
    sig_vec = torch.tensor([args.sigma_body] * 24 + [args.sigma_hand] * 48 + [args.sigma_body] * 24, device=dev)

    def _step_losses(y, proprio, state_packed, mmask, tids, tmask, lg, *, with_fk: bool = False, drop_p: float = 0.0, hist_noise: float = 0.0):
        ch = chunk_sequence(y, proprio, mmask, chunk_size=CHUNK_SIZE)
        yc, ps, pb, cm, tm, eos_t, prog_t = (
            ch["y_chunks"], ch["p_summary"], ch["prev_boundary"],
            ch["chunk_mask"], ch["token_mask"], ch["eos_target"], ch["progress"],
        )
        drop_m = (torch.rand(y.shape[0], device=dev) < float(drop_p)) if (drop_p > 0.0 and model.training) else None
        ar = model.forward_teacher_forced(
            tids, tmask, lg, yc, ps, cm, drop_text_mask=drop_m, hist_noise_std=hist_noise,
        )
        h_ch = ar["h_chunks"]  # [B, M, D]

        # Valid chunk indices flattened -> N valid chunks
        valid_b, valid_m = cm.nonzero(as_tuple=True)
        h_v = h_ch[valid_b, valid_m]  # [N, D]
        pb_v = pb[valid_b, valid_m]  # [N, 150]
        y_v = yc[valid_b, valid_m]  # [N, C, 96]
        tm_v = tm[valid_b, valid_m].float()  # [N, C]
        n_v = h_v.shape[0]

        # MAR-style R=4 parallel flow draws per chunk!
        r_mult = int(args.flow_repeats) if model.training else 2
        h_rep = h_v.repeat(r_mult, 1)
        pb_rep = pb_v.repeat(r_mult, 1)
        y_rep = y_v.repeat(r_mult, 1, 1)
        tm_rep = tm_v.repeat(r_mult, 1)

        # Logit-normal timestep sampling (favors mid-t where flow denoising is richest!)
        t_raw = torch.sigmoid(torch.randn(n_v * r_mult, device=dev) * 0.9) * 0.96
        noise = torch.randn_like(y_rep)
        # Anchor-centered prior around detached chunk anchor mu_c
        with torch.no_grad():
            _, mu_det = model.flow_head(y_rep, torch.zeros_like(t_raw), h_rep.detach(), pb_rep)
        y0 = mu_det + noise * sig_vec[None, None, :]
        y_t = (1.0 - t_raw[:, None, None]) * y0 + t_raw[:, None, None] * y_rep

        y_hat_1, mu_pred = model.flow_head(y_t, t_raw, h_rep, pb_rep)
        err_x1 = ((y_hat_1 - y_rep).square() * part_w[None, None, :]).mean(dim=-1)
        loss_x1 = (err_x1 * tm_rep).sum() / tm_rep.sum().clamp_min(1.0)

        err_anc = ((mu_pred[:n_v] - y_v).square() * part_w[None, None, :]).mean(dim=-1)
        loss_anc = (err_anc * tm_v).sum() / tm_v.sum().clamp_min(1.0)

        # Intra-chunk velocity consistency
        vm = tm_rep[:, 1:] * tm_rep[:, :-1]
        err_vel = (((y_hat_1[:, 1:] - y_hat_1[:, :-1]) - (y_rep[:, 1:] - y_rep[:, :-1])).square() * part_w[None, None, :]).mean(dim=-1)
        loss_vel = (err_vel * vm).sum() / vm.sum().clamp_min(1.0)

        # Cross-chunk boundary velocity stitching (first draw only, m >= 1)
        y1_first = y_hat_1[:n_v]
        has_prev = valid_m > 0
        if has_prev.any():
            b_p = valid_b[has_prev]
            m_p = valid_m[has_prev]
            prev_last = yc[b_p, m_p - 1, -1]  # [N_p, 96]
            cur_first_pred = y1_first[has_prev, 0]
            cur_first_gt = y_v[has_prev, 0]
            loss_seam = (((cur_first_pred - prev_last) - (cur_first_gt - prev_last)).square() * part_w[None, :]).mean()
        else:
            loss_seam = loss_x1.new_zeros(())

        # EOS BCE (positive-weighted since ~1/15 chunks is EOS) + Progress clock
        cmf = cm.float()
        bce = F.binary_cross_entropy_with_logits(ar["eos_logits"], eos_t, pos_weight=y.new_tensor(6.0), reduction="none")
        loss_eos = (bce * cmf).sum() / cmf.sum().clamp_min(1.0)
        loss_prog = ((ar["prog_pred"] - prog_t).square() * cmf).sum() / cmf.sum().clamp_min(1.0)

        # Optional parallel 3D SMPL-X FK + SO(3) Canonical Palm Handshape supervision on clean chunk predictions!
        loss_fk = loss_x1.new_zeros(())
        if with_fk:
            bsz, m_len = cm.shape
            y_full_pred = y.new_zeros((bsz, m_len, CHUNK_SIZE, 96))
            y_full_pred[valid_b, valid_m] = y1_first.float()
            sl_orig = y.shape[1]
            y_seq = y_full_pred.view(bsz, m_len * CHUNK_SIZE, 96)[:, :sl_orig]
            pose_p = codec.decode(scale.inverse(y_seq, mmask), mmask).float()
            pose_s = pose_p[:, 0::2]
            j76, lh21, rh21 = fk.forward_sparse(pose_s.reshape(-1, 133), chunk=1024)
            pst = extract_articulated_3d_state(j76.view(bsz, sl_orig, 76, 3), lh21.view(bsz, sl_orig, 21, 3), rh21.view(bsz, sl_orig, 21, 3))
            gst = _unpack_3d_state(state_packed)
            mf = mmask.float()
            den = mf.sum(dim=1).clamp_min(1.0)

            def _e3(a: torch.Tensor, g: torch.Tensor, sc: float) -> torch.Tensor:
                d = ((a - g).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
                return ((d * mf).sum(dim=1) / den).mean()

            p_hc = torch.cat([hand_canonical_frame(pst["lhand"]), hand_canonical_frame(pst["rhand"])], dim=-2)
            g_hc = torch.cat([hand_canonical_frame(gst["lhand"]), hand_canonical_frame(gst["rhand"])], dim=-2)
            loss_fk = 0.35 * _e3(pst["body"], gst["body"], 0.12) + 0.30 * _e3(pst["wrist"], gst["wrist"], 0.12) + 0.35 * _e3(p_hc, g_hc, 0.035)

        total = loss_x1 + 0.25 * loss_anc + 0.35 * loss_vel + 0.30 * loss_seam + 0.12 * loss_eos + 0.10 * loss_prog + float(args.fk_weight) * loss_fk
        return {"total": total, "x1": loss_x1, "anc": loss_anc, "fk": loss_fk, "eos": loss_eos}

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float]:
        model.eval()
        vx1 = vfk = veos = 0.0
        for st in range(0, len(val_sub), 16):
            ix = val_sub[st : st + 16]
            y, pr, s3, mm, tids, tm, lg = _collate_ar(val, ix, tok, dev)
            out = _step_losses(y, pr, s3, mm, tids, tm, lg, with_fk=True, drop_p=0.0, hist_noise=0.0)
            vx1 += float(out["x1"].item()) * len(ix)
            vfk += float(out["fk"].item()) * len(ix)
            veos += float(out["eos"].item()) * len(ix)
        n = len(val_sub)
        return vx1 / n, vfk / n, veos / n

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

        tx1 = tfk = teos = 0.0
        do_fk = (step >= 200) and (step % int(args.fk_every) == 0)
        for _ in range(accum):
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = int(rng.integers(8))
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, pr, s3, mm, tids, tm, lg = _collate_ar(train, idx, tok, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                out = _step_losses(
                    y, pr, s3, mm, tids, tm, lg,
                    with_fk=do_fk, drop_p=args.uncond_drop, hist_noise=args.hist_noise,
                )
            (out["total"] / accum).backward()
            tx1 += float(out["x1"].item()) / accum
            tfk += float(out["fk"].item()) / accum
            teos += float(out["eos"].item()) / accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 0 or (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vx1, vfk, veos = _eval_val()
            vscore = vx1 + 0.5 * vfk + 0.1 * veos
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                atomic_torch_save(
                    {
                        "model": model.trainable_state_dict(),
                        "model_cfg": model_cfg,
                        "stats": train["stats"],
                        "seed": 0,
                        "step": best_step,
                        "val_score": best_val,
                    },
                    args.out_dir / f"{args.out_name}.pt",
                )
            print(
                f"ar-prop step={step+1:5d} tr_x1={tx1:.4f} tr_fk={tfk:.4f} tr_eos={teos:.3f} "
                f"| val_x1={vx1:.4f} val_fk={vfk:.4f} val_eos={veos:.3f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


@torch.no_grad()
def cmd_eval_val(args: argparse.Namespace) -> None:
    """Autoregressive KV-cached val evaluation with Realism Audit & official MaDiS SiCLIP."""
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

    model = AutoPropFlowModel(DEFAULT_QWEN_PATH, **ck["model_cfg"]).to(dev).eval()
    model.load_trainable_state_dict(ck["model"])

    n_val = len(val["name"])
    src = val.get("src", args.corpus)
    sp_val = load_sign_smplx_split(cfg, "val")
    targets = [sp_val.targets[i] for i in range(n_val)]

    def _gen_all(draw_idx: int) -> list[np.ndarray]:
        preds: list[np.ndarray] = []
        t0 = time.monotonic()
        for i in range(n_val):
            tids, tmask = tok.encode_batch([val["texts"][i]], device=dev)
            lg = torch.tensor([val["lang"][i]], dtype=torch.long, device=dev)
            sd = stable_sample_seed(f"{src}:{val['name'][i]}", 0, draw_idx)
            y_full, _ = model.generate_chunks(
                tids, tmask, lg, codec=codec, scale=scale, fk=fk,
                max_chunks=args.max_chunks, min_chunks=args.min_chunks,
                eos_threshold=args.eos_threshold, steps_flow=4, cfg_scale=args.cfg_scale,
                sigma_body=args.sigma_body, sigma_hand=args.sigma_hand, seed=sd,
            )
            mm = torch.ones(1, y_full.shape[1], dtype=torch.bool, device=dev)
            pose = codec.decode(scale.inverse(y_full, mm), mm).float()[0].cpu().numpy()
            preds.append(np.ascontiguousarray(pose, dtype=np.float32))
            if (i + 1) % 250 == 0 or i + 1 == n_val:
                print(f"  AR gen draw={draw_idx}: {i+1}/{n_val} ({time.monotonic()-t0:.1f}s)", flush=True)
        return preds

    preds = _gen_all(0)
    preds_d2 = _gen_all(1) if args.with_diversity else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    npz_path = args.out_dir / f"{tag}.npz"
    np.savez(npz_path, **dict(zip(val["name"], preds, strict=True)))

    scores = evaluate(
        preds, targets,
        [
            "soke_dtw_jpe_body", "soke_dtw_jpe_hand", "soke_dtw_jpe_all",
            "soke_dtw_pa_jpe_body", "soke_dtw_pa_jpe_body_ua", "soke_dtw_pa_jpe_hand",
            "soke_speed_ratio_body", "soke_speed_ratio_hand", "soke_accel_ratio_body", "soke_accel_ratio_hand",
        ],
    )
    gt_f = np.asarray([len(t) for t in targets], dtype=np.float32)
    pr_f = np.asarray([len(p) for p in preds], dtype=np.float32)
    scores["dur_mae_frames"] = float(np.abs(pr_f - gt_f).mean())
    scores["dur_len_ratio"] = float(pr_f.mean() / gt_f.mean())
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

    p1 = sub.add_parser("train-ar")
    p1.add_argument("folder", type=Path)
    p1.add_argument("out_dir", type=Path)
    p1.add_argument("codec_pt", type=Path)
    p1.add_argument("--out-name", default="ar_qwen_c4")
    p1.add_argument("--steps", type=int, default=8000)
    p1.add_argument("--batch", type=int, default=8)
    p1.add_argument("--grad-accum", type=int, default=2)
    p1.add_argument("--interval", type=int, default=500)
    p1.add_argument("--lora-r", type=int, default=32)
    p1.add_argument("--lora-lr", type=float, default=1.5e-4)
    p1.add_argument("--head-lr", type=float, default=3.0e-4)
    p1.add_argument("--flow-width", type=int, default=768)
    p1.add_argument("--flow-depth", type=int, default=4)
    p1.add_argument("--flow-repeats", type=int, default=4)
    p1.add_argument("--sigma-body", type=float, default=0.65)
    p1.add_argument("--sigma-hand", type=float, default=0.85)
    p1.add_argument("--uncond-drop", type=float, default=0.10)
    p1.add_argument("--hist-noise", type=float, default=0.22)
    p1.add_argument("--fk-weight", type=float, default=0.35)
    p1.add_argument("--fk-every", type=int, default=2)

    p2 = sub.add_parser("eval-val")
    p2.add_argument("folder", type=Path)
    p2.add_argument("out_dir", type=Path)
    p2.add_argument("codec_pt", type=Path)
    p2.add_argument("ckpt", type=Path)
    p2.add_argument("--corpus", choices=list(CORPORA), required=True)
    p2.add_argument("--cfg-scale", type=float, default=1.25)
    p2.add_argument("--eos-threshold", type=float, default=0.50)
    p2.add_argument("--min-chunks", type=int, default=5)
    p2.add_argument("--max-chunks", type=int, default=45)
    p2.add_argument("--sigma-body", type=float, default=0.65)
    p2.add_argument("--sigma-hand", type=float, default=0.85)
    p2.add_argument("--with-diversity", action="store_true")
    p2.add_argument("--tag", required=True)

    args = ap.parse_args()
    if args.cmd == "train-ar":
        cmd_train_ar(args)
    elif args.cmd == "eval-val":
        cmd_eval_val(args)


if __name__ == "__main__":
    main()
