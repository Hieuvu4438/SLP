"""End-to-End Bidirectional mBART LoRA (top 6 layers, r=32) + LexiPropFlow-Sharp Stage-3 Fine-Tuning.

Controlled causal test of the final major remaining bottleneck on CSL-Daily:
  Starts at step 0 with LoRA_B=0 identically from our converged `s3_lexi_sharp.pt` (5.667/7.411/42.15% val),
  then jointly adapts the top 6 bidirectional mBART encoder layers (LoRA r=32) end-to-end under
  Proportional-Band 3D Soft-DTW + Phonological Saliency + Local-Windowed 2s Envelope + Energy-Score +
  Fine-Scale (4, 8, 16) Dual-Anchor Semantic Margin — keeping ONE single bidirectional text encoder,
  ZERO VQ quantization, and ZERO autoregressive 18cm drift!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
from methods.motion_alignment.articulated_bridge_field.semantic_reader import ContrastiveLinearPathReader
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.core.data import FrozenTextEncoder, normalize_sentence_text
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.core.optim import ModelEMA, atomic_torch_save, cosine_warmup_lr_factor
from methods.motion_alignment.kineflow_llm import (
    ArticulatedKinematicFlowHead,
    anchor_latent_objective,
    articulated_self_flow_loss,
)
from methods.motion_alignment.kineflow_llm.qwen_backbone import LoRALinear
from methods.motion_alignment.lexipropflow import (
    LexiPropFlowTransducer,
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
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_protocol_scores
from slp.utils.git import git_info
from slp.utils.seed import set_seed

CORPORA = {
    "phoenix": "configs/data/phoenix_smplx.yaml",
    "csl": "configs/data/csl_smplx.yaml",
    "how2sign": "configs/data/how2sign_smplx_soke.yaml",
}


def inject_mbart_top_lora(
    mbart_encoder: nn.Module,
    *,
    start_layer: int = 6,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"),
) -> list[nn.Parameter]:
    """Wrap Linear layers in top `start_layer..11` of MBartEncoder with zero-init LoRALinear."""
    mbart_encoder.requires_grad_(False)
    lora_params: list[nn.Parameter] = []
    layers = mbart_encoder.layers  # type: ignore[attr-defined]
    for idx in range(int(start_layer), len(layers)):
        blk = layers[idx]
        for mod_name, mod in list(blk.named_modules()):
            for child_name, child in list(mod.named_children()):
                if child_name in targets and isinstance(child, nn.Linear):
                    wrapped = LoRALinear(child, r=r, alpha=alpha, dropout=dropout).to(child.weight.device)
                    setattr(mod, child_name, wrapped)
                    lora_params.extend([wrapped.lora_a.weight, wrapped.lora_b.weight])
    return lora_params


def mbart_encode_differentiable(
    text_enc: FrozenTextEncoder,
    texts: list[str],
    lang_ids: torch.Tensor,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward through LoRA-adapted mBART encoder -> (tokens [B, L, 1024], mask [B, L] bool)."""
    assert text_enc.tokenizer is not None and text_enc.encoder is not None
    rows, _ = text_enc.tokenizer.encode_batch(texts, lang_ids.detach().cpu().tolist())
    max_len = max(len(r) for r in rows)
    bsz = len(rows)
    ids = torch.full((bsz, max_len), text_enc.pad_id, dtype=torch.long, device=dev)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
    mask = ids != text_enc.pad_id
    out = text_enc.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state
    tokens = out.float() * mask.unsqueeze(-1).float()
    return tokens, mask


def _unpack_3d_state(packed: torch.Tensor) -> dict[str, torch.Tensor]:
    lead = packed.shape[:-1]
    return {
        "body": packed[..., 0:36].reshape(*lead, 12, 3),
        "lhand": packed[..., 36:99].reshape(*lead, 21, 3),
        "rhand": packed[..., 99:162].reshape(*lead, 21, 3),
        "wrist": packed[..., 162:177].reshape(*lead, 5, 3),
        "palm": packed[..., 177:183].reshape(*lead, 2, 3),
    }


def _collate_motion(cache: dict, indices, dev: torch.device):
    ys = [cache["y"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    texts = [cache["texts"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    mmask = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, mmask, texts, lang, state_packed


def _lora_state_dict(mbart_encoder: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in mbart_encoder.state_dict().items() if ".lora_" in k}


def cmd_finetune_lora(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(419, True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tc = uc["text_cfg"]
    text_enc = FrozenTextEncoder(
        backend=tc["backend"],
        pretrained=tc.get("pretrained", "facebook/mbart-large-cc25"),
        revision=tc.get("revision"),
        max_tokens=int(tc.get("max_tokens", 288)),
        languages=tuple(tc.get("languages", ("de_DE", "zh_CN", "en_XX"))),
    ).to(dev)
    assert text_enc.encoder is not None
    lora_params = inject_mbart_top_lora(text_enc.encoder, start_layer=args.start_layer, r=args.lora_r, alpha=float(args.lora_r * 2))
    print(f"mBART-LoRA (layers {args.start_layer}..11, r={args.lora_r}) trainable params={sum(p.numel() for p in lora_params)/1e6:.2f}M", flush=True)

    tr = LexiPropFlowTransducer(**ck["arch"]).to(dev)
    tr.load_state_dict(ck["transducer"], strict=True)
    tr.duration_field.requires_grad_(False)
    fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev)
    fl.load_state_dict(ck["flow_head"], strict=True)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)

    r_ck = torch.load(args.reader_pt, map_location="cpu", weights_only=True)
    funcs_all = r_ck["functionals"].to(dev)
    bin_scales = tuple(r_ck["bin_scales"])
    rcfg = r_ck.get("reader_cfg", {"embed_dim": 256, "hidden_dim": 256, "heads": 4, "dropout": 0.15})
    _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
    labels_all = torch.tensor(classes, dtype=torch.long, device=dev)

    val_sub = np.linspace(0, len(val["y"]) - 1, min(144, len(val["y"])), dtype=int).tolist()
    reader = ContrastiveLinearPathReader(text_dim=val["text"][0].shape[-1], latent_dim=96, bin_scales=bin_scales, **rcfg).to(dev).eval()
    reader.load_state_dict(r_ck["reader"], strict=True)
    gain = float(r_ck["margin_gain"])
    vf_rows = []
    with torch.no_grad():
        for st_i in range(0, len(val_sub), 48):
            ix = val_sub[st_i : st_i + 48]
            ts = [val["text"][i] for i in ix]
            tl = torch.tensor([len(v) for v in ts], dtype=torch.long)
            tm_v = (torch.arange(int(tl.max()))[None] < tl[:, None]).to(dev)
            txt_v = pad_sequence(ts, batch_first=True).to(dev).float()
            lg_v = torch.tensor([val["lang"][i] for i in ix], dtype=torch.long, device=dev)
            vf_rows.append((reader.text_to_path_functional(txt_v, tm_v, lg_v) * gain).half())
    val_funcs_sub = torch.cat(vf_rows, dim=0)
    _, vcls = np.unique([normalize_sentence_text(val["texts"][i]) for i in val_sub], return_inverse=True)
    val_labels_sub = torch.tensor(vcls, dtype=torch.long, device=dev)
    del reader

    head_params = [p for p in tr.parameters() if p.requires_grad] + list(fl.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.02},
            {"params": head_params, "lr": args.lr, "weight_decay": 0.04},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )
    rng = np.random.default_rng(419)
    lengths = np.asarray([len(v) for v in train["y"]])

    @torch.no_grad()
    def _val_score() -> dict[str, float]:
        text_enc.encoder.eval()
        ema_tr.module.eval()
        ema_fl.module.eval()
        g = torch.Generator(device=dev).manual_seed(777)
        tot_dtw = tot_dyn = tot_sem = tot_env = tot_amp_w = tot_amp_h = 0.0
        cnt = 0
        for st_i in range(0, len(val_sub), 12):
            ix = val_sub[st_i : st_i + 12]
            y_v, m_v, texts_v, lg_v, s3_v = _collate_motion(val, ix, dev)
            txt_v, tm_v = mbart_encode_differentiable(text_enc, texts_v, lg_v, dev)
            gt_v = _unpack_3d_state(s3_v)
            h_tv, dur_v = ema_tr.module.encode_text(txt_v, tm_v, lg_v)
            st_v = ema_tr.module.decode_states(h_tv, tm_v, lg_v, m_v, text_phase=dur_v["psi"])
            y_r = ema_fl.module.sample_rollout(
                st_v["z_kin"], st_v["mu_anchor"], m_v,
                noise=torch.randn(y_v.shape, device=dev, generator=g),
                steps=4, sigma_body=args.sigma_body, sigma_hand=args.sigma_hand,
                codec=codec, scale=scale, fk=fk, use_feedback=True, detach_feedback=True,
            )
            r3d = lexi_rollout_3d_loss(
                y_r, y_v, gt_v, m_v, codec, scale, fk, phase_offset=0,
                min_band=18, band_frac=0.22, dynamics_weight=0.55, saliency_weight=0.16, latent_anchor_weight=0.05,
            )
            env_v = windowed_kinematic_envelope_loss(r3d["pred_state"], gt_v, m_v, under_weight=0.70)
            sv = dual_semantic_margin_loss(
                st_v["mu_anchor"], y_r, m_v,
                val_funcs_sub[st_i : st_i + len(ix)], val_labels_sub[st_i : st_i + len(ix)],
                val_funcs_sub, val_labels_sub, bin_scales=bin_scales, top_k_neg=8, margin=2.0, anchor_share=0.45,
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
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        text_enc.encoder.eval()  # deterministic dropout in base mBART; LoRA dropout handles reg!
        tr.train()
        fl.train()
        fac = cosine_warmup_lr_factor(step, 80, args.steps, 0.10)
        opt.param_groups[0]["lr"] = args.lora_lr * fac
        opt.param_groups[1]["lr"] = args.lr * fac
        opt.zero_grad(set_to_none=True)
        sdtw_acc = env_acc = sem_acc = 0.0

        for _ in range(accum):
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = int(rng.integers(8))
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, mmask, texts, lg, s3 = _collate_motion(train, idx, dev)
            gt_st = _unpack_3d_state(s3)

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                txt, tmask = mbart_encode_differentiable(text_enc, texts, lg, dev)
                h_t, dur_out = tr.encode_text(txt, tmask, lg)
                st_out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=dur_out["psi"].detach())

            y_r1 = fl.sample_rollout(
                st_out["z_kin"], st_out["mu_anchor"], mmask, steps=4,
                sigma_body=args.sigma_body, sigma_hand=args.sigma_hand,
                codec=codec, scale=scale, fk=fk, use_feedback=True, detach_feedback=True,
            )
            r3d_1 = lexi_rollout_3d_loss(
                y_r1, y, gt_st, mmask, codec, scale, fk, phase_offset=step % 2,
                min_band=18, band_frac=0.22, dynamics_weight=0.55, saliency_weight=0.16, latent_anchor_weight=0.05,
            )
            env_1 = windowed_kinematic_envelope_loss(r3d_1["pred_state"], gt_st, mmask, under_weight=0.70)
            sem_1 = dual_semantic_margin_loss(
                st_out["mu_anchor"], y_r1, mmask, funcs_all[idx], labels_all[idx],
                funcs_all, labels_all, bin_scales=bin_scales, top_k_neg=8, margin=2.0, anchor_share=0.45,
            )

            # Paired second rollout for Energy-Score anti-mean-collapse
            y_r2 = fl.sample_rollout(
                st_out["z_kin"], st_out["mu_anchor"], mmask, steps=4,
                sigma_body=args.sigma_body, sigma_hand=args.sigma_hand,
                codec=codec, scale=scale, fk=fk, use_feedback=True, detach_feedback=True,
            )
            r3d_2 = lexi_rollout_3d_loss(
                y_r2, y, gt_st, mmask, codec, scale, fk, phase_offset=step % 2,
                min_band=18, band_frac=0.22, dynamics_weight=0.55, saliency_weight=0.16, latent_anchor_weight=0.05,
            )
            env_2 = windowed_kinematic_envelope_loss(r3d_2["pred_state"], gt_st, mmask, under_weight=0.70)
            rep = energy_score_repulsion_loss(r3d_1["pred_state"], r3d_2["pred_state"], gt_st, mmask, beta=0.20, cap_ratio=0.60)
            sem_2 = dual_semantic_margin_loss(
                st_out["mu_anchor"], y_r2, mmask, funcs_all[idx], labels_all[idx],
                funcs_all, labels_all, bin_scales=bin_scales, top_k_neg=8, margin=2.0, anchor_share=0.45,
            )

            drop_mask = torch.rand(y.shape[0], device=dev) < 0.10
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

            anc_l = anchor_latent_objective(mu_sf, y, mmask)["total"]
            sf_l = articulated_self_flow_loss(fl, ema_fl.module, y, z_sf, mu_sf, mmask, p_asym=0.35, rep_weight=0.08)["total"]
            loss_3d = 0.5 * (r3d_1["total"] + r3d_2["total"])
            loss_env = 0.5 * (env_1["total"] + env_2["total"])
            loss_sem = 0.5 * (sem_1["loss"] + sem_2["loss"])
            loss = loss_3d + 0.35 * loss_env + rep["loss"] + 0.08 * anc_l + 0.16 * sf_l + 0.42 * loss_sem
            (loss / accum).backward()
            sdtw_acc += float(r3d_1["soft_dtw"].item()) / accum
            env_acc += float(loss_env.item()) / accum
            sem_acc += float(loss_sem.item()) / accum

        torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)

        if step == 0 or (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vs = _val_score()
            vscore = vs["dtw"] + 0.35 * vs["dyn"] + 0.25 * vs["sem"] + 0.25 * vs["env"]
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                out_ck = copy.deepcopy(ck)
                out_ck.update(
                    transducer={k: v.detach().cpu().clone() for k, v in ema_tr.module.state_dict().items()},
                    flow_head={k: v.detach().cpu().clone() for k, v in ema_fl.module.state_dict().items()},
                    mbart_lora=_lora_state_dict(text_enc.encoder),
                    mbart_lora_cfg={"start_layer": args.start_layer, "r": args.lora_r, "alpha": float(args.lora_r * 2)},
                    selected_step=best_step,
                    val_rollout_score=best_val,
                )
                atomic_torch_save(out_ck, args.out_dir / f"{args.out_name}.pt")
            print(
                f"mbart-lora step={step+1:4d} sdtw={sdtw_acc:.4f} env={env_acc:.4f} sem={sem_acc:.4f} "
                f"| val_sdtw={vs['dtw']:.4f} val_env={vs['env']:.4f} ampW/H={vs['amp_w']:.2f}/{vs['amp_h']:.2f} "
                f"val_sem={vs['sem']:.4f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


@torch.no_grad()
def cmd_eval_lora(args: argparse.Namespace) -> None:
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

    tc = uc["text_cfg"]
    text_enc = FrozenTextEncoder(
        backend=tc["backend"],
        pretrained=tc.get("pretrained", "facebook/mbart-large-cc25"),
        revision=tc.get("revision"),
        max_tokens=int(tc.get("max_tokens", 288)),
        languages=tuple(tc.get("languages", ("de_DE", "zh_CN", "en_XX"))),
    ).to(dev)
    assert text_enc.encoder is not None
    lcfg = ck["mbart_lora_cfg"]
    inject_mbart_top_lora(text_enc.encoder, start_layer=lcfg["start_layer"], r=lcfg["r"], alpha=lcfg["alpha"])
    text_enc.encoder.load_state_dict(ck["mbart_lora"], strict=False)
    text_enc.encoder.eval()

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
            texts = [val["texts"][i] for i in ix]
            lg = torch.tensor([val["lang"][i] for i in ix], dtype=torch.long, device=dev)
            txt, tmask = mbart_encode_differentiable(text_enc, texts, lg, dev)
            h_t, _ = tr.encode_text(txt, tmask, lg)
            frames, psi = tr.duration_field.predict_frames(h_t, tmask, lg, stride=int(codec.stride))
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
                codec=codec, scale=scale, fk=fk, use_feedback=True, detach_feedback=True,
            )
            poses = codec.decode(scale.inverse(y, mmask), mmask).float().cpu().numpy()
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


@torch.no_grad()
def cmd_eval_test(args: argparse.Namespace) -> None:
    """Official frozen test evaluation for LexiPropFlow + mBART-LoRA (logged to results/test_access_log.jsonl)."""
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(0, True)
    ws = Path("/home/haipd/SLP")
    git = git_info()

    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = yaml.safe_load(Path(CORPORA[args.corpus]).read_text())
    sp = load_sign_smplx_split(cfg, "test")
    ids = [it["name"] for it in sp.inputs]
    texts_all = [it["text"] for it in sp.inputs]
    targets = [sp.targets[i] for i in range(len(sp.inputs))]

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tc = uc["text_cfg"]
    text_enc = FrozenTextEncoder(
        backend=tc["backend"],
        pretrained=tc.get("pretrained", "facebook/mbart-large-cc25"),
        revision=tc.get("revision"),
        max_tokens=int(tc.get("max_tokens", 288)),
        languages=tuple(tc.get("languages", ("de_DE", "zh_CN", "en_XX"))),
    ).to(dev)
    assert text_enc.encoder is not None
    lcfg = ck["mbart_lora_cfg"]
    inject_mbart_top_lora(text_enc.encoder, start_layer=lcfg["start_layer"], r=lcfg["r"], alpha=lcfg["alpha"])
    text_enc.encoder.load_state_dict(ck["mbart_lora"], strict=False)
    text_enc.encoder.eval()

    tr = LexiPropFlowTransducer(**ck["arch"]).to(dev).eval()
    tr.load_state_dict(ck["transducer"], strict=True)
    fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev).eval()
    fl.load_state_dict(ck["flow_head"], strict=True)

    from methods.motion_alignment.core.data import lang_to_id

    def _run_draw(draw_idx: int) -> list[np.ndarray]:
        preds: list[np.ndarray] = []
        for st in range(0, len(sp.inputs), 32):
            chunk = sp.inputs[st : st + 32]
            texts = [str(it["text"]) for it in chunk]
            lg = torch.tensor([lang_to_id(it.get("lang"), it.get("src")) for it in chunk], dtype=torch.long, device=dev)
            txt, tmask = mbart_encode_differentiable(text_enc, texts, lg, dev)
            h_t, _ = tr.encode_text(txt, tmask, lg)
            frames, psi = tr.duration_field.predict_frames(h_t, tmask, lg, stride=int(codec.stride))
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
            for it, ln in zip(chunk, tok_lens.tolist(), strict=True):
                g = torch.Generator().manual_seed(stable_sample_seed(f"{it.get('src', args.corpus)}:{it['name']}", 0, draw_idx))
                noises.append(torch.randn(ln, 96, generator=g))
            noise = pad_sequence(noises, batch_first=True).to(dev)
            y = sample_rollout_cfg(
                fl, out["z_kin"], out["mu_anchor"], mmask,
                z_uncond=z_u, mu_uncond=mu_u, cfg_scale=float(args.cfg_scale),
                noise=noise, steps=4, sigma_body=args.sigma_body, sigma_hand=args.sigma_hand,
                codec=codec, scale=scale, fk=fk, use_feedback=True, detach_feedback=True,
            )
            poses = codec.decode(scale.inverse(y, mmask), mmask).float().cpu().numpy()
            for row, nf in zip(poses, frames.tolist(), strict=True):
                preds.append(np.ascontiguousarray(row[:nf], dtype=np.float32))
        return preds

    preds = _run_draw(0)
    preds_d2 = _run_draw(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out_dir / "run"
    pred_dir.mkdir(exist_ok=True)
    npz_path = pred_dir / "predictions.npz"
    np.savez(npz_path, **dict(zip(ids, preds, strict=True)))

    scores = evaluate(
        preds, targets,
        [
            "soke_dtw_jpe_hand", "soke_dtw_jpe_body", "soke_dtw_jpe_all",
            "soke_dtw_pa_jpe_hand", "soke_dtw_pa_jpe_body", "soke_dtw_pa_jpe_body_ua",
            "soke_speed_ratio_hand", "soke_speed_ratio_body", "soke_accel_ratio_hand", "soke_accel_ratio_body",
        ],
    )
    gt_f = np.asarray([len(t) for t in targets], dtype=np.float64)
    pr_f = np.asarray([len(p) for p in preds], dtype=np.float64)
    scores["dur_mae_frames"] = float(np.abs(pr_f - gt_f).mean())
    scores["dur_len_ratio"] = float(pr_f.mean() / gt_f.mean())
    scores.update(compute_realism_audit(preds, targets, fk, preds_draw2=preds_d2, device=dev))

    per = soke_protocol_scores(preds, targets)
    per_arrays = {"body": per["jpe_body"], "hand": 0.5 * (per["jpe_lhand"] + per["jpe_rhand"]), "all": per["jpe_all"]}
    np.savez(pred_dir / "per_clip.npz", **per_arrays, lengths=list(map(len, preds)))

    manifest = {"corpus": args.corpus, "split": "test", "ids": ids, "texts": texts_all, "runs": {"lexi_lora": str(pred_dir.resolve())}}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest))
    subprocess.run(
        [str(ws / "third_party/MaDiS/.venv/bin/python"), str(ws / "configs/experiments/motion_alignment/eval_frozen.py"), "--score-archives", "--workspace", str(ws), "--out", str(args.out_dir.resolve())],
        check=True, stdout=(args.out_dir / "siclip.log").open("w"), stderr=subprocess.STDOUT,
    )
    clip_res = json.loads((args.out_dir / "siclip.json").read_text())
    scores.update(clip_res["scores"]["lexi_lora"]["recall"])
    per_arrays["R@1"] = 100.0 * (np.asarray(clip_res["scores"]["lexi_lora"]["ranks_zero_based"]) == 0)

    clusters = [t.strip() for t in texts_all]
    batch_groups = np.arange(len(ids)) // int(clip_res["batch_size"])
    paired_vs = {}
    if args.lexi_base_dir is not None and (args.lexi_base_dir / "run/per_clip.npz").is_file():
        b_per = np.load(args.lexi_base_dir / "run/per_clip.npz")
        b_clip = json.loads((args.lexi_base_dir / "siclip.json").read_text())["scores"]["lexipropflow"]
        b_r1 = 100.0 * (np.asarray(b_clip["ranks_zero_based"]) == 0)
        paired_vs["lexipropflow_frozen_mbart"] = {
            "body": cluster_bootstrap_ci(per_arrays["body"] - b_per["body"], clusters, n_boot=10000)[:3],
            "hand": cluster_bootstrap_ci(per_arrays["hand"] - b_per["hand"], clusters, n_boot=10000)[:3],
            "all": cluster_bootstrap_ci(per_arrays["all"] - b_per["all"], clusters, n_boot=10000)[:3],
            "R@1": cluster_bootstrap_ci(per_arrays["R@1"] - b_r1, batch_groups, n_boot=10000)[:3],
        }

    with args.ckpt.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with (ws / "results/test_access_log.jsonl").open("a") as f:
        f.write(json.dumps({
            "time": datetime.now().isoformat(timespec="seconds"), "event": "evaluated",
            "method": "motion_alignment", "submethod": "lexipropflow_mbart_lora",
            "data": f"{args.corpus}_smplx", "seed": 0, "commit": git["commit"],
            "experiment": f"{args.corpus}_frozen_lexipropflow_mbart_lora_test",
            "run_dir": str(args.out_dir), "checkpoint_sha256": sha, "n": len(ids), "metrics": scores,
        }) + "\n")
    summary = {"corpus": args.corpus, "split": "test", "n": len(ids), "metrics": scores, "paired_delta_ci95_vs": paired_vs}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("finetune-lora")
    p1.add_argument("folder", type=Path)
    p1.add_argument("out_dir", type=Path)
    p1.add_argument("codec_pt", type=Path)
    p1.add_argument("init_ckpt", type=Path)
    p1.add_argument("reader_pt", type=Path)
    p1.add_argument("--out-name", default="s3_lexi_mbart_lora")
    p1.add_argument("--steps", type=int, default=1800)
    p1.add_argument("--batch", type=int, default=6)
    p1.add_argument("--grad-accum", type=int, default=2)
    p1.add_argument("--interval", type=int, default=300)
    p1.add_argument("--start-layer", type=int, default=6)
    p1.add_argument("--lora-r", type=int, default=32)
    p1.add_argument("--lora-lr", type=float, default=1.0e-4)
    p1.add_argument("--lr", type=float, default=5.0e-5)
    p1.add_argument("--sigma-body", type=float, default=0.28)
    p1.add_argument("--sigma-hand", type=float, default=0.55)

    p2 = sub.add_parser("eval-lora")
    p2.add_argument("folder", type=Path)
    p2.add_argument("out_dir", type=Path)
    p2.add_argument("codec_pt", type=Path)
    p2.add_argument("ckpt", type=Path)
    p2.add_argument("--corpus", choices=list(CORPORA), required=True)
    p2.add_argument("--sigma-body", type=float, default=0.28)
    p2.add_argument("--sigma-hand", type=float, default=0.55)
    p2.add_argument("--cfg-scale", type=float, default=1.0)
    p2.add_argument("--tag", required=True)

    p3 = sub.add_parser("eval-test")
    p3.add_argument("out_dir", type=Path)
    p3.add_argument("codec_pt", type=Path)
    p3.add_argument("ckpt", type=Path)
    p3.add_argument("--corpus", choices=list(CORPORA), required=True)
    p3.add_argument("--sigma-body", type=float, default=0.28)
    p3.add_argument("--sigma-hand", type=float, default=0.55)
    p3.add_argument("--cfg-scale", type=float, default=1.0)
    p3.add_argument("--lexi-base-dir", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "finetune-lora":
        cmd_finetune_lora(args)
    elif args.cmd == "eval-lora":
        cmd_eval_lora(args)
    elif args.cmd == "eval-test":
        cmd_eval_test(args)


if __name__ == "__main__":
    main()
