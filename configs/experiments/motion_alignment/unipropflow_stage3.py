"""Stage-3 Anti-Regression-to-Mean training & Realism-Audited validation driver for Method 7 (UniPropFlow).

Implements the 3-pillar anti-mean-collapse Stage-3 rollout objective on top of Stage-2B Continuous GET:
  1. Strictly Proper 3D Energy-Score Soft-DTW (M=2 paired independent rollouts + low-pass GT-capped repulsion)
  2. 3D Kinematic Envelope & Hold-Stroke Preservation (asymmetric log-ratio std, peak90, multi-scale stroke energy)
  3. Unconditional-Null Dropout (p_uncond=0.10) + On-Manifold Mid-Step CFG (w in [1.0, 1.4])
  + Full Anti-Gaming Realism Audit on val (amp_ratio, peak90_ratio, handshape_var_ratio, draw_diversity_wrist_cm,
    dur_len_ratio, dur_mae_frames, 10 SOKE metrics, MaDiS SiCLIP R@1/R@5/R@10).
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
from methods.motion_alignment.articulated_bridge_field.semantic_reader import ContrastiveLinearPathReader
from methods.motion_alignment.core.codec import build_codec
from methods.motion_alignment.core.data import normalize_sentence_text
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.core.optim import ModelEMA, atomic_torch_save, cosine_warmup_lr_factor
from methods.motion_alignment.kineflow_llm import (
    ArticulatedKinematicFlowHead,
    anchor_latent_objective,
    articulated_self_flow_loss,
    rollout_3d_phonological_loss,
)
from methods.motion_alignment.propflow_sign import PropFlowTransducer
from methods.motion_alignment.unipropflow import (
    compute_realism_audit,
    dual_semantic_margin_loss,
    energy_score_repulsion_loss,
    kinematic_envelope_loss,
    make_null_text,
    sample_rollout_cfg,
)
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed

CORPORA = {
    "phoenix": ("configs/data/phoenix_smplx.yaml", "outputs/runs/phoenix_a4_full_seed0/motion_alignment/seed0_20261216-211100-879512"),
    "csl": ("configs/data/csl_smplx.yaml", "outputs/motion_alignment/a4p5_csl_h2s_20261217/csl/a4"),
    "how2sign": ("configs/data/how2sign_smplx_soke.yaml", "outputs/motion_alignment/a4p5_csl_h2s_20261217/how2sign/a4"),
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


def cmd_finetune_sharp(args: argparse.Namespace) -> None:
    """Stage-3 Anti-Regression-to-Mean 3D Rollout Fine-Tuning (Energy-Score Soft-DTW + Envelope + CFG)."""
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

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tr = PropFlowTransducer(**ck["arch"]).to(dev)
    tr.load_state_dict(ck["transducer"], strict=True)
    tr.duration_field.requires_grad_(False)
    fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev)
    fl.load_state_dict(ck["flow_head"], strict=True)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)

    r_ck = torch.load(args.folder / "contrastive_reader.pt", map_location="cpu", weights_only=True)
    assert r_ck["names"] == train["name"] and r_ck["stats"] == train["stats"]
    funcs_all = r_ck["functionals"].to(dev)
    bin_scales = tuple(r_ck["bin_scales"])
    _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
    labels_all = torch.tensor(classes, dtype=torch.long, device=dev)

    val_sub = np.linspace(0, len(val["y"]) - 1, min(144, len(val["y"])), dtype=int).tolist()
    reader = ContrastiveLinearPathReader(
        text_dim=val["text"][0].shape[-1],
        latent_dim=96,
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
            r3d = rollout_3d_phonological_loss(
                y_r,
                y_v,
                gt_v,
                m_v,
                codec,
                scale,
                fk,
                phase_offset=0,
                band=args.band,
                direct_weight=0.0,
                handshape_weight=0.25,
                dynamics_weight=args.dynamics_weight,
                latent_anchor_weight=args.lat_anchor_weight,
            )
            env_v = kinematic_envelope_loss(r3d["pred_state"], gt_v, m_v, under_weight=args.under_weight)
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
        return {
            "dtw": tot_dtw / d,
            "dyn": tot_dyn / d,
            "sem": tot_sem / d,
            "env": tot_env / d,
            "amp_w": tot_amp_w / d,
            "amp_h": tot_amp_h / d,
        }

    best_val, best_step = float("inf"), 0
    best_tr = copy.deepcopy(ema_tr.module.state_dict())
    best_fl = copy.deepcopy(ema_fl.module.state_dict())
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        tr.train()
        fl.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, 80, args.steps, 0.10)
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

            # Rollout 1 (always)
            y_roll_1 = fl.sample_rollout(
                st_out["z_kin"],
                st_out["mu_anchor"],
                mmask,
                steps=4,
                sigma_body=args.sigma_body,
                sigma_hand=args.sigma_hand,
                codec=codec,
                scale=scale,
                fk=fk,
                use_feedback=True,
                detach_feedback=True,
            )
            r3d_1 = rollout_3d_phonological_loss(
                y_roll_1,
                y,
                gt_st,
                mmask,
                codec,
                scale,
                fk,
                phase_offset=step % 2,
                band=args.band,
                direct_weight=0.0,
                handshape_weight=0.25,
                dynamics_weight=args.dynamics_weight,
                latent_anchor_weight=args.lat_anchor_weight,
            )

            env_1 = kinematic_envelope_loss(r3d_1["pred_state"], gt_st, mmask, under_weight=args.under_weight)
            loss_3d = r3d_1["total"]
            loss_env = env_1["total"]
            loss_rep = loss_3d.new_zeros(())
            pair_d = 0.0

            # Pillar 1: Strictly Proper 3D Energy-Score Soft-DTW (M=2 paired independent rollouts!)
            if use_energy:
                y_roll_2 = fl.sample_rollout(
                    st_out["z_kin"],
                    st_out["mu_anchor"],
                    mmask,
                    steps=4,
                    sigma_body=args.sigma_body,
                    sigma_hand=args.sigma_hand,
                    codec=codec,
                    scale=scale,
                    fk=fk,
                    use_feedback=True,
                    detach_feedback=True,
                )
                r3d_2 = rollout_3d_phonological_loss(
                    y_roll_2,
                    y,
                    gt_st,
                    mmask,
                    codec,
                    scale,
                    fk,
                    phase_offset=step % 2,
                    band=args.band,
                    direct_weight=0.0,
                    handshape_weight=0.25,
                    dynamics_weight=args.dynamics_weight,
                    latent_anchor_weight=args.lat_anchor_weight,
                )
                env_2 = kinematic_envelope_loss(r3d_2["pred_state"], gt_st, mmask, under_weight=args.under_weight)
                rep = energy_score_repulsion_loss(
                    r3d_1["pred_state"],
                    r3d_2["pred_state"],
                    gt_st,
                    mmask,
                    beta=args.energy_beta,
                    cap_ratio=args.energy_cap,
                )
                loss_3d = 0.5 * (r3d_1["total"] + r3d_2["total"])
                loss_env = 0.5 * (env_1["total"] + env_2["total"])
                loss_rep = rep["loss"]
                pair_d = float(rep["pair_dist_norm"].item())
                sem_out_2 = dual_semantic_margin_loss(
                    st_out["mu_anchor"],
                    y_roll_2,
                    mmask,
                    funcs_all[idx],
                    labels_all[idx],
                    funcs_all,
                    labels_all,
                    bin_scales=bin_scales,
                    top_k_neg=8,
                    margin=2.0,
                    anchor_share=args.anchor_sem_share,
                )
            else:
                sem_out_2 = None

            sem_out_1 = dual_semantic_margin_loss(
                st_out["mu_anchor"],
                y_roll_1,
                mmask,
                funcs_all[idx],
                labels_all[idx],
                funcs_all,
                labels_all,
                bin_scales=bin_scales,
                top_k_neg=8,
                margin=2.0,
                anchor_share=args.anchor_sem_share,
            )
            loss_sem = 0.5 * (sem_out_1["loss"] + sem_out_2["loss"]) if sem_out_2 is not None else sem_out_1["loss"]

            # Pillar 3: Unconditional-Null Dropout (p_uncond) on Flow-Matching & Anchor for CFG!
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
            print(
                f"sharp-ft step={step+1:4d} sdtw={sdtw_acc:.4f} env={env_acc:.4f} pairD={rep_acc:.3f} sem={sem_acc:.4f} "
                f"| val_sdtw={vs['dtw']:.4f} val_env={vs['env']:.4f} ampW/H={vs['amp_w']:.2f}/{vs['amp_h']:.2f} "
                f"val_sem={vs['sem']:.4f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    out_ck = dict(ck)
    out_ck.update(
        transducer=best_tr,
        flow_head=best_fl,
        finetune_steps=args.steps,
        selected_step=best_step,
        val_rollout_score=best_val,
        anti_collapse_cfg={
            "envelope_weight": float(args.envelope_weight),
            "under_weight": float(args.under_weight),
            "energy_beta": float(args.energy_beta),
            "energy_cap": float(args.energy_cap),
            "uncond_drop": float(args.uncond_drop),
        },
    )
    atomic_torch_save(out_ck, args.folder / f"{args.out_name}.pt")
    print(f"Saved {args.folder / (args.out_name + '.pt')} (best step {best_step})", flush=True)


@torch.no_grad()
def cmd_eval_audit(args: argparse.Namespace) -> None:
    """Full val evaluation: 10 SOKE metrics + MaDiS SiCLIP + Duration + Anti-Regression-to-Mean Realism Audit."""
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.folder / f"{args.arm}.pt", map_location="cpu", weights_only=True)
    ds_yaml, _ = CORPORA[args.corpus]
    cfg = yaml.safe_load(Path(ds_yaml).read_text())

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tr = PropFlowTransducer(**ck["arch"]).to(dev).eval()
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
                fl,
                out["z_kin"],
                out["mu_anchor"],
                mmask,
                z_uncond=z_u,
                mu_uncond=mu_u,
                cfg_scale=float(args.cfg_scale),
                noise=noise,
                steps=4,
                sigma_body=args.sigma_body,
                sigma_hand=args.sigma_hand,
                codec=codec,
                scale=scale,
                fk=None if args.no_feedback else fk,
                use_feedback=not args.no_feedback,
                detach_feedback=True,
            )
            poses = codec.decode(scale.inverse(y, mmask), mmask).float().cpu().numpy()
            for row, nf in zip(poses, frames.tolist(), strict=True):
                preds.append(row[:nf].copy())
        return preds, used_frames

    preds, used_frames = _run_draw(0)
    preds_d2, _ = _run_draw(1)

    tag = args.tag or f"{args.arm}_{args.corpus}_cfg{args.cfg_scale:.2f}"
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

    # Anti-Regression-to-Mean Realism Audit!
    scores.update(compute_realism_audit(preds, targets, fk, preds_draw2=preds_d2, device=dev))

    siclip_out = args.folder / f"{tag}_siclip.json"
    subprocess.run(
        [
            "third_party/MaDiS/.venv/bin/python",
            "configs/experiments/morae_slp/score_ssl_siclip.py",
            "--corpus",
            args.corpus,
            "--archive",
            f"{tag}={npz_path}",
            "--output",
            str(siclip_out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    scores.update(json.loads(siclip_out.read_text())["scores"][tag]["recall"])
    npz_path.unlink(missing_ok=True)
    siclip_out.unlink(missing_ok=True)

    (args.folder / f"{tag}_val_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(f"[{tag}] " + json.dumps(scores, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("finetune-sharp")
    p1.add_argument("folder", type=Path)
    p1.add_argument("codec_pt", type=Path)
    p1.add_argument("init_ckpt", type=Path)
    p1.add_argument("--out-name", default="s3_uni_sharp")
    p1.add_argument("--steps", type=int, default=2000)
    p1.add_argument("--batch", type=int, default=6)
    p1.add_argument("--grad-accum", type=int, default=2)
    p1.add_argument("--interval", type=int, default=200)
    p1.add_argument("--lr", type=float, default=1.0e-4)
    p1.add_argument("--seed", type=int, default=211)
    p1.add_argument("--sigma-body", type=float, default=0.28)
    p1.add_argument("--sigma-hand", type=float, default=0.55)
    p1.add_argument("--band", type=int, default=18)
    p1.add_argument("--dynamics-weight", type=float, default=0.55)
    p1.add_argument("--lat-anchor-weight", type=float, default=0.06)
    p1.add_argument("--envelope-weight", type=float, default=0.35)
    p1.add_argument("--under-weight", type=float, default=0.65)
    p1.add_argument("--energy-beta", type=float, default=0.22)
    p1.add_argument("--energy-cap", type=float, default=0.65)
    p1.add_argument("--uncond-drop", type=float, default=0.10)
    p1.add_argument("--semantic-weight", type=float, default=0.34)
    p1.add_argument("--val-sem-weight", type=float, default=0.25)
    p1.add_argument("--val-env-weight", type=float, default=0.25)
    p1.add_argument("--anchor-sem-share", type=float, default=0.45)

    p2 = sub.add_parser("eval-audit")
    p2.add_argument("folder", type=Path)
    p2.add_argument("codec_pt", type=Path)
    p2.add_argument("--corpus", choices=list(CORPORA), required=True)
    p2.add_argument("--arm", required=True)
    p2.add_argument("--sigma-body", type=float, default=0.28)
    p2.add_argument("--sigma-hand", type=float, default=0.55)
    p2.add_argument("--cfg-scale", type=float, default=1.0)
    p2.add_argument("--use-a4-duration", action="store_true")
    p2.add_argument("--no-feedback", action="store_true")
    p2.add_argument("--tag", default=None)

    args = ap.parse_args()
    if args.cmd == "finetune-sharp":
        cmd_finetune_sharp(args)
    elif args.cmd == "eval-audit":
        cmd_eval_audit(args)


if __name__ == "__main__":
    main()
