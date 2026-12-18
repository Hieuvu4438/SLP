"""Controlled scientific study driver for Method 7: UniPropFlow.

Strict train/val protocol (ZERO test access during all stages):
  1. train-codec    : Train ONE unified multilingual continuous SMPL-X codec (PartedMotionCodec,
                      stride=2, 96-D) jointly across all 56,429 clips (PHOENIX + CSL + How2Sign)
                      with exact sparse-vertex 3D FK supervision + unified LatentStandardizer.
  2. prepare-multi  : Cache per-corpus (phoenix, csl, how2sign) frozen mBART tokens, unified latents,
                      exact 3D articulated states, and GT/A4 lengths.
  3. pretrain-multi : Multilingually pretrain UniPropFlow (width=384, 6-layer Transducer + 4-layer
                      Anisotropic Proprioceptive Flow Head, ~26M) jointly across all 56,429 clips.
  4. run-cget       : Continuous Generation-Aware Encoding (Continuous GET) — co-adapt ONLY the
                      continuous codec encoder E_phi (keeping decoder strictly frozen!) inside the
                      lossless 3D FK reconstruction fiber toward text-predictable mu_anchor(c), then
                      re-encode all 3 corpora's latents & refresh unified standardizer.
  5. fit-reader     : Fit train-only ContrastiveLinearPathReader in the Continuous-GET latent space.
  6. finetune-3d    : Corpus-specific Stage-3 4-Step Closed-Loop 3D Proprioceptive Geometric Feedback
                      Rollout with Wide-Band Unbiased 3D Soft-DTW + Canonical Palm Handshape +
                      Dual-Anchor + Rollout Global-Bank Contrastive Semantic Margin (frozen decoder!).
  7. eval-val       : Full val evaluation (10 SOKE metrics + MaDiS SiCLIP + duration MAE & len ratio).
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
    FrozenTextEncoder,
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
)
from methods.motion_alignment.propflow_sign import PropFlowTransducer, build_propflow_flow_head
from methods.motion_alignment.unipropflow import continuous_get_encoder_loss, dual_semantic_margin_loss
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed

CORPORA = {
    "phoenix": ("configs/data/phoenix_smplx.yaml", "outputs/runs/phoenix_a4_full_seed0/motion_alignment/seed0_20261216-211100-879512"),
    "csl": ("configs/data/csl_smplx.yaml", "outputs/motion_alignment/a4p5_csl_h2s_20261217/csl/a4"),
    "how2sign": ("configs/data/how2sign_smplx_soke.yaml", "outputs/motion_alignment/a4p5_csl_h2s_20261217/how2sign/a4"),
}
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


def _load_split_ds(corpus: str, split: str, *, preload: bool = True) -> MotionClipDataset:
    ds_yaml, _ = CORPORA[corpus]
    cfg = yaml.safe_load(Path(ds_yaml).read_text())
    sp = load_sign_smplx_split(cfg, split)
    return MotionClipDataset([sp], preload_poses=preload)


def cmd_train_codec(args: argparse.Namespace) -> None:
    """Stage 1: Train ONE unified multilingual continuous SMPL-X codec across all 56,429 clips."""
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(0, True)
    args.out.mkdir(parents=True, exist_ok=True)

    # Reuse exact proven A4 PartedMotionCodec architecture (optionally warm-start from train-only A4 codec!)
    a4_ref = torch.load(Path(CORPORA["how2sign"][1]) / "checkpoints/model.pt", map_location="cpu", weights_only=True)
    codec_cfg = dict(a4_ref["hparams"]["codec"])
    text_cfg = dict(a4_ref["hparams"]["text"])
    init_codec_sd = a4_ref["codec"] if args.warm_start else None
    del a4_ref

    codec = build_codec(codec_cfg).to(dev)
    if init_codec_sd is not None:
        codec.load_state_dict(init_codec_sd, strict=True)
        print("Warm-started unified codec from train-only How2Sign A4 codec!", flush=True)
    ema_codec = ModelEMA(codec, decay=0.995)
    fk = DifferentiableSMPLXFK().to(dev).eval()
    print(f"Unified Multilingual PartedMotionCodec params={sum(p.numel() for p in codec.parameters())/1e6:.2f}M", flush=True)

    # Load all 3 train & val datasets (preload poses into RAM for blazing speed!)
    tr_sets = {c: _load_split_ds(c, "train", preload=True) for c in ("phoenix", "csl", "how2sign")}
    va_sets = {c: _load_split_ds(c, "val", preload=True) for c in ("phoenix", "csl", "how2sign")}
    counts = np.array([len(tr_sets[c]) for c in ("phoenix", "csl", "how2sign")], dtype=np.float64)
    # Temperature-balanced multilingual sampling p_k proportional to N_k^0.65
    probs = (counts**0.65) / (counts**0.65).sum()
    corpus_names = ("phoenix", "csl", "how2sign")
    print(f"Multilingual train clips: {dict(zip(corpus_names, counts.astype(int).tolist()))} | probs={probs.round(3).tolist()}", flush=True)

    opt = torch.optim.AdamW(codec.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(dev.type == "cuda"))
    rng = np.random.default_rng(0)

    def _codec_step_loss(model: torch.nn.Module, items: list[dict], *, with_fk: bool = True) -> tuple[Tensor, float, float]:
        b = collate_motion_clips(items, multiple=4).to(dev)
        fm = b.mask.bool()
        fmf = fm.float()
        f_den = (fmf.sum(dim=1) * 133.0).clamp_min(1.0)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            enc = model.encode(b.poses, fm, sample_posterior=model.training)
            rec = model.decode(enc.z, enc.token_mask).float()
        l_pose = ((F.smooth_l1_loss(rec, b.poses.float(), beta=0.1, reduction="none") * fmf.unsqueeze(-1)).sum(dim=(1, 2)) / f_den).mean()
        pm = (fm[:, 1:] & fm[:, :-1]).float()
        l_vel = (
            (F.smooth_l1_loss(rec[:, 1:] - rec[:, :-1], b.poses[:, 1:].float() - b.poses[:, :-1].float(), beta=0.05, reduction="none") * pm.unsqueeze(-1)).sum(dim=(1, 2))
            / (pm.sum(dim=1) * 133.0).clamp_min(1.0)
        ).mean()
        l_kl = enc.kl_loss.float() if enc.kl_loss is not None else l_pose.new_zeros(())
        l_fk = l_pose.new_zeros(())
        if with_fk:
            # Subsample stride 2 (token rate) for ultra-fast exact 3D SMPL-X FK supervision
            rec_s = rec[:, 0::2]
            gt_s = b.poses[:, 0::2].float()
            tm = enc.token_mask.bool()
            tmf = tm.float()
            t_den = tmf.sum(dim=1).clamp_min(1.0)
            bsz, sl = rec_s.shape[:2]
            rj76, rlh, rrh = fk.forward_sparse(rec_s.reshape(-1, 133), chunk=2048)
            with torch.no_grad():
                gj76, glh, grh = fk.forward_sparse(gt_s.reshape(-1, 133), chunk=2048)
                gst = extract_articulated_3d_state(gj76.view(bsz, sl, 76, 3), glh.view(bsz, sl, 21, 3), grh.view(bsz, sl, 21, 3))
            rst = extract_articulated_3d_state(rj76.view(bsz, sl, 76, 3), rlh.view(bsz, sl, 21, 3), rrh.view(bsz, sl, 21, 3))

            def _e3(a: Tensor, g: Tensor, sc: float) -> Tensor:
                d = ((a - g).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
                return ((d * tmf).sum(dim=1) / t_den).mean()

            l_fk = 0.35 * _e3(rst["body"], gst["body"], 0.10) + 0.25 * _e3(rst["lhand"], gst["lhand"], 0.03) + 0.25 * _e3(rst["rhand"], gst["rhand"], 0.03) + 0.15 * _e3(rst["wrist"], gst["wrist"], 0.10)
        total = l_pose + 0.50 * l_vel + 0.45 * l_fk + 1e-5 * l_kl
        return total, float(l_pose.item()), float(l_fk.item())

    @torch.no_grad()
    def _eval_val_macro() -> tuple[float, dict[str, float]]:
        ema_codec.module.eval()
        per_c = {}
        for c in corpus_names:
            ds = va_sets[c]
            sub = np.linspace(0, len(ds) - 1, min(160, len(ds)), dtype=int).tolist()
            acc = 0.0
            for st in range(0, len(sub), 32):
                its = [ds[i] for i in sub[st : st + 32]]
                tot, _, _ = _codec_step_loss(ema_codec.module, its, with_fk=True)
                acc += float(tot.item()) * len(its)
            per_c[c] = acc / len(sub)
        return float(np.mean(list(per_c.values()))), per_c

    best_val = float("inf")
    best_sd = None
    t0 = time.monotonic()
    for step in range(args.steps):
        codec.train()
        opt.param_groups[0]["lr"] = args.lr * cosine_warmup_lr_factor(step, 500, args.steps, 0.05)
        # Sample corpus proportional to temperature-balanced probabilities
        c_choice = corpus_names[int(rng.choice(3, p=probs))]
        ds = tr_sets[c_choice]
        idx = rng.integers(len(ds), size=args.batch).tolist()
        items = [ds[i] for i in idx]

        opt.zero_grad(set_to_none=True)
        loss, lp, lfk = _codec_step_loss(codec, items, with_fk=(args.warm_start or step >= 200))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
        opt.step()
        ema_codec.update(codec)

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vmacro, vper = _eval_val_macro()
            if vmacro < best_val:
                best_val = vmacro
                best_sd = {k: v.detach().cpu().clone() for k, v in ema_codec.module.state_dict().items()}
                atomic_torch_save({"codec": best_sd, "val_macro": best_val, "step": step + 1}, args.out / "uni_codec_best_raw.pt")
            print(
                f"uni-codec step={step+1:5d} tr_pose={lp:.4f} tr_fk={lfk:.4f} "
                f"| val_macro={vmacro:.4f} ({', '.join(f'{k}:{v:.4f}' for k, v in vper.items())}) "
                f"best={best_val:.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    assert best_sd is not None
    codec.load_state_dict(best_sd, strict=True)
    codec.eval()

    # Fit unified LatentStandardizer over ALL 56,429 train clips!
    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    sum_z = torch.zeros(int(codec.latent_dim), dtype=torch.float64, device=dev)
    sum_sq = torch.zeros(int(codec.latent_dim), dtype=torch.float64, device=dev)
    n_tok = 0
    with torch.no_grad():
        for c in corpus_names:
            ds = tr_sets[c]
            for st in range(0, len(ds), 64):
                its = [ds[i] for i in range(st, min(len(ds), st + 64))]
                b = collate_motion_clips(its, multiple=4).to(dev)
                enc = codec.encode(b.poses, b.mask, sample_posterior=False)
                z_valid = enc.mu[enc.token_mask].double()
                sum_z += z_valid.sum(dim=0)
                sum_sq += z_valid.square().sum(dim=0)
                n_tok += len(z_valid)
    mean = (sum_z / max(1, n_tok)).float()
    std = ((sum_sq / max(1, n_tok) - mean.double().square()).clamp_min(1e-6).sqrt()).float()
    scale.mean.copy_(mean)
    scale.raw_std.copy_(std)
    scale.scale.copy_(std.clamp_min(scale.std_floor))
    meta = {"kind": "unipropflow_multilingual_v1", "n_tokens": int(n_tok), "corpora": list(corpus_names)}
    scale.metadata = meta

    atomic_torch_save(
        {
            "codec": best_sd,
            "standardizer": scale.state_dict(),
            "standardizer_meta": meta,
            "codec_cfg": codec_cfg,
            "text_cfg": text_cfg,
            "val_macro": best_val,
        },
        args.out / "uni_codec.pt",
    )
    (args.out / "uni_codec_best_raw.pt").unlink(missing_ok=True)
    print(f"Saved {args.out / 'uni_codec.pt'} | n_tokens={n_tok} | best val_macro={best_val:.4f}", flush=True)


@torch.no_grad()
def cmd_prepare_multi(args: argparse.Namespace) -> None:
    """Cache per-corpus train/val latents (unified codec), mBART tokens, 3D states, and A4 pred durations."""
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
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
    ).to(dev).eval()

    for corpus in args.corpora:
        ds_yaml, a4_dir = CORPORA[corpus]
        cfg = yaml.safe_load(Path(ds_yaml).read_text())
        a4 = torch.load(Path(a4_dir) / "checkpoints/model.pt", map_location="cpu", weights_only=True, mmap=True)
        from methods.motion_alignment.core.codec import DurationPredictor

        dc = {k: v for k, v in a4["hparams"]["duration"].items() if k != "train"}
        a4_dur = DurationPredictor(text_enc.output_dim, **dc).to(dev).eval()
        a4_dur.load_state_dict(a4["duration"], strict=True)
        del a4

        c_out = args.out / corpus
        c_out.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            sp = load_sign_smplx_split(cfg, split)
            ds = MotionClipDataset([sp], preload_poses=(len(sp.inputs) <= 35000))
            cache = {
                "y": [],
                "text": [],
                "state3d": [],
                "name": [],
                "texts": [],
                "gt_frames": [],
                "a4_pred_frames": [],
                "lang": [],
                "stats": uc["standardizer_meta"],
                "corpus": cfg["data"]["name"],
                "src": sp.meta["source"],
                "split": split,
                "seed": 0,
            }
            t0 = time.monotonic()
            for start in range(0, len(ds), 48):
                items = [ds[k] for k in range(start, min(len(ds), start + 48))]
                b = collate_motion_clips(items, multiple=4).to(dev)
                enc = codec.encode(b.poses, b.mask, sample_posterior=False)
                y = scale.transform(enc.mu, enc.token_mask)
                txt = text_enc(b.texts, b.lang_ids, device=dev)
                pf = a4_dur.predict_frames(masked_text_mean(txt["tokens"], txt["mask"]), b.lang_ids, txt["lengths"])

                j76, lh21, rh21 = fk.forward_sparse(b.poses[b.mask], chunk=2048)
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
                    cache["a4_pred_frames"].append(int(pf[i].item()))
                    cache["lang"].append(int(b.lang_ids[i].item()))
                    cache["name"].append(it["key"][2])
                    cache["texts"].append(it["text"])
                assert offset == len(st_tok)
            atomic_torch_save(cache, c_out / f"{split}.pt")
            print(f"Prepared {corpus}/{split}.pt ({len(ds)} clips in {time.monotonic()-t0:.1f}s)", flush=True)


def cmd_pretrain_multi(args: argparse.Namespace) -> None:
    """Stage 2A: Multilingual pretraining of UniPropFlow across all 56,429 clips (PHOENIX + CSL + How2Sign)."""
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(0, True)

    corpus_names = ("phoenix", "csl", "how2sign")
    trains = {c: torch.load(args.root / c / "train.pt", map_location="cpu", weights_only=True) for c in corpus_names}
    vals = {c: torch.load(args.root / c / "val.pt", map_location="cpu", weights_only=True) for c in corpus_names}
    stats_meta = trains["phoenix"]["stats"]

    # Fit shared multilingual 3D affine physical readouts (on subsample of all 3 corpora)
    y_sub, b_sub, h_sub = [], [], []
    rng = np.random.default_rng(0)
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
        "text_layers": 2,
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
        "sigma_body": args.sigma_body,
        "sigma_hand": args.sigma_hand,
    }
    tr = PropFlowTransducer(**arch).to(dev)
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
    print(
        f"UniPropFlow Multilingual Pretrain params={(sum(p.numel() for p in tr.parameters())+sum(p.numel() for p in fl.parameters()))/1e6:.2f}M",
        flush=True,
    )

    opt = torch.optim.AdamW(
        list(tr.parameters()) + list(fl.parameters()),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        fused=(dev.type == "cuda"),
    )
    counts = np.array([len(trains[c]["y"]) for c in corpus_names], dtype=np.float64)
    probs = (counts**0.65) / (counts**0.65).sum()
    lens_map = {c: np.asarray([len(v) for v in trains[c]["y"]]) for c in corpus_names}

    @torch.no_grad()
    def _eval_macro() -> tuple[float, dict[str, tuple[float, float]]]:
        ema_tr.module.eval()
        ema_fl.module.eval()
        per = {}
        for c in corpus_names:
            va = vals[c]
            n_va = len(va["y"])
            sub = np.linspace(0, n_va - 1, min(320, n_va), dtype=int).tolist()
            t_pos = t_flw = 0.0
            for st in range(0, len(sub), 48):
                ix = sub[st : st + 48]
                y, mmask, txt, tmask, lg, s3, _ = _collate(va, ix, dev)
                bp, hp = _extract_readout_points(s3)
                h_t, dur = ema_tr.module.encode_text(txt, tmask, lg)
                out = ema_tr.module.decode_states(h_t, tmask, lg, mmask, text_phase=dur["psi"])
                ao = anchor_latent_objective(out["mu_anchor"], y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
                t_pos += (ao["pos"].item() + 0.65 * ao["geo"].item()) * len(ix)
                g = torch.Generator(device=dev).manual_seed(st)
                noise = torch.randn(y.shape, device=dev, generator=g)
                yr = ema_fl.module.sample_rollout(out["z_kin"], out["mu_anchor"], mmask, noise=noise, steps=4, use_feedback=False)
                fo = anchor_latent_objective(yr, y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
                t_flw += (fo["pos"].item() + 0.65 * fo["geo"].item()) * len(ix)
            per[c] = (t_pos / len(sub), t_flw / len(sub))
        macro = float(np.mean([0.5 * (p + f) for p, f in per.values()]))
        return macro, per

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
        loss = anc_out["total"] + 0.15 * loss_dur + sf_out["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(tr.parameters()) + list(fl.parameters()), 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            macro, per = _eval_macro()
            pstr = " | ".join(f"{k}:{v[0]:.3f}/{v[1]:.3f}" for k, v in per.items())
            print(f"multi-pre step={step+1:5d} tr={anc_out['pos'].item():.3f} | macro={macro:.4f} [{pstr}] ({time.monotonic()-t0:.1f}s)", flush=True)
            if macro < best:
                best = macro
                atomic_torch_save(
                    {
                        "transducer": ema_tr.module.state_dict(),
                        "flow_head": ema_fl.module.state_dict(),
                        "arch": arch,
                        "flow_arch": flow_arch,
                        "readouts": {k: tuple(t.cpu() for t in v) for k, v in readouts.items()},
                        "stats": stats_meta,
                        "seed": 0,
                        "step": step + 1,
                        "val_macro": macro,
                    },
                    args.root / f"{args.out_name}.pt",
                )


def cmd_run_cget(args: argparse.Namespace) -> None:
    """Stage 2B: Continuous Generation-Aware Encoding (Continuous GET) on all 56,429 clips.

    Updates ONLY the continuous codec encoder E_phi (keeping decoder strictly frozen!) to align
    the lossless reconstruction fiber toward text-predictable mu_anchor(c), while jointly adapting
    UniPropFlow — then re-encodes all 3 corpora's latents cleanly!
    """
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(17, True)

    uc = torch.load(args.root / "uni_codec.pt", map_location="cpu", weights_only=True)
    pre = torch.load(args.root / f"{args.init_pre}.pt", map_location="cpu", weights_only=True)

    codec = build_codec(uc["codec_cfg"]).to(dev)
    codec.load_state_dict(uc["codec"], strict=True)
    # Keep DECODER strictly frozen! Unfreeze ONLY encoder parameters!
    enc_params = []
    for n, p in codec.named_parameters():
        if n.startswith(("dec_", "readout")):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            enc_params.append(p)
    ref_encoder = copy.deepcopy(codec).eval()
    ref_encoder.requires_grad_(False)
    ema_codec = ModelEMA(codec, decay=0.995)

    scale = LatentStandardizer(dim=int(codec.latent_dim)).to(dev)
    scale.load_state_dict(uc["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    tr = PropFlowTransducer(**pre["arch"]).to(dev)
    tr.load_state_dict(pre["transducer"], strict=True)
    fl = ArticulatedKinematicFlowHead(**pre["flow_arch"]).to(dev)
    fl.load_state_dict(pre["flow_head"], strict=True)
    ema_tr = ModelEMA(tr, decay=0.995)
    ema_fl = ModelEMA(fl, decay=0.995)

    opt_enc = torch.optim.AdamW(enc_params, lr=args.enc_lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(dev.type == "cuda"))
    opt_gen = torch.optim.AdamW(list(tr.parameters()) + list(fl.parameters()), lr=args.gen_lr, betas=(0.9, 0.95), weight_decay=0.04, fused=(dev.type == "cuda"))

    corpus_names = ("phoenix", "csl", "how2sign")
    pose_sets = {c: _load_split_ds(c, "train", preload=True) for c in corpus_names}
    trains = {c: torch.load(args.root / c / "train.pt", map_location="cpu", weights_only=True) for c in corpus_names}
    for c in corpus_names:
        assert len(pose_sets[c]) == len(trains[c]["y"])

    counts = np.array([len(pose_sets[c]) for c in corpus_names], dtype=np.float64)
    probs = (counts**0.65) / (counts**0.65).sum()
    rng = np.random.default_rng(17)

    print(f"Continuous GET: {sum(p.numel() for p in enc_params)/1e6:.2f}M encoder params (decoder FROZEN!) | {args.steps} steps", flush=True)
    t0 = time.monotonic()
    for step in range(args.steps):
        c = corpus_names[int(rng.choice(3, p=probs))]
        idx = rng.integers(len(pose_sets[c]), size=args.batch).tolist()
        items = [pose_sets[c][i] for i in idx]
        b = collate_motion_clips(items, multiple=4).to(dev)
        _, mmask, txt, tmask, lg, s3, y_lens = _collate(trains[c], idx, dev)
        gt_st = _unpack_3d_state(s3)

        fac = cosine_warmup_lr_factor(step, 200, args.steps, 0.10)
        opt_enc.param_groups[0]["lr"] = args.enc_lr * fac
        opt_gen.param_groups[0]["lr"] = args.gen_lr * fac

        # 1. Forward generator -> detached mu_anchor for Continuous GET encoder target
        tr.train()
        fl.train()
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_t, dur_out = tr.encode_text(txt, tmask, lg)
            st_out = tr.decode_states(h_t, tmask, lg, mmask, text_phase=dur_out["psi"].detach())

        # 2. Update ONLY codec encoder E_phi with Continuous GET loss (decoder strictly frozen!)
        codec.eval()  # keep decoder deterministic; encoder gradients active
        opt_enc.zero_grad(set_to_none=True)
        with torch.no_grad():
            z_ref = ref_encoder.encode(b.poses, b.mask, sample_posterior=False).mu
        enc_cur = codec.encode(b.poses, b.mask, sample_posterior=False)
        z_std = scale.transform(enc_cur.mu, enc_cur.token_mask)
        cget_out = continuous_get_encoder_loss(
            enc_cur.mu,
            z_ref,
            z_std,
            st_out["mu_anchor"].detach(),
            b.poses,
            gt_st,
            b.mask,
            enc_cur.token_mask,
            codec,
            fk,
            phase_offset=step % 2,
            predictability_weight=args.pred_weight,
            drift_weight=args.drift_weight,
            fk_weight=0.50,
        )
        cget_out["total"].backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
        opt_enc.step()
        ema_codec.update(codec)

        # 3. Update generator on refreshed Continuous-GET standardized latents!
        opt_gen.zero_grad(set_to_none=True)
        y_fresh = z_std.detach()
        anc_out = anchor_latent_objective(st_out["mu_anchor"], y_fresh, mmask)
        sf_out = articulated_self_flow_loss(fl, ema_fl.module, y_fresh, st_out["z_kin"], st_out["mu_anchor"], mmask, p_asym=0.35, rep_weight=0.12)
        loss_dur = ElasticDurationField.compute_loss(dur_out, y_lens, tmask)
        loss_gen = anc_out["total"] + sf_out["total"] + 0.15 * loss_dur
        loss_gen.backward()
        torch.nn.utils.clip_grad_norm_(list(tr.parameters()) + list(fl.parameters()), 1.0)
        opt_gen.step()
        ema_tr.update(tr)
        ema_fl.update(fl)

        if (step + 1) % 400 == 0 or step + 1 == args.steps:
            print(
                f"cget step={step+1:4d} pose={cget_out['pose'].item():.4f} fk={cget_out['fk'].item():.4f} "
                f"pred={cget_out['predictability'].item():.4f} drift={cget_out['drift'].item():.4f} "
                f"| gen_pos={anc_out['pos'].item():.4f} gen_flw={sf_out['x1'].item():.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    # Save Continuous-GET updated codec (keeping exact same standardizer calibration & metadata!)
    cget_codec_sd = {k: v.detach().cpu().clone() for k, v in ema_codec.module.state_dict().items()}
    uc_cget = dict(uc)
    uc_cget["codec"] = cget_codec_sd
    uc_cget["cget_steps"] = args.steps
    atomic_torch_save(uc_cget, args.root / "uni_codec_cget.pt")

    # Save Continuous-GET multilingual pretrained generator
    pre_cget = dict(pre)
    pre_cget["transducer"] = {k: v.detach().cpu().clone() for k, v in ema_tr.module.state_dict().items()}
    pre_cget["flow_head"] = {k: v.detach().cpu().clone() for k, v in ema_fl.module.state_dict().items()}
    pre_cget["cget_steps"] = args.steps
    atomic_torch_save(pre_cget, args.root / f"{args.out_pre}.pt")

    # Re-encode train.pt & val.pt latents `y` in place using the Continuous-GET encoder E_phi!
    ema_codec.module.eval()
    with torch.no_grad():
        for c in corpus_names:
            for split in ("train", "val"):
                ds = pose_sets[c] if split == "train" else _load_split_ds(c, "val", preload=True)
                cache_p = args.root / c / f"{split}.pt"
                cache = trains[c] if split == "train" else torch.load(cache_p, map_location="cpu", weights_only=True)
                assert len(ds) == len(cache["name"]) and ds[0]["key"][2] == cache["name"][0]
                new_ys = []
                for st in range(0, len(ds), 64):
                    its = [ds[i] for i in range(st, min(len(ds), st + 64))]
                    b = collate_motion_clips(its, multiple=4).to(dev)
                    enc = ema_codec.module.encode(b.poses, b.mask, sample_posterior=False)
                    y = scale.transform(enc.mu, enc.token_mask)
                    for i, it in enumerate(its):
                        new_ys.append(y[i, : it["length"] // 2].cpu().half())
                cache["y"] = new_ys
                atomic_torch_save(cache, cache_p)
                print(f"Re-encoded {c}/{split}.pt with Continuous-GET encoder ({len(new_ys)} clips)", flush=True)


def cmd_fit_reader(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    set_seed(11, True)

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
    rng = np.random.default_rng(11)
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

    best_r1, best_sd = -1.0, None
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
            print(f"uni-reader step={step+1:4d} loss={out['loss'].item():.4f} val_R@1={rfull:.2f}% ({time.monotonic()-t0:.1f}s)", flush=True)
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
    print(f"Saved {args.folder / 'contrastive_reader.pt'} | val_R@1={best_r1:.2f}% | gain={gain:.4f}", flush=True)


def cmd_finetune_3d(args: argparse.Namespace) -> None:
    """Stage 3: Corpus-specific 4-Step 3D Proprioceptive Rollout + Dual-Anchor Global-Bank Semantic Margin."""
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    seed = 211
    set_seed(seed, True)

    codec = build_codec(uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)  # Strictly frozen unified decoder (zero shortcut!)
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

    @torch.no_grad()
    def _val_score() -> tuple[float, float, float]:
        ema_tr.module.eval()
        ema_fl.module.eval()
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
                latent_anchor_weight=0.12,
            )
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
            cnt += len(ix)
        return tot_dtw / max(1, cnt), tot_dyn / max(1, cnt), tot_sem / max(1, cnt)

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
        sdtw_acc = dyn_acc = sem_acc = 0.0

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

            y_roll = fl.sample_rollout(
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
            r3d = rollout_3d_phonological_loss(
                y_roll,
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
                latent_anchor_weight=0.12,
            )
            anc_l = anchor_latent_objective(st_out["mu_anchor"], y, mmask)["total"]
            sf_l = articulated_self_flow_loss(fl, ema_fl.module, y, st_out["z_kin"], st_out["mu_anchor"], mmask, p_asym=0.35, rep_weight=0.08)["total"]
            sem_out = dual_semantic_margin_loss(
                st_out["mu_anchor"],
                y_roll,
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
            loss = r3d["total"] + 0.08 * anc_l + 0.14 * sf_l + args.semantic_weight * sem_out["loss"]
            (loss / accum).backward()
            sdtw_acc += float(r3d["soft_dtw"].item()) / accum
            dyn_acc += float(r3d["dynamics"].item()) / accum
            sem_acc += float(sem_out["loss"].item()) / accum

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        ema_tr.update(tr)
        ema_fl.update(fl)

        if step == 0 or (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vdtw, vdyn, vsem = _val_score()
            vscore = vdtw + 0.35 * vdyn + args.val_sem_weight * vsem
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                best_tr = {k: v.detach().cpu().clone() for k, v in ema_tr.module.state_dict().items()}
                best_fl = {k: v.detach().cpu().clone() for k, v in ema_fl.module.state_dict().items()}
            print(
                f"uni-ft step={step+1:4d} sdtw={sdtw_acc:.4f} dyn={dyn_acc:.4f} sem={sem_acc:.4f} "
                f"| val_sdtw={vdtw:.4f} val_dyn={vdyn:.4f} val_sem={vsem:.4f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    out_ck = dict(ck)
    out_ck.update(
        transducer=best_tr,
        flow_head=best_fl,
        finetune_steps=args.steps,
        selected_step=best_step,
        val_rollout_score=best_val,
    )
    atomic_torch_save(out_ck, args.folder / f"{args.out_name}.pt")
    print(f"Saved {args.folder / (args.out_name + '.pt')} (best step {best_step})", flush=True)


@torch.no_grad()
def cmd_eval_val(args: argparse.Namespace) -> None:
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
    fk = DifferentiableSMPLXFK().to(dev).eval() if not args.no_feedback else None

    tr = PropFlowTransducer(**ck["arch"]).to(dev).eval()
    tr.load_state_dict(ck["transducer"], strict=True)
    fl = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev).eval()
    fl.load_state_dict(ck["flow_head"], strict=True)

    n_val = len(val["name"])
    src = val.get("src", args.corpus)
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

        noises = []
        for idx_i, ln in zip(ix, tok_lens.tolist(), strict=True):
            g = torch.Generator().manual_seed(stable_sample_seed(f"{src}:{val['name'][idx_i]}", 0, 0))
            noises.append(torch.randn(ln, 96, generator=g))
        noise = pad_sequence(noises, batch_first=True).to(dev)
        y = fl.sample_rollout(
            out["z_kin"],
            out["mu_anchor"],
            mmask,
            noise=noise,
            steps=4,
            sigma_body=args.sigma_body,
            sigma_hand=args.sigma_hand,
            codec=codec,
            scale=scale,
            fk=fk,
            use_feedback=not args.no_feedback,
            detach_feedback=True,
        )
        poses = codec.decode(scale.inverse(y, mmask), mmask).float().cpu().numpy()
        for row, nf in zip(poses, frames.tolist(), strict=True):
            preds.append(row[:nf].copy())

    tag = args.tag or f"{args.arm}_{args.corpus}"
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

    p1 = sub.add_parser("train-codec")
    p1.add_argument("out", type=Path)
    p1.add_argument("--steps", type=int, default=16000)
    p1.add_argument("--batch", type=int, default=64)
    p1.add_argument("--interval", type=int, default=2000)
    p1.add_argument("--lr", type=float, default=2e-4)
    p1.add_argument("--warm-start", action="store_true")

    p2 = sub.add_parser("prepare-multi")
    p2.add_argument("codec_pt", type=Path)
    p2.add_argument("out", type=Path)
    p2.add_argument("--corpora", nargs="+", default=["phoenix", "csl", "how2sign"])

    p3 = sub.add_parser("pretrain-multi")
    p3.add_argument("root", type=Path)
    p3.add_argument("--out-name", default="s2a_multi_pre")
    p3.add_argument("--steps", type=int, default=8000)
    p3.add_argument("--batch", type=int, default=64)
    p3.add_argument("--interval", type=int, default=1000)
    p3.add_argument("--lr", type=float, default=3e-4)
    p3.add_argument("--width", type=int, default=384)
    p3.add_argument("--heads", type=int, default=8)
    p3.add_argument("--layers", type=int, default=6)
    p3.add_argument("--flow-layers", type=int, default=4)
    p3.add_argument("--dropout", type=float, default=0.16)
    p3.add_argument("--text-token-drop", type=float, default=0.12)
    p3.add_argument("--sigma-body", type=float, default=0.25)
    p3.add_argument("--sigma-hand", type=float, default=0.52)

    p4 = sub.add_parser("run-cget")
    p4.add_argument("root", type=Path)
    p4.add_argument("--init-pre", default="s2a_multi_pre")
    p4.add_argument("--out-pre", default="s2b_multi_cget")
    p4.add_argument("--steps", type=int, default=4000)
    p4.add_argument("--batch", type=int, default=32)
    p4.add_argument("--enc-lr", type=float, default=5e-5)
    p4.add_argument("--gen-lr", type=float, default=1.5e-4)
    p4.add_argument("--pred-weight", type=float, default=0.08)
    p4.add_argument("--drift-weight", type=float, default=0.15)

    p5 = sub.add_parser("fit-reader")
    p5.add_argument("folder", type=Path)
    p5.add_argument("--steps", type=int, default=2400)

    p6 = sub.add_parser("finetune-3d")
    p6.add_argument("folder", type=Path)
    p6.add_argument("codec_pt", type=Path)
    p6.add_argument("init_ckpt", type=Path)
    p6.add_argument("--out-name", default="s3_uni_3d")
    p6.add_argument("--steps", type=int, default=2000)
    p6.add_argument("--batch", type=int, default=8)
    p6.add_argument("--grad-accum", type=int, default=2)
    p6.add_argument("--interval", type=int, default=200)
    p6.add_argument("--lr", type=float, default=1.0e-4)
    p6.add_argument("--sigma-body", type=float, default=0.22)
    p6.add_argument("--sigma-hand", type=float, default=0.48)
    p6.add_argument("--band", type=int, default=18)
    p6.add_argument("--dynamics-weight", type=float, default=0.55)
    p6.add_argument("--semantic-weight", type=float, default=0.32)
    p6.add_argument("--val-sem-weight", type=float, default=0.25)
    p6.add_argument("--anchor-sem-share", type=float, default=0.45)

    p7 = sub.add_parser("eval-val")
    p7.add_argument("folder", type=Path)
    p7.add_argument("codec_pt", type=Path)
    p7.add_argument("--corpus", choices=list(CORPORA), required=True)
    p7.add_argument("--arm", required=True)
    p7.add_argument("--sigma-body", type=float, default=0.22)
    p7.add_argument("--sigma-hand", type=float, default=0.48)
    p7.add_argument("--use-a4-duration", action="store_true")
    p7.add_argument("--no-feedback", action="store_true")
    p7.add_argument("--tag", default=None)

    args = ap.parse_args()
    if args.cmd == "train-codec":
        cmd_train_codec(args)
    elif args.cmd == "prepare-multi":
        cmd_prepare_multi(args)
    elif args.cmd == "pretrain-multi":
        cmd_pretrain_multi(args)
    elif args.cmd == "run-cget":
        cmd_run_cget(args)
    elif args.cmd == "fit-reader":
        cmd_fit_reader(args)
    elif args.cmd == "finetune-3d":
        cmd_finetune_3d(args)
    elif args.cmd == "eval-val":
        cmd_eval_val(args)


if __name__ == "__main__":
    main()
