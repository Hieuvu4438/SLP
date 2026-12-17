"""Controlled scientific study driver for Method 5: KineFlow-LLM.

Strict train/val protocol (ZERO test access during all stages):
  1. prepare        : Cache compact A4 latents, exact 3D SMPL-X states, Qwen3 token IDs, and
                      baseline A4 predicted durations (for K0 duration ablation).
  2. train-duration : Stage 0 — Train & validate Elastic Lexical-Duration Field on Qwen3-0.6B.
  3. train-stage1   : Stage 1 — Train Bidirectional Qwen3-0.6B LoRA + Kinematic Anchor +
                      Clean-Sample Articulated Residual Flow + Articulated Self-Flow.
  4. train-stage2   : Stage 2 — End-to-end Differentiable 4-Step 3D Proprioceptive Geometric
                      Feedback Rollout with Banded Soft-DTW Divergence + Canonical Handshape +
                      Multi-Scale Kinematics + Train-Only Contrastive Semantic Margin.
  5. eval-val       : Full val split evaluation (10 SOKE metrics + MaDiS SiCLIP + duration MAE).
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
from torch import Tensor
import yaml
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.articulated_bridge_field.bridge_path import fit_articulator_readouts
from methods.motion_alignment.articulated_bridge_field.semantic_reader import (
    ContrastiveLinearPathReader,
)
from methods.motion_alignment.articulated_bridge_field.soft_dtw import extract_articulated_3d_state
from methods.motion_alignment.a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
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
    DEFAULT_QWEN_PATH,
    ArticulatedKinematicFlowHead,
    ElasticDurationField,
    Qwen3BidirectionalSignBackbone,
    Qwen3TokenizerAdapter,
    anchor_latent_objective,
    articulated_self_flow_loss,
    rollout_3d_phonological_loss,
    rollout_semantic_margin_loss,
)
from methods.motion_alignment.method import Method
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed


class ParamDictEMA:
    """Memory-efficient EMA over trainable parameters only (never duplicates frozen Qwen3 base weights)."""

    def __init__(self, module: torch.nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow: dict[str, Tensor] = {
            k: v.detach().float().clone()
            for k, v in module.named_parameters()
            if v.requires_grad
        }

    @torch.no_grad()
    def update(self, module: torch.nn.Module) -> None:
        d = self.decay
        for k, v in module.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def swap_in(self, module: torch.nn.Module) -> dict[str, Tensor]:
        """Swap EMA weights into module for eval; returns backup of live weights."""
        backup: dict[str, Tensor] = {}
        with torch.no_grad():
            for k, v in module.named_parameters():
                if k in self.shadow:
                    backup[k] = v.detach().clone()
                    v.copy_(self.shadow[k].to(dtype=v.dtype, device=v.device))
        return backup

    @staticmethod
    def restore(module: torch.nn.Module, backup: dict[str, Tensor]) -> None:
        with torch.no_grad():
            for k, v in module.named_parameters():
                if k in backup:
                    v.copy_(backup[k])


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


_HAND_SENSOR_IDX = (4, 8, 12, 16, 20, 5)


def _extract_readout_points(packed: Tensor) -> tuple[Tensor, Tensor]:
    st = _unpack_3d_state(packed)
    body_pts = st["body"].flatten(-2)
    idx = list(_HAND_SENSOR_IDX)
    lh = st["lhand"][..., idx, :].flatten(-2)
    rh = st["rhand"][..., idx, :].flatten(-2)
    return body_pts, torch.cat([lh, rh], dim=-1)


def _collate(cache: dict, indices, dev: torch.device, pad_id: int):
    ys = [cache["y"][i] for i in indices]
    qids = [cache["qwen_ids"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    t_lens = torch.tensor([len(v) for v in qids], dtype=torch.long)
    mmask = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    tmask = (torch.arange(int(t_lens.max()))[None] < t_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    ids = pad_sequence(qids, batch_first=True, padding_value=pad_id).to(dev).long()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, mmask, ids, tmask, lang, state_packed, y_lens.to(dev)


@torch.no_grad()
def cmd_prepare(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load((args.a4 / "config.yaml").read_text())
    method = Method(cfg, SimpleNamespace(seed=cfg["seed"]))
    method.load(args.a4 / "checkpoints")
    method.ema_flow = None
    method.planner = None
    fk = DifferentiableSMPLXFK().to(dev).eval()
    qtok = Qwen3TokenizerAdapter(args.qwen_path)
    args.out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        sp = load_sign_smplx_split(cfg, split)
        ds = MotionClipDataset([sp], preload_poses=(len(sp.inputs) <= 20000))
        cache = {
            "y": [],
            "qwen_ids": [],
            "state3d": [],
            "name": [],
            "texts": [],
            "gt_frames": [],
            "a4_pred_frames": [],
            "lang": [],
            "pad_emb_id": qtok.pad_emb_id,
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
            q_ids, q_mask = qtok.encode_batch(b.texts, device="cpu")

            j76, lh21, rh21 = fk.forward_sparse(b.poses[b.mask], chunk=1024)
            st_flat = _pack_3d_state(extract_articulated_3d_state(j76, lh21, rh21))
            st_tok = st_flat.reshape(-1, 2, 183).mean(dim=1).cpu().half()

            offset = 0
            for i, it in enumerate(items):
                s_len = it["length"] // 2
                q_len = int(q_mask[i].sum().item())
                cache["y"].append(y[i, :s_len].cpu().half())
                cache["state3d"].append(st_tok[offset : offset + s_len].clone())
                offset += s_len
                cache["qwen_ids"].append(q_ids[i, :q_len].to(torch.int32).clone())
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


def cmd_train_duration(args: argparse.Namespace) -> None:
    """Stage 0: Train & validate Elastic Lexical-Duration Field on Bidirectional Qwen3-0.6B."""
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    seed = int(train["seed"])
    set_seed(seed, True)
    pad_id = int(train["pad_emb_id"])

    # Baseline A4 duration MAE on val
    gt_v = np.asarray(val["gt_frames"], dtype=np.float32)
    a4_v = np.asarray(val["a4_pred_frames"], dtype=np.float32)
    print(
        f"Baseline A4 Duration on val (n={len(gt_v)}): "
        f"MAE={np.abs(a4_v - gt_v).mean():.2f} frames | rel_MAE={(np.abs(a4_v - gt_v)/gt_v).mean()*100:.2f}% | "
        f"bias={(a4_v - gt_v).mean():+.2f}",
        flush=True,
    )

    bb = Qwen3BidirectionalSignBackbone(
        args.qwen_path,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        gradient_checkpointing=not args.no_grad_ckpt,
        base_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
    ).to(dev)

    # Optimize LoRA + norms + duration_field (anchor/phase heads unused here)
    dur_params = list(bb.duration_field.parameters()) + [bb.lang_tok.weight]
    lora_params = [p for n, p in bb.qwen.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": dur_params, "lr": args.lr, "weight_decay": 0.02},
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.02},
        ],
        betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(seed)
    n_tr, n_va = len(train["y"]), len(val["y"])
    best_mae = float("inf")
    best_state = None
    t0 = time.monotonic()

    @torch.no_grad()
    def _eval_dur() -> tuple[float, float, float]:
        bb.eval()
        preds = []
        for st in range(0, n_va, 64):
            ix = list(range(st, min(n_va, st + 64)))
            _, _, ids, tmask, lang, _, _ = _collate(val, ix, dev, pad_id)
            h_t, _ = bb.encode_text_duration(ids, tmask, lang)
            pf, _ = bb.duration_field.predict_frames(h_t, tmask, lang, stride=2)
            preds.append(pf.cpu().numpy())
        p_all = np.concatenate(preds).astype(np.float32)
        mae = float(np.abs(p_all - gt_v).mean())
        rel = float((np.abs(p_all - gt_v) / gt_v).mean() * 100.0)
        bias = float((p_all - gt_v).mean())
        return mae, rel, bias

    for step in range(args.steps):
        bb.train()
        fac = cosine_warmup_lr_factor(step, min(120, args.steps // 8), args.steps, 0.05)
        opt.param_groups[0]["lr"] = args.lr * fac
        opt.param_groups[1]["lr"] = args.lora_lr * fac
        idx = rng.integers(n_tr, size=args.batch).tolist()
        _, _, ids, tmask, lang, _, y_lens = _collate(train, idx, dev, pad_id)

        opt.zero_grad(set_to_none=True)
        h_t, dur_out = bb.encode_text_duration(ids, tmask, lang)
        loss = ElasticDurationField.compute_loss(dur_out, y_lens, tmask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dur_params + lora_params, 1.0)
        opt.step()

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            mae, rel, bias = _eval_dur()
            if mae < best_mae:
                best_mae = mae
                best_state = bb.trainable_state_dict()
            print(
                f"dur step={step+1:4d} loss={loss.item():.4f} | "
                f"val_MAE={mae:.2f}f (rel={rel:.2f}%, bias={bias:+.2f}) best={best_mae:.2f}f ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    assert best_state is not None
    atomic_torch_save(
        {
            "backbone": best_state,
            "arch": {"lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "latent_dim": 96},
            "stats": train["stats"],
            "seed": seed,
            "val_mae_frames": best_mae,
        },
        args.folder / f"{args.out_name}.pt",
    )
    print(f"Saved {args.folder / (args.out_name + '.pt')} (best val MAE = {best_mae:.2f} frames)", flush=True)


def cmd_train_stage1(args: argparse.Namespace) -> None:
    """Stage 1: Bidirectional Qwen3-0.6B LoRA + Kinematic Anchor + Clean-Sample Articulated Self-Flow."""
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    seed = int(train["seed"])
    set_seed(seed, True)
    pad_id = int(train["pad_emb_id"])

    # Fit exact train-only 3D affine physical readouts (36D body + 36D fingertips)
    y_all = torch.cat(train["y"], dim=0)
    s3_all = torch.cat(train["state3d"], dim=0)
    b_all, h_all = _extract_readout_points(s3_all)
    readouts = fit_articulator_readouts(y_all, b_all, h_all)
    readouts_dev = {k: tuple(t.to(dev) for t in v) for k, v in readouts.items()}

    bb_arch = {
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "trans_width": args.trans_width,
        "trans_heads": args.trans_heads,
        "trans_layers": args.trans_layers,
        "latent_dim": 96,
    }
    bb = Qwen3BidirectionalSignBackbone(
        args.qwen_path,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        trans_width=args.trans_width,
        trans_heads=args.trans_heads,
        trans_layers=args.trans_layers,
        trans_dropout=args.trans_dropout,
        text_token_drop=args.text_token_drop,
        gradient_checkpointing=not args.no_grad_ckpt,
        base_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
    ).to(dev)

    if args.init_dur:
        dck = torch.load(args.folder / f"{args.init_dur}.pt", map_location="cpu", weights_only=True)
        # Load only matching duration + Qwen3 LoRA keys cleanly (transducer is newly initialized if shape differs)
        cur_sd = bb.state_dict()
        filtered = {k: v for k, v in dck["backbone"].items() if k in cur_sd and cur_sd[k].shape == v.shape}
        bb.load_trainable_state_dict(filtered, allow_partial=True)
        print(
            f"Initialized {len(filtered)} matching tensors from {args.init_dur} (MAE={dck.get('val_mae_frames'):.2f}f)",
            flush=True,
        )

    flow_arch = {
        "llm_dim": bb.hidden_dim,
        "latent_dim": 96,
        "width": args.flow_width,
        "heads": 6,
        "layers": args.flow_layers,
        "dropout": 0.10,
        "sigma_body": args.sigma_body,
        "sigma_hand": args.sigma_hand,
    }
    flow: ArticulatedKinematicFlowHead | None = None
    ema_flow: ModelEMA | None = None
    if not args.no_flow_head:
        flow = ArticulatedKinematicFlowHead(**flow_arch).to(dev)
        ema_flow = ModelEMA(flow, decay=0.995)

    # Separate LR groups: slightly lower LR on Qwen3 LoRA to preserve pretrained semantics
    lora_params = [p for n, p in bb.qwen.named_parameters() if p.requires_grad]
    head_params = [p for n, p in bb.named_parameters() if p.requires_grad and not n.startswith("qwen.")]
    if flow is not None:
        head_params += list(flow.parameters())
    n_tr_params = sum(p.numel() for p in lora_params + head_params)
    print(
        f"KineFlow-LLM Stage 1 trainable={n_tr_params/1e6:.2f}M "
        f"(LoRA={sum(p.numel() for p in lora_params)/1e6:.2f}M, heads={sum(p.numel() for p in head_params)/1e6:.2f}M)",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.04},
            {"params": head_params, "lr": args.lr, "weight_decay": 0.06},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )
    ema_bb = ParamDictEMA(bb, decay=0.995)

    rng = np.random.default_rng(seed)
    lengths = np.asarray([len(v) for v in train["y"]])
    n_va = len(val["y"])
    gt_v = np.asarray(val["gt_frames"], dtype=np.float32)

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float, float]:
        bb.eval()
        bak = ema_bb.swap_in(bb)
        if ema_flow is not None:
            ema_flow.module.eval()
        tot_anc = 0.0
        tot_geo = 0.0
        tot_flw = 0.0
        preds_f = []
        for st in range(0, n_va, 32):
            ix = list(range(st, min(n_va, st + 32)))
            y, mmask, ids, tmask, lang, s3, _ = _collate(val, ix, dev, pad_id)
            bp, hp = _extract_readout_points(s3)
            h_t, _ = bb.encode_text_duration(ids, tmask, lang)
            pf, psi = bb.duration_field.predict_frames(h_t, tmask, lang, stride=2)
            preds_f.append(pf.cpu().numpy())
            phase_arg = psi if not args.no_elastic_phase else None
            out = bb.decode_states_from_text(h_t, tmask, lang, mmask, text_phase=phase_arg)
            a_o = anchor_latent_objective(out["mu_anchor"], y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
            tot_anc += a_o["pos"].item() * len(ix)
            tot_geo += a_o["geo"].item() * len(ix)
            if ema_flow is not None:
                g = torch.Generator(device=dev).manual_seed(seed + st)
                noise = torch.randn(y.shape, device=dev, generator=g)
                y_r = ema_flow.module.sample_rollout(
                    out["z_llm"], out["mu_anchor"], mmask, noise=noise, steps=4, use_feedback=False
                )
                f_o = anchor_latent_objective(y_r, y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp)
                tot_flw += (f_o["pos"].item() + 0.65 * f_o["geo"].item()) * len(ix)
        ParamDictEMA.restore(bb, bak)
        mae_f = float(np.abs(np.concatenate(preds_f).astype(np.float32) - gt_v).mean())
        return tot_anc / n_va, tot_geo / n_va, tot_flw / n_va, mae_f

    best_score = float("inf")
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        bb.train()
        if flow is not None:
            flow.train()
        fac = cosine_warmup_lr_factor(step, min(250, args.steps // 10), args.steps, 0.05)
        opt.param_groups[0]["lr"] = args.lora_lr * fac
        opt.param_groups[1]["lr"] = args.lr * fac
        opt.zero_grad(set_to_none=True)

        l_anc_acc = 0.0
        l_flw_acc = 0.0
        l_sf_acc = 0.0
        l_dur_acc = 0.0

        for _ in range(accum):
            if step % 8 == 0:
                pass
            # Length-bucketed sampling for high GPU efficiency
            cand = rng.integers(len(lengths), size=args.batch * 4)
            cand = cand[lengths[cand].argsort()]
            bucket = rng.integers(4)
            idx = cand[bucket * args.batch : (bucket + 1) * args.batch].tolist()

            y, mmask, ids, tmask, lang, s3, y_lens = _collate(train, idx, dev, pad_id)
            bp, hp = _extract_readout_points(s3)
            h_t, dur_out = bb.encode_text_duration(ids, tmask, lang)
            loss_dur = ElasticDurationField.compute_loss(dur_out, y_lens, tmask)

            phase_arg = dur_out["psi"].detach() if not args.no_elastic_phase else None
            st_out = bb.decode_states_from_text(h_t, tmask, lang, mmask, text_phase=phase_arg)
            anc_out = anchor_latent_objective(
                st_out["mu_anchor"], y, mmask, readouts=readouts_dev, body_pts=bp, hand_pts=hp
            )

            loss = anc_out["total"] + args.dur_weight * loss_dur
            l_anc_acc += anc_out["pos"].item() / accum
            l_dur_acc += loss_dur.item() / accum

            if flow is not None and ema_flow is not None:
                p_asym = 0.0 if args.no_self_flow else args.p_asym
                rep_w = 0.0 if args.no_self_flow else args.rep_weight
                sf_out = articulated_self_flow_loss(
                    flow,
                    ema_flow.module,
                    y,
                    st_out["z_llm"],
                    st_out["mu_anchor"],
                    mmask,
                    p_asym=p_asym,
                    rep_weight=rep_w,
                )
                loss = loss + args.flow_weight * sf_out["total"]
                l_flw_acc += sf_out["x1"].item() / accum
                l_sf_acc += sf_out["self_flow"].item() / accum

            (loss / accum).backward()

        torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
        opt.step()
        ema_bb.update(bb)
        if flow is not None and ema_flow is not None:
            ema_flow.update(flow)

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            v_anc, v_geo, v_flw, v_mae = _eval_val()
            v_score = (v_anc + 0.65 * v_geo) if flow is None else (0.5 * (v_anc + 0.65 * v_geo) + 0.5 * v_flw)
            print(
                f"s1 step={step+1:4d} anc={l_anc_acc:.4f} flw={l_flw_acc:.4f} sf={l_sf_acc:.4f} dur={l_dur_acc:.4f} "
                f"| val_pos={v_anc:.4f} val_geo={v_geo:.4f} val_flw={v_flw:.4f} val_MAE={v_mae:.2f}f best={min(best_score, v_score):.4f} "
                f"({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            if v_score < best_score:
                best_score = v_score
                bak = ema_bb.swap_in(bb)
                ema_bb_sd = bb.trainable_state_dict()
                ParamDictEMA.restore(bb, bak)
                atomic_torch_save(
                    {
                        "backbone": ema_bb_sd,
                        "flow_head": None if ema_flow is None else ema_flow.module.state_dict(),
                        "arch": bb_arch,
                        "flow_arch": None if flow is None else flow_arch,
                        "readouts": {k: tuple(t.cpu() for t in v) for k, v in readouts.items()},
                        "stats": train["stats"],
                        "seed": seed,
                        "step": step + 1,
                        "val_anc": v_anc,
                        "val_geo": v_geo,
                        "val_flw": v_flw,
                        "val_mae_frames": v_mae,
                    },
                    args.folder / f"{args.out_name}.pt",
                )


def cmd_train_stage2(args: argparse.Namespace) -> None:
    """Stage 2: End-to-End Differentiable 4-Step 3D Proprioceptive Feedback Rollout + Soft-DTW + Semantic."""
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.load(args.folder / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    ck = torch.load(args.folder / f"{args.init}.pt", map_location="cpu", weights_only=True)
    a4_state = torch.load(args.a4 / "checkpoints/model.pt", map_location="cpu", weights_only=True)
    pad_id = int(train["pad_emb_id"])
    seed = int(ck["seed"]) + 109
    set_seed(seed, True)

    codec = build_codec(a4_state["hparams"]["codec"]).to(dev).eval()
    codec.load_state_dict(a4_state["codec"], strict=True)
    codec.requires_grad_(False)
    frozen_codec = None
    dec_params: list[torch.nn.Parameter] = []
    if args.coadapt_decoder:
        # Continuous GET: keep a frozen manifold-anchor copy and gently co-adapt decoder layers!
        frozen_codec = copy.deepcopy(codec).eval()
        frozen_codec.requires_grad_(False)
        for n, p in codec.named_parameters():
            if n.startswith(("dec_", "readout")):
                p.requires_grad_(True)
                dec_params.append(p)
        print(f"Continuous Decoder Co-Adaptation enabled: {sum(p.numel() for p in dec_params)/1e6:.2f}M decoder params", flush=True)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev)
    scale.load_state_dict(a4_state["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval()

    arch = ck["arch"]
    bb = Qwen3BidirectionalSignBackbone(
        args.qwen_path,
        lora_r=int(arch["lora_r"]),
        lora_alpha=float(arch["lora_alpha"]),
        lora_dropout=args.lora_dropout,
        trans_width=int(arch.get("trans_width", 384)),
        trans_heads=int(arch.get("trans_heads", 8)),
        trans_layers=int(arch.get("trans_layers", 6)),
        trans_dropout=args.trans_dropout,
        text_token_drop=args.text_token_drop,
        gradient_checkpointing=not args.no_grad_ckpt,
        base_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
    ).to(dev)
    bb.load_trainable_state_dict(ck["backbone"])
    # Freeze duration_field during Stage 2 so duration MAE stays locked at its Stage 1 optimum!
    bb.duration_field.requires_grad_(False)

    assert ck.get("flow_head") is not None and ck.get("flow_arch") is not None
    flow = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev)
    flow.load_state_dict(ck["flow_head"], strict=True)
    ema_flow = ModelEMA(flow, decay=0.995)

    # Load train-only ContrastiveLinearPathReader functionals (zero SiCLIP leakage!)
    use_sem = args.semantic_weight > 0.0 and args.reader_ckpt is not None
    funcs_all = labels_all = val_funcs_sub = val_labels_sub = None
    bin_scales = (4, 8)
    val_sub = np.linspace(0, len(val["y"]) - 1, min(144, len(val["y"])), dtype=int).tolist()
    if use_sem:
        r_ck = torch.load(args.reader_ckpt, map_location="cpu", weights_only=True)
        assert r_ck["names"] == train["name"] and r_ck["stats"] == train["stats"]
        funcs_all = r_ck["functionals"].to(dev)
        bin_scales = tuple(r_ck["bin_scales"])
        _, classes = np.unique([normalize_sentence_text(t) for t in train["texts"]], return_inverse=True)
        labels_all = torch.tensor(classes, dtype=torch.long, device=dev)

        # Precompute val_sub functionals on the fly (1.5s) using frozen mBART from A4 config (zero test leakage!)
        cfg_a4 = yaml.safe_load((args.a4 / "config.yaml").read_text())
        from methods.motion_alignment.core.data import FrozenTextEncoder

        tc = cfg_a4["method"]["text"]
        mbart = FrozenTextEncoder(
            backend=tc["backend"],
            pretrained=tc.get("pretrained", "facebook/mbart-large-cc25"),
            revision=tc.get("revision"),
            max_tokens=int(tc.get("max_tokens", 288)),
            languages=tuple(tc.get("languages", ("de_DE", "zh_CN", "en_XX"))),
        ).to(dev).eval()
        reader = ContrastiveLinearPathReader(
            text_dim=mbart.output_dim,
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
            for st_i in range(0, len(val_sub), 36):
                ix = val_sub[st_i : st_i + 36]
                vtxts = [val["texts"][i] for i in ix]
                lg = torch.tensor([val["lang"][i] for i in ix], dtype=torch.long, device=dev)
                enc_t = mbart(vtxts, lg, device=dev)
                vf_rows.append(
                    (reader.text_to_path_functional(enc_t["tokens"].float(), enc_t["mask"], lg) * gain).half()
                )
        val_funcs_sub = torch.cat(vf_rows, dim=0)
        _, vcls = np.unique([normalize_sentence_text(val["texts"][i]) for i in val_sub], return_inverse=True)
        val_labels_sub = torch.tensor(vcls, dtype=torch.long, device=dev)
        del reader, mbart
        torch.cuda.empty_cache()

    lora_params = [p for n, p in bb.qwen.named_parameters() if p.requires_grad]
    head_params = [p for n, p in bb.named_parameters() if p.requires_grad and not n.startswith("qwen.")] + list(
        flow.parameters()
    )
    param_groups = [
        {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.04},
        {"params": head_params, "lr": args.lr, "weight_decay": 0.05},
    ]
    if dec_params:
        param_groups.append({"params": dec_params, "lr": args.dec_lr, "weight_decay": 0.02})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(dev.type == "cuda"))
    ema_bb = ParamDictEMA(bb, decay=0.995)
    ema_dec = ParamDictEMA(codec, decay=0.995) if dec_params else None

    rng = np.random.default_rng(seed)
    lengths = np.asarray([len(v) for v in train["y"]])

    @torch.no_grad()
    def _val_rollout_score() -> tuple[float, float, float]:
        bb.eval()
        codec.eval()
        bak_bb = ema_bb.swap_in(bb)
        bak_dec = ema_dec.swap_in(codec) if ema_dec is not None else None
        ema_flow.module.eval()
        g = torch.Generator(device=dev).manual_seed(seed + 777)
        tot_dtw = tot_dyn = tot_sem = 0.0
        cnt = 0
        for st_i in range(0, len(val_sub), 12):
            ix = val_sub[st_i : st_i + 12]
            y_v, m_v, ids_v, tm_v, lg_v, s3_v, _ = _collate(val, ix, dev, pad_id)
            gt_v = _unpack_3d_state(s3_v)
            h_tv, dur_v = bb.encode_text_duration(ids_v, tm_v, lg_v)
            st_v = bb.decode_states_from_text(h_tv, tm_v, lg_v, m_v, text_phase=dur_v["psi"])
            noise_v = torch.randn(y_v.shape, device=dev, generator=g)
            y_r = ema_flow.module.sample_rollout(
                st_v["z_llm"],
                st_v["mu_anchor"],
                m_v,
                noise=noise_v,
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
                y_r,
                y_v,
                gt_v,
                m_v,
                codec,
                scale,
                fk,
                phase_offset=0,
                handshape_weight=args.handshape_weight,
            )
            tot_dtw += float(r3d["soft_dtw"].item()) * len(ix)
            tot_dyn += float(r3d["dynamics"].item()) * len(ix)
            if val_funcs_sub is not None and val_labels_sub is not None:
                sv = rollout_semantic_margin_loss(
                    y_r,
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
        ParamDictEMA.restore(bb, bak_bb)
        if bak_dec is not None:
            ParamDictEMA.restore(codec, bak_dec)
        return tot_dtw / max(1, cnt), tot_dyn / max(1, cnt), tot_sem / max(1, cnt)

    best_val = float("inf")
    best_step = 0
    best_bb = bb.trainable_state_dict()
    best_flw = copy.deepcopy(ema_flow.module.state_dict())
    best_dec = (
        {k: v.detach().cpu().clone() for k, v in codec.state_dict().items() if k.startswith(("dec_", "readout"))}
        if dec_params
        else None
    )
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        bb.train()
        flow.train()
        codec.eval()  # keep decoder dropout/norm deterministic even when co-adapting weights
        fac = cosine_warmup_lr_factor(step, 80, args.steps, 0.10)
        opt.param_groups[0]["lr"] = args.lora_lr * fac
        opt.param_groups[1]["lr"] = args.lr * fac
        if dec_params:
            opt.param_groups[2]["lr"] = args.dec_lr * fac

        opt.zero_grad(set_to_none=True)
        sdtw_acc = hs_acc = dyn_acc = sem_val = 0.0
        for _ in range(accum):
            cands = rng.integers(len(lengths), size=args.batch * 8)
            cands = cands[lengths[cands].argsort()]
            bkt = rng.integers(8)
            idx = cands[bkt * args.batch : (bkt + 1) * args.batch].tolist()
            y, mmask, ids, tmask, lang, s3, _ = _collate(train, idx, dev, pad_id)
            gt_state = _unpack_3d_state(s3)

            h_t, dur_out = bb.encode_text_duration(ids, tmask, lang)
            psi = dur_out["psi"].detach()

            st_out = bb.decode_states_from_text(h_t, tmask, lang, mmask, text_phase=psi)
            anc_loss = anchor_latent_objective(st_out["mu_anchor"], y, mmask)["total"]
            sf_loss = articulated_self_flow_loss(
                flow,
                ema_flow.module,
                y,
                st_out["z_llm"],
                st_out["mu_anchor"],
                mmask,
                p_asym=args.p_asym,
                rep_weight=0.10,
            )["total"]

            y_roll = flow.sample_rollout(
                st_out["z_llm"],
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
                handshape_weight=args.handshape_weight,
                dynamics_weight=args.dynamics_weight,
            )
            loss = r3d["total"] + 0.25 * anc_loss + 0.25 * sf_loss

            # Continuous GET reconstruction anchor: keep adapted decoder faithful to true SMPL-X manifold
            if frozen_codec is not None:
                z_gt = scale.inverse(y, mmask)
                with torch.no_grad():
                    pose_ref = frozen_codec.decode(z_gt, mmask).float()
                pose_adapt = codec.decode(z_gt, mmask).float()
                fmask = mmask.repeat_interleave(int(codec.stride), dim=1).float().unsqueeze(-1)
                rec_err = torch.nn.functional.smooth_l1_loss(pose_adapt, pose_ref, beta=0.1, reduction="none")
                loss_rec = (rec_err * fmask).sum() / (fmask.sum() * 133.0).clamp_min(1.0)
                loss = loss + args.rec_anchor_weight * loss_rec

            if use_sem and funcs_all is not None and labels_all is not None:
                sem_out = rollout_semantic_margin_loss(
                    y_roll,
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

        torch.nn.utils.clip_grad_norm_(lora_params + head_params + dec_params, 1.0)
        opt.step()
        ema_bb.update(bb)
        ema_flow.update(flow)
        if ema_dec is not None:
            ema_dec.update(codec)

        if step == 0 or (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vdtw, vdyn, vsem = _val_rollout_score()
            vscore = vdtw + 0.35 * vdyn + (args.val_sem_weight * vsem if val_funcs_sub is not None else 0.0)
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
                bak_bb = ema_bb.swap_in(bb)
                best_bb = bb.trainable_state_dict()
                ParamDictEMA.restore(bb, bak_bb)
                best_flw = {k: v.detach().cpu().clone() for k, v in ema_flow.module.state_dict().items()}
                if ema_dec is not None:
                    bak_dec = ema_dec.swap_in(codec)
                    best_dec = {
                        k: v.detach().cpu().clone()
                        for k, v in codec.state_dict().items()
                        if k.startswith(("dec_", "readout"))
                    }
                    ParamDictEMA.restore(codec, bak_dec)
            print(
                f"s2 step={step+1:4d} sdtw={sdtw_acc:.4f} hs={hs_acc:.4f} "
                f"dyn={dyn_acc:.4f} sem={sem_val:.4f} "
                f"| val_sdtw={vdtw:.4f} val_dyn={vdyn:.4f} val_sem={vsem:.4f} best={best_val:.4f}@{best_step} "
                f"({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    out_ck = dict(ck)
    out_ck.update(
        backbone=best_bb,
        flow_head=best_flw,
        decoder=best_dec,
        stage2_steps=args.steps,
        selected_step=best_step,
        val_rollout_score=best_val,
        steps_ode=args.steps_ode,
        use_feedback=not args.no_feedback,
        coadapt_decoder=bool(args.coadapt_decoder),
    )
    atomic_torch_save(out_ck, args.folder / f"{args.out_name}.pt")
    print(f"Saved {args.folder / (args.out_name + '.pt')} (best step {best_step})", flush=True)


@torch.no_grad()
def cmd_eval_val(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = torch.load(args.folder / "val.pt", map_location="cpu", weights_only=True)
    ck = torch.load(args.folder / f"{args.arm}.pt", map_location="cpu", weights_only=True)
    a4_state = torch.load(args.a4 / "checkpoints/model.pt", map_location="cpu", weights_only=True)
    cfg = yaml.safe_load((args.a4 / "config.yaml").read_text())
    pad_id = int(val["pad_emb_id"])

    codec = build_codec(a4_state["hparams"]["codec"]).to(dev).eval()
    codec.load_state_dict(a4_state["codec"], strict=True)
    if ck.get("decoder") is not None:
        codec.load_state_dict(ck["decoder"], strict=False)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev)
    scale.load_state_dict(a4_state["standardizer"], strict=True)
    fk = DifferentiableSMPLXFK().to(dev).eval() if (args.mode == "flow" and not args.no_feedback) else None

    arch = ck["arch"]
    bb = Qwen3BidirectionalSignBackbone(
        args.qwen_path,
        lora_r=int(arch["lora_r"]),
        lora_alpha=float(arch["lora_alpha"]),
        lora_dropout=0.0,
        trans_width=int(arch.get("trans_width", 384)),
        trans_heads=int(arch.get("trans_heads", 8)),
        trans_layers=int(arch.get("trans_layers", 6)),
        trans_dropout=0.0,
        gradient_checkpointing=False,
        base_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
    ).to(dev)
    bb.load_trainable_state_dict(ck["backbone"])
    bb.eval()

    flow = None
    if args.mode == "flow":
        assert ck.get("flow_head") is not None
        flow = ArticulatedKinematicFlowHead(**ck["flow_arch"]).to(dev).eval()
        flow.load_state_dict(ck["flow_head"], strict=True)

    n_val = len(val["name"])
    src = val.get("src", "phoenix")
    seed = int(ck.get("seed", 0))
    preds: list[np.ndarray] = []
    used_frames: list[int] = []

    for st in range(0, n_val, 24):
        ix = list(range(st, min(n_val, st + 24)))
        _, _, ids, tmask, lang, _, _ = _collate(val, ix, dev, pad_id)
        h_t, dur_out = bb.encode_text_duration(ids, tmask, lang)
        pred_f, psi = bb.duration_field.predict_frames(h_t, tmask, lang, stride=int(codec.stride))
        if args.use_a4_duration:
            frames = torch.tensor([val["a4_pred_frames"][i] for i in ix], dtype=torch.long, device=dev)
        else:
            frames = pred_f
        used_frames.extend(frames.cpu().tolist())
        tok_lens = (frames // int(codec.stride)).clamp_min(2)
        mmask = torch.arange(int(tok_lens.max()), device=dev)[None] < tok_lens[:, None]
        phase_arg = None if args.no_elastic_phase else psi
        out = bb.decode_states_from_text(h_t, tmask, lang, mmask, text_phase=phase_arg)

        if args.mode == "anchor" or flow is None:
            y = out["mu_anchor"]
        else:
            noises = []
            for idx_i, ln in zip(ix, tok_lens.tolist(), strict=True):
                g = torch.Generator().manual_seed(stable_sample_seed(f"{src}:{val['name'][idx_i]}", seed, args.draw))
                noises.append(torch.randn(ln, 96, generator=g))
            noise = pad_sequence(noises, batch_first=True).to(dev)
            y = flow.sample_rollout(
                out["z_llm"],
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
    scores["dur_rel_mae_pct"] = float((np.abs(uf - gt_f) / gt_f).mean() * 100.0)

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
    p1.add_argument("--qwen-path", default=DEFAULT_QWEN_PATH)

    p2 = sub.add_parser("train-duration")
    p2.add_argument("folder", type=Path)
    p2.add_argument("--out-name", default="s0_dur")
    p2.add_argument("--qwen-path", default=DEFAULT_QWEN_PATH)
    p2.add_argument("--steps", type=int, default=1600)
    p2.add_argument("--batch", type=int, default=48)
    p2.add_argument("--interval", type=int, default=200)
    p2.add_argument("--lr", type=float, default=5e-4)
    p2.add_argument("--lora-lr", type=float, default=1.5e-4)
    p2.add_argument("--lora-r", type=int, default=32)
    p2.add_argument("--lora-alpha", type=float, default=64.0)
    p2.add_argument("--no-grad-ckpt", action="store_true")

    p3 = sub.add_parser("train-stage1")
    p3.add_argument("folder", type=Path)
    p3.add_argument("--init-dur", default=None)
    p3.add_argument("--out-name", default="s1_kineflow")
    p3.add_argument("--qwen-path", default=DEFAULT_QWEN_PATH)
    p3.add_argument("--steps", type=int, default=3600)
    p3.add_argument("--batch", type=int, default=16)
    p3.add_argument("--grad-accum", type=int, default=2)
    p3.add_argument("--interval", type=int, default=400)
    p3.add_argument("--lr", type=float, default=3e-4)
    p3.add_argument("--lora-lr", type=float, default=1.5e-4)
    p3.add_argument("--lora-r", type=int, default=32)
    p3.add_argument("--lora-alpha", type=float, default=64.0)
    p3.add_argument("--lora-dropout", type=float, default=0.10)
    p3.add_argument("--trans-width", type=int, default=384)
    p3.add_argument("--trans-heads", type=int, default=8)
    p3.add_argument("--trans-layers", type=int, default=6)
    p3.add_argument("--trans-dropout", type=float, default=0.20)
    p3.add_argument("--text-token-drop", type=float, default=0.15)
    p3.add_argument("--flow-width", type=int, default=384)
    p3.add_argument("--flow-layers", type=int, default=4)
    p3.add_argument("--sigma-body", type=float, default=0.40)
    p3.add_argument("--sigma-hand", type=float, default=0.70)
    p3.add_argument("--dur-weight", type=float, default=0.10)
    p3.add_argument("--flow-weight", type=float, default=1.0)
    p3.add_argument("--p-asym", type=float, default=0.35)
    p3.add_argument("--rep-weight", type=float, default=0.15)
    p3.add_argument("--no-elastic-phase", action="store_true")
    p3.add_argument("--no-self-flow", action="store_true")
    p3.add_argument("--no-flow-head", action="store_true")
    p3.add_argument("--no-grad-ckpt", action="store_true")

    p4 = sub.add_parser("train-stage2")
    p4.add_argument("folder", type=Path)
    p4.add_argument("a4", type=Path)
    p4.add_argument("--init", default="s1_kineflow")
    p4.add_argument("--out-name", default="s2_kineflow_3d")
    p4.add_argument("--reader-ckpt", type=Path, default=None)
    p4.add_argument("--qwen-path", default=DEFAULT_QWEN_PATH)
    p4.add_argument("--steps", type=int, default=1600)
    p4.add_argument("--batch", type=int, default=6)
    p4.add_argument("--grad-accum", type=int, default=2)
    p4.add_argument("--interval", type=int, default=200)
    p4.add_argument("--lr", type=float, default=1.0e-4)
    p4.add_argument("--lora-lr", type=float, default=2e-5)
    p4.add_argument("--lora-dropout", type=float, default=0.10)
    p4.add_argument("--trans-dropout", type=float, default=0.20)
    p4.add_argument("--text-token-drop", type=float, default=0.15)
    p4.add_argument("--coadapt-decoder", action="store_true")
    p4.add_argument("--dec-lr", type=float, default=3e-5)
    p4.add_argument("--rec-anchor-weight", type=float, default=1.5)
    p4.add_argument("--steps-ode", type=int, default=4)
    p4.add_argument("--sigma-body", type=float, default=0.30)
    p4.add_argument("--sigma-hand", type=float, default=0.55)
    p4.add_argument("--handshape-weight", type=float, default=0.22)
    p4.add_argument("--dynamics-weight", type=float, default=0.60)
    p4.add_argument("--semantic-weight", type=float, default=0.25)
    p4.add_argument("--val-sem-weight", type=float, default=0.30)
    p4.add_argument("--semantic-margin", type=float, default=2.0)
    p4.add_argument("--p-asym", type=float, default=0.35)
    p4.add_argument("--no-feedback", action="store_true")
    p4.add_argument("--no-grad-ckpt", action="store_true")

    p5 = sub.add_parser("eval-val")
    p5.add_argument("folder", type=Path)
    p5.add_argument("a4", type=Path)
    p5.add_argument("--arm", required=True)
    p5.add_argument("--qwen-path", default=DEFAULT_QWEN_PATH)
    p5.add_argument("--mode", choices=["anchor", "flow"], default="flow")
    p5.add_argument("--steps-ode", type=int, default=4)
    p5.add_argument("--sigma-body", type=float, default=0.40)
    p5.add_argument("--sigma-hand", type=float, default=0.70)
    p5.add_argument("--vel-scale", type=float, default=1.0)
    p5.add_argument("--draw", type=int, default=0)
    p5.add_argument("--use-a4-duration", action="store_true")
    p5.add_argument("--no-elastic-phase", action="store_true")
    p5.add_argument("--no-feedback", action="store_true")
    p5.add_argument("--tag", default=None)
    p5.add_argument("--keep-npz", action="store_true")

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "train-duration":
        cmd_train_duration(args)
    elif args.cmd == "train-stage1":
        cmd_train_stage1(args)
    elif args.cmd == "train-stage2":
        cmd_train_stage2(args)
    elif args.cmd == "eval-val":
        cmd_eval_val(args)


if __name__ == "__main__":
    main()
