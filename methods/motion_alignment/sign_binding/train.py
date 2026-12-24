from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.a4_latent_flow.flow import LatentStandardizer
from methods.motion_alignment.articulated_bridge_field.soft_dtw import (
    articulated_soft_dtw_divergence,
    extract_articulated_3d_state,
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
from methods.motion_alignment.kineflow_llm.qwen_backbone import (
    DEFAULT_QWEN_PATH,
    Qwen3TokenizerAdapter,
)
from methods.motion_alignment.unipropflow import (
    energy_score_repulsion_loss,
    kinematic_envelope_loss,
)
from slp.utils.seed import set_seed

from configs.experiments.motion_alignment.bidiflow_study import _unpack_3d_state, _collate, CORPORA
from .objective import inject
from collections import defaultdict


def donors(cache, ds):
    groups = defaultdict(list)
    ids = []
    if ds == "how2sign":
        import csv

        root = Path(yaml.safe_load(Path(CORPORA[ds]).read_text())["data"]["root"])
        with open(root / "train/re_aligned/how2sign_realigned_train_preprocessed_fps.csv") as f:
            meta = {r["SENTENCE_NAME"]: r for r in csv.DictReader(f)}
    for i, (name, text) in enumerate(zip(cache["name"], cache["texts"], strict=True)):
        key = " ".join(text.casefold().split())
        if ds == "how2sign":
            r = meta[name]
            if (
                len(key.split()) < 5
                or not 0 < float(r["END_REALIGNED"]) - float(r["START_REALIGNED"]) < 30
            ):
                key = (i,)
            else:
                key = (r["SENTENCE_ID"], key)
            sid = r["VIDEO_NAME"]
        else:
            sid = name.split("_")[1] if ds == "csl" else name.rsplit("-", 1)[0]
        ids.append((key, sid))
        groups[key].append(i)
    return [[j for j in groups[k] if ids[j][1] != sid] for k, sid in ids]


def cmd_stage2(args: argparse.Namespace) -> None:
    """Stage 2: Differentiable K-step Smooth-GP Rollout + Capped M=2 3D Energy-Score Soft-DTW."""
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
        model.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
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
            {"params": lora_p, "lr": args.lora_lr, "weight_decay": 0.01},
            {"params": head_p, "lr": args.head_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    pool = donors(train, args.corpus)
    drng = np.random.default_rng(args.seed + 1800)
    assert ck0["stats"] == train["stats"] == uc["standardizer_meta"]
    print("eligible", sum(map(bool, pool)), flush=True)
    lengths = np.asarray([len(v) for v in train["y"]])
    rng = np.random.default_rng(int(args.seed))
    val_sub = np.linspace(0, len(val["y"]) - 1, min(48, len(val["y"])), dtype=int).tolist()
    part_w = torch.tensor([1.0] * 24 + [1.35] * 48 + [0.65] * 24, device=dev)
    part_w = (part_w / part_w.mean()).repeat(2)

    def _decode_state(p_gen: torch.Tensor, sl: int, mmask: torch.Tensor) -> dict[str, torch.Tensor]:
        y_hat = unpack_stride4_patches(p_gen, sl) * mmask.float().unsqueeze(-1)
        pose_p = codec.decode(scale.inverse(y_hat, mmask), mmask).float()
        full = pose_p
        pose_p = full[:, 0::2]
        j76, lh21, rh21 = fk.forward_sparse(pose_p.reshape(-1, 133), chunk=1024)
        bsz = pose_p.shape[0]
        return full, extract_articulated_3d_state(
            j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3)
        )

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float]:
        model.eval()
        vdtw = vdyn = vamp = 0.0
        for st in range(0, len(val_sub), 12):
            ix = val_sub[st : st + 12]
            y, s3, mm, tids, tm, lg, _ = _collate(val, ix, tok, dev)
            _, pm, _ = pack_stride4_patches(y, mm)
            geo_fn_v = (
                make_geo_feedback_fn(codec, scale, fk, mm) if model.use_geo_feedback else None
            )
            p_gen = model.sample(
                tids, tm, lg, pm, steps=args.rollout_steps, cfg_scale=1.0, seed=st, geo_fn=geo_fn_v
            )
            _, pst = _decode_state(p_gen, y.shape[1], mm)
            gst = _unpack_3d_state(s3)
            dtw_o = articulated_soft_dtw_divergence(
                pst, gst, mm, gamma=0.12, band=18, handshape_weight=0.30, use_divergence=True
            )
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
    print(
        f"stage2 step=    0 (init) | val_sdtw={b_dtw:.4f} val_dyn={b_dyn:.4f} amp_w={b_amp:.3f} best={best_val:.4f}@0",
        flush=True,
    )

    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(args.steps):
        model.train()
        fac = cosine_warmup_lr_factor(step, 100, args.steps, 0.10)
        opt.param_groups[0]["lr"] = args.lora_lr * fac
        opt.param_groups[1]["lr"] = args.head_lr * fac
        opt.zero_grad(set_to_none=True)

        tdtw = trep = tenv = tfl = 0.0
        do_dur = step % 4 == 0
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

            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                # 1. Capped M=2 Differentiable K-step Smooth-GP 3D Energy-Score Soft-DTW Rollout
                # Stack both independent draws into [2*B] for a single vectorized Qwen + FK + Soft-DTW pass!
                tids2 = tids.repeat(2, 1)
                tm2 = tm.repeat(2, 1)
                lg2 = lg.repeat(2)
                pm2 = pm.repeat(2, 1)
                mm2 = mm.repeat(2, 1)
                geo_fn_tr = (
                    make_geo_feedback_fn(codec, scale, fk, mm2) if model.use_geo_feedback else None
                )
                p_ab = model.rollout_differentiable(
                    tids2,
                    tm2,
                    lg2,
                    pm2,
                    steps=args.rollout_steps,
                    detach_steps=args.detach_steps,
                    geo_fn=geo_fn_tr,
                )
                poses, st_ab = _decode_state(p_ab, sl, mm2)
                gst2 = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in gst.items()}

                dab = articulated_soft_dtw_divergence(
                    st_ab,
                    gst2,
                    mm2,
                    gamma=0.12,
                    band=18,
                    handshape_weight=args.handshape_weight,
                    use_divergence=True,
                )
                l_dtw = dab["soft_dtw"] + 0.30 * dab["dynamics"]

                st_a = {k: v[:bsz] for k, v in st_ab.items()}
                st_b = {k: v[bsz:] for k, v in st_ab.items()}
                if args.arm != "base":
                    js = [int(drng.choice(pool[i])) if pool[i] else i for i in idx]
                    use = torch.tensor([i != j for i, j in zip(idx, js)], device=dev)
                    if args.arm == "self":
                        js = idx

                    def gather(key):
                        batch = pad_sequence([train[key][j] for j in js], batch_first=True).to(dev)
                        return torch.cat([batch, batch])

                    # All primary terms are independent across clips. Expand the mean
                    # so grad(sum) recovers each clip gradient before reduction.
                    l_dtw, stats = inject(
                        fk,
                        poses,
                        mm2.repeat_interleave(2, 1),
                        l_dtw.expand(len(poses)),
                        gather("poses"),
                        gather("observed") & use.repeat(2)[:, None],
                        weight=0.5 * min(1, (step + 1) / 100),
                        shift=args.arm == "shift",
                    )
                    if step % 50 == 0:
                        print(
                            "projection",
                            step,
                            stats["active"].sum().item(),
                            stats["cosine"].abs().max().item(),
                            stats["ratio"].mean().item(),
                            flush=True,
                        )
                if args.es_beta > 0.0:
                    l_rep = energy_score_repulsion_loss(st_a, st_b, gst, mm, beta=args.es_beta)[
                        "loss"
                    ]
                else:
                    l_rep = l_dtw.new_zeros(())

                if args.env_weight > 0.0:
                    l_env = kinematic_envelope_loss(st_ab, gst2, mm2, under_weight=0.60)["total"]
                else:
                    l_env = l_dtw.new_zeros(())

                # 2. Smooth-GP Flow + Unconditional CFG Anchor (preserves CFG score & smooth field!)
                t_u = torch.rand(bsz, 1, device=dev) * 0.96
                t_clip = torch.where(
                    torch.rand(bsz, 1, device=dev) < 0.25, torch.zeros_like(t_u), t_u
                )
                t_patch = t_clip.expand(bsz, m_len)
                eps = sample_smooth_gp_noise((bsz, m_len, PATCH_DIM), device=dev, ell=model.gp_ell)
                y_t = ((1.0 - t_patch[:, :, None]) * eps + t_patch[:, :, None] * p_clean) * pmf[
                    :, :, None
                ]
                drop_m = torch.rand(bsz, device=dev) < float(args.uncond_drop)
                x1_hat = model.forward_flow(tids, tm, lg, y_t, t_patch, pm, drop_text_mask=drop_m)[
                    "x1_hat"
                ]
                need_w = (1.0 - 0.5 * t_patch) * pmf
                l_flow = (
                    ((x1_hat - p_clean).square() * part_w[None, None, :]).mean(dim=-1) * need_w
                ).sum() / need_w.sum().clamp_min(1.0)

                # 3. Lightweight Duration Anchor
                l_dur = (
                    ElasticDurationField.compute_loss(model.predict_duration(tids, tm, lg), yl, tm)
                    if do_dur
                    else l_dtw.new_zeros(())
                )

                total = (
                    l_dtw
                    + l_rep
                    + float(args.env_weight) * l_env
                    + float(args.flow_weight) * l_flow
                    + 0.08 * l_dur
                )

            (total / accum).backward()
            tdtw += float(l_dtw.item()) / accum
            trep += float(l_rep.item()) / accum
            tenv += float(l_env.item()) / accum
            tfl += float(l_flow.item()) / accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        opt.step()

        if (step + 1) % 10 == 0 and (step + 1) % args.interval != 0:
            print(
                f"stage2 step={step + 1:5d} dtw={tdtw:.4f} rep={trep:.4f} env={tenv:.4f} fl={tfl:.4f} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

        if (step + 1) % args.interval == 0 or step + 1 == args.steps:
            vdtw, vdyn, vamp = _eval_val()
            vscore = vdtw + 0.30 * vdyn
            if vscore < best_val:
                best_val = vscore
                best_step = step + 1
            if step + 1 == args.steps or best_step == step + 1:
                atomic_torch_save(
                    {
                        "model": model.trainable_state_dict(),
                        "model_cfg": model_cfg,
                        "stats": train["stats"],
                        "seed": int(args.seed),
                        "step": step + 1,
                        "arm": args.arm,
                        "corpus": args.corpus,
                        "val_score": vscore,
                        "stage": 2,
                        "rollout_steps": int(args.rollout_steps),
                    },
                    args.out_dir
                    / (f"{args.out_name}.pt" if step + 1 == args.steps else f"step{step + 1}.pt"),
                )
            print(
                f"stage2 step={step + 1:5d} dtw={tdtw:.4f} rep={trep:.4f} env={tenv:.4f} fl={tfl:.4f} "
                f"| val_sdtw={vdtw:.4f} val_dyn={vdyn:.4f} amp_w={vamp:.3f} best={best_val:.4f}@{best_step} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    p_s2 = argparse.ArgumentParser()
    p_s2.add_argument("--arm", choices=["base", "bind", "shift", "self"], required=True)
    p_s2.add_argument("--corpus", choices=list(CORPORA), required=True)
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

    cmd_stage2(p_s2.parse_args())
