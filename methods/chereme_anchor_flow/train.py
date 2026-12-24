"""Sequential Single-GPU 4-Stage Training & Validation Pipeline for CAF-Sign (chereme_anchor_flow).

Strictly zero test access! All model development, ablations, and checkpoint selection use `val` only.
Commands:
  1. train-codec        : Stage 1 — Unified multilingual 6D-SO(3) KinemaCheremeCodec (56,429 clips) + Gate 1 oracle check
  2. cache-data         : Pre-encode compact FP16 caches (latents + stride-2 3D chereme states + texts)
  3. train-stage2-multi : Stage 2 — Unified multilingual Full-Transformer Staggered Anchor-Flow LLM (56,429 clips)
  4. run-caget          : Stage 3 — Continuous Anchor-GET (CA-GET) co-evolving ONLY codec.encoder E_phi + refresh caches
  5. train-reader       : Train-only fine-grained contrastive sign reader (ZERO SiCLIP/val/test leakage!)
  6. train-stage4       : Stage 4 — Per-corpus E2E 6-step Staggered 3D Chereme-Binding + Full-SO(3) Energy-Score + Semantic Rollout
  7. eval-val           : Full 4-pillar validation audit (SOKE + realism/physical + 4-chereme binding + SiCLIP)
  8. pack-bundle        : Pack standalone BF16 inference bundle for BaseMethod / frozen test evaluation
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.utils.seed import set_seed

from .codec import KinemaCheremeCodec, LatentStandardizer, zero_pad
from .diagnostics import SOKE_METRICS, evaluate_val_predictions
from .flow_llm import (
    DEFAULT_QWEN_PATH,
    CheremeAnchorFlowLLM,
    Qwen3TokenizerAdapter,
    make_proprio_feedback_fn,
    sample_salience_training_times,
    sample_smooth_gp_noise,
    sample_staggered_training_times,
    stable_seed,
)
from .geometry import (
    KinemaSMPLX,
    compute_smcc_anchor_salience,
    extract_chereme_state,
    pack_chereme_state,
    unpack_chereme_state,
)
from .objectives import (
    TrainOnlyContrastiveSignReader,
    chereme_bound_soft_dtw_divergence,
    compute_codec_loss,
    continuous_anchor_get_loss,
    extract_reader_3d_features,
    full_orientation_energy_score_loss,
    full_orientation_envelope_loss,
    salience_pgl_loss,
)

CORPORA = {
    "phoenix": ("configs/data/phoenix_smplx.yaml", 0),
    "csl": ("configs/data/csl_smplx.yaml", 1),
    "how2sign": ("configs/data/how2sign_smplx_soke.yaml", 2),
}


def atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def cosine_warmup(step: int, warmup: int, total: int, min_fac: float = 0.05) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_fac + 0.5 * (1.0 - min_fac) * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))


def _preload_split(corpus: str, split: str) -> dict:
    yaml_p, lang_id = CORPORA[corpus]
    cfg = yaml.safe_load(Path(yaml_p).read_text())
    sp = load_sign_smplx_split(cfg, split)
    poses = [np.asarray(sp.targets[i], dtype=np.float32) for i in range(len(sp.inputs))]
    texts = [x["text"] for x in sp.inputs]
    names = [x["name"] for x in sp.inputs]
    lens = np.asarray([len(p) for p in poses], dtype=np.int64)
    return {"poses": poses, "texts": texts, "names": names, "lang": lang_id, "lens": lens, "src": corpus}


def _collate_raw(data: dict, indices: list[int], device: torch.device, multiple: int = 4) -> tuple[Tensor, Tensor, list[str], Tensor]:
    seqs = []
    lens = []
    texts = []
    for i in indices:
        arr = data["poses"][i]
        t_len = (len(arr) // multiple) * multiple
        t_len = max(multiple, t_len)
        seqs.append(torch.from_numpy(arr[:t_len]))
        lens.append(t_len)
        texts.append(data["texts"][i])
    x = pad_sequence(seqs, batch_first=True).to(device=device, dtype=torch.float32)
    l_t = torch.tensor(lens, dtype=torch.long, device=device)
    fm = torch.arange(x.shape[1], device=device)[None] < l_t[:, None]
    lg = torch.full((len(indices),), int(data["lang"]), dtype=torch.long, device=device)
    return x, fm, texts, lg


def _sample_bucket_indices(lens: np.ndarray, batch: int, rng: np.random.Generator) -> list[int]:
    cands = rng.integers(len(lens), size=batch * 8)
    cands = cands[lens[cands].argsort()]
    bkt = int(rng.integers(8))
    return cands[bkt * batch : (bkt + 1) * batch].tolist()


def _text_hash_tensor(texts: list[str], device: torch.device) -> Tensor:
    vals = [int.from_bytes(hashlib.blake2b(t.strip().encode("utf-8"), digest_size=8).digest(), "little", signed=True) for t in texts]
    return torch.tensor(vals, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Stage 1: Train KinemaCheremeCodec + Gate 1 Oracle Verification
# ---------------------------------------------------------------------------


def cmd_train_codec(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    codec = KinemaCheremeCodec(
        stride=int(args.stride),
        latent_dims=(args.d_part, args.d_part, args.d_part, args.d_part),
        enc_width=int(args.enc_width),
        dec_width=int(args.dec_width),
        heads=int(args.heads),
        dec_blocks=int(args.dec_blocks),
        dropout=float(args.dropout),
        arm_chain_v2=bool(args.arm_chain_v2),
    ).to(dev)
    ema_codec = copy.deepcopy(codec).eval()
    for p in ema_codec.parameters():
        p.requires_grad_(False)
    fk = KinemaSMPLX().to(dev).eval()
    print(f"KinemaCheremeCodec params={sum(p.numel() for p in codec.parameters())/1e6:.2f}M | cfg={codec.config_dict()}", flush=True)

    names = ("phoenix", "csl", "how2sign")
    print("Preloading all 3 train & val corpora into RAM...", flush=True)
    tr_sets = {c: _preload_split(c, "train") for c in names}
    va_sets = {c: _preload_split(c, "val") for c in names}
    counts = np.array([len(tr_sets[c]["poses"]) for c in names], dtype=np.float64)
    probs = (counts ** 0.65) / (counts ** 0.65).sum()
    print(f"Loaded clips={dict(zip(names, counts.astype(int).tolist()))} | probs={probs.round(3).tolist()}", flush=True)

    opt = torch.optim.AdamW(codec.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(dev.type == "cuda"))
    rng = np.random.default_rng(int(args.seed))

    @torch.no_grad()
    def _eval_val() -> tuple[float, dict[str, float]]:
        ema_codec.eval()
        per = {}
        for c in names:
            d = va_sets[c]
            sub = np.linspace(0, len(d["poses"]) - 1, min(128, len(d["poses"])), dtype=int).tolist()
            tot = 0.0
            for st in range(0, len(sub), 32):
                ix = sub[st : st + 32]
                x, fm, _, _ = _collate_raw(d, ix, dev, multiple=codec.stride)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    lo = compute_codec_loss(ema_codec, x, fm, fk, latent_noise_std=0.0, fk_subsample=2)
                tot += float(lo["total"].item()) * len(ix)
            per[c] = tot / len(sub)
        return float(np.mean(list(per.values()))), per

    best_val = float("inf")
    best_sd = None
    t0 = time.monotonic()

    for step in range(int(args.steps)):
        codec.train()
        opt.param_groups[0]["lr"] = float(args.lr) * cosine_warmup(step, 500, int(args.steps), 0.05)
        c = names[int(rng.choice(len(names), p=probs))]
        ix = _sample_bucket_indices(tr_sets[c]["lens"], int(args.batch), rng)
        x, fm, _, _ = _collate_raw(tr_sets[c], ix, dev, multiple=codec.stride)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lo = compute_codec_loss(codec, x, fm, fk, latent_noise_std=0.03, latent_noise_prob=0.25, fk_subsample=2)
        lo["total"].backward()
        torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            decay = 0.995 if step > 500 else 0.98
            for pe, p in zip(ema_codec.parameters(), codec.parameters()):
                pe.mul_(decay).add_(p, alpha=1.0 - decay)

        if (step + 1) % int(args.interval) == 0 or step + 1 == int(args.steps):
            vm, vp = _eval_val()
            if vm < best_val:
                best_val = vm
                best_sd = {k: v.detach().cpu().clone() for k, v in ema_codec.state_dict().items()}
                atomic_save({"codec": best_sd, "codec_cfg": codec.config_dict(), "step": step + 1, "val_macro": best_val}, args.out_dir / "codec_best_raw.pt")
            print(
                f"codec step={step+1:5d} geo={lo['geo'].item():.4f} fk={lo['fk'].item():.4f} palm={lo['palm'].item():.4f} act={lo['act'].item():.4f} "
                f"| val_macro={vm:.4f} ({', '.join(f'{k}:{v:.4f}' for k, v in vp.items())}) best={best_val:.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    assert best_sd is not None
    codec.load_state_dict(best_sd, strict=True)
    codec.eval()

    # Fit unified LatentStandardizer across ALL 56,429 train clips!
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev)
    s1 = torch.zeros(codec.latent_dim, dtype=torch.float64, device=dev)
    s2 = torch.zeros(codec.latent_dim, dtype=torch.float64, device=dev)
    n_tok = 0
    with torch.no_grad():
        for c in names:
            d = tr_sets[c]
            for st in range(0, len(d["poses"]), 64):
                ix = list(range(st, min(len(d["poses"]), st + 64)))
                x, fm, _, _ = _collate_raw(d, ix, dev, multiple=codec.stride)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    z, tm, _ = codec.encode(x, fm, fk)
                zv = z[tm].double()
                s1 += zv.sum(dim=0)
                s2 += zv.square().sum(dim=0)
                n_tok += len(zv)
    mu = (s1 / max(n_tok, 1)).float()
    sd = ((s2 / max(n_tok, 1) - mu.double().square()).clamp_min(1e-6).sqrt()).float()
    scale.mean.copy_(mu)
    scale.scale.copy_(sd.clamp_min(scale.std_floor))

    # Gate 1: Full Oracle Reconstruction Audit on all 3 val splits!
    oracle = {}
    with torch.no_grad():
        for c in names:
            d = va_sets[c]
            sub = np.linspace(0, len(d["poses"]) - 1, min(200, len(d["poses"])), dtype=int).tolist()
            recs, gts = [], []
            for st in range(0, len(sub), 32):
                ix = sub[st : st + 32]
                x, fm, _, _ = _collate_raw(d, ix, dev, multiple=codec.stride)
                z, tm, _ = codec.encode(x, fm, fk)
                dec = codec.decode(z, tm, fk)
                p_np = dec.pose_133.float().cpu().numpy()
                for row, idx_i in zip(p_np, ix, strict=True):
                    ln = (len(d["poses"][idx_i]) // codec.stride) * codec.stride
                    recs.append(row[:ln].copy())
                    gts.append(d["poses"][idx_i][:ln].copy())
            sc = evaluate(recs, gts, ["soke_dtw_jpe_body", "soke_dtw_jpe_hand", "soke_dtw_pa_jpe_hand", "soke_speed_ratio_body", "soke_speed_ratio_hand"])
            oracle[c] = {k: round(float(v), 4) for k, v in sc.items()}
            print(f"[Gate 1 Oracle {c}] {oracle[c]}", flush=True)

    out_pt = args.out_dir / "chereme_codec.pt"
    atomic_save(
        {
            "codec": best_sd,
            "codec_cfg": codec.config_dict(),
            "standardizer": scale.state_dict(),
            "n_tokens": int(n_tok),
            "val_macro": best_val,
            "oracle_val_sub200": oracle,
        },
        out_pt,
    )
    (args.out_dir / "codec_best_raw.pt").unlink(missing_ok=True)
    print(f"Saved {out_pt} (n_tokens={n_tok})", flush=True)


# ---------------------------------------------------------------------------
# Cache Compact FP16 Latents + Stride-2 3D Chereme States
# ---------------------------------------------------------------------------


@torch.no_grad()
def _build_cache_for_split(
    corpus: str, split: str, codec: KinemaCheremeCodec, scale: LatentStandardizer, fk: KinemaSMPLX, dev: torch.device
) -> dict:
    d = _preload_split(corpus, split)
    y_list, s3_list = [], []
    for st in range(0, len(d["poses"]), 64):
        ix = list(range(st, min(len(d["poses"]), st + 64)))
        x, fm, _, _ = _collate_raw(d, ix, dev, multiple=codec.stride)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            z, tm, meta = codec.encode(x, fm, fk)
        y_std = scale(z, tm).half().cpu()
        # Pack stride-2 (12.5 Hz) 3D chereme state [B, T/2, 211] in FP16
        st_full = meta["state"]
        st_s2 = {k: v[:, 0::2] for k, v in st_full.items()}
        packed = pack_chereme_state(st_s2).half().cpu()
        for b_i, idx_i in enumerate(ix):
            m_len = int(tm[b_i].sum().item())
            s2_len = m_len * (codec.stride // 2)
            y_list.append(y_std[b_i, :m_len].clone())
            s3_list.append(packed[b_i, :s2_len].clone())
    return {
        "y": y_list,
        "state3d": s3_list,
        "texts": d["texts"],
        "names": d["names"],
        "lang": [int(d["lang"])] * len(d["names"]),
        "src": corpus,
    }


def cmd_cache_data(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    fk = KinemaSMPLX().to(dev).eval()
    codec = KinemaCheremeCodec(**ck["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(ck["codec"], strict=True)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(ck["standardizer"], strict=True)

    for c in args.corpora.split(","):
        c = c.strip()
        for split in ("train", "val"):
            t0 = time.monotonic()
            cache = _build_cache_for_split(c, split, codec, scale, fk, dev)
            out_p = args.cache_dir / c / f"{split}.pt"
            atomic_save(cache, out_p)
            print(f"Cached {c}/{split}: n={len(cache['y'])} -> {out_p} ({time.monotonic()-t0:.1f}s)", flush=True)


def _resample_seq_1d(x: Tensor, new_len: int) -> Tensor:
    if len(x) == new_len or len(x) <= 1:
        return x.float()
    return F.interpolate(x.float().T.unsqueeze(0), size=new_len, mode="linear", align_corners=True)[0].T


def _collate_cache(
    cache: dict,
    indices: list[int],
    tok: Qwen3TokenizerAdapter,
    dev: torch.device,
    *,
    speed_aug: float = 0.0,
    rng: np.random.Generator | None = None,
):
    ys = [cache["y"][i] for i in indices]
    s3 = [cache["state3d"][i] for i in indices]
    if speed_aug > 0.0 and rng is not None:
        ys_w, s3_w = [], []
        for yi, si in zip(ys, s3, strict=True):
            fac = float(rng.uniform(1.0 - speed_aug, 1.0 + speed_aug))
            nm = max(10, min(100, int(round(len(yi) * fac))))
            ys_w.append(_resample_seq_1d(yi, nm))
            s3_w.append(_resample_seq_1d(si, nm * 2))
        ys, s3 = ys_w, s3_w
    texts = [cache["texts"][i] for i in indices]
    y_lens = torch.tensor([len(v) for v in ys], dtype=torch.long)
    s2_lens = torch.tensor([len(v) for v in s3], dtype=torch.long)
    pmask = (torch.arange(int(y_lens.max()))[None] < y_lens[:, None]).to(dev)
    s2mask = (torch.arange(int(s2_lens.max()))[None] < s2_lens[:, None]).to(dev)
    y = pad_sequence(ys, batch_first=True).to(dev).float()
    state_packed = pad_sequence(s3, batch_first=True).to(dev).float()
    tids, tmask = tok.encode_batch(texts, device=dev)
    lang = torch.tensor([cache["lang"][i] for i in indices], dtype=torch.long, device=dev)
    return y, state_packed, pmask, s2mask, tids, tmask, lang, y_lens.to(dev), texts


# ---------------------------------------------------------------------------
# Stage 2: Unified Multilingual Full-Transformer Staggered Anchor-Flow Pretraining
# ---------------------------------------------------------------------------


def cmd_train_stage2(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = [c.strip() for c in args.corpora.split(",")]
    trains = {c: torch.load(args.cache_dir / c / "train.pt", map_location="cpu", weights_only=True) for c in names}
    vals = {c: torch.load(args.cache_dir / c / "val.pt", map_location="cpu", weights_only=True) for c in names}
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)

    fk = KinemaSMPLX().to(dev).eval()
    codec = KinemaCheremeCodec(**uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(uc["codec"], strict=True)
    codec.requires_grad_(False)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(uc["standardizer"], strict=True)
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    switched_v = False
    if args.init_ckpt is not None:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        llm = CheremeAnchorFlowLLM(DEFAULT_QWEN_PATH, **ck0["llm_cfg"]).to(dev)
        llm.load_saved_state_dict(ck0["llm"])
        if args.unlock_full and llm.train_mode == "lora":
            # Progressive Capacity Unlocking: merge converged LoRA r=64 (W + scale*B@A), unlock 440M FP32 transformer!
            n_m = llm.unlock_full_transformer()
            print(f"Progressive Unlocking: merged {n_m} LoRA layers into full 440M FP32 Qwen3 from {args.init_ckpt}", flush=True)
        else:
            print(f"Initialized Stage-2 LLM ({llm.train_mode}) from {args.init_ckpt}", flush=True)
        if args.pred_type == "v" and llm.pred_type != "v":
            llm.switch_to_velocity_prediction(reset_last_layer=True)
            switched_v = True
            print("Switched Stage-2 LLM to True Logit-Normal Velocity-Matching Rectified Flow (pred_type='v')!", flush=True)
    else:
        llm = CheremeAnchorFlowLLM(
            DEFAULT_QWEN_PATH,
            latent_dim=codec.latent_dim,
            train_mode=args.train_mode,
            lora_r=int(args.lora_r),
            lora_alpha=float(args.lora_r * 2),
            gp_ell=float(args.gp_ell),
            head_dropout=float(args.head_dropout),
            use_lexical_phase=bool(args.lexical_phase or args.adaptive_anchors),
            use_adaptive_anchors=bool(args.adaptive_anchors),
            pred_type=args.pred_type,
        ).to(dev)
    if args.grad_ckpt and hasattr(llm.qwen, "gradient_checkpointing_enable"):
        llm.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Maintain FP32 EMA shadow of trainable parameters (NEVER BF16 — avoids 0.002 < bf16_eps underflow freeze!)
    ema_shadow = {n: p.detach().float().clone() for n, p in llm.named_parameters() if p.requires_grad}

    qwen_p = [p for n, p in llm.named_parameters() if p.requires_grad and n.startswith("qwen.")]
    head_p = [p for n, p in llm.named_parameters() if p.requires_grad and not n.startswith("qwen.")]
    print(
        f"Stage-2 CheremeAnchorFlowLLM ({llm.train_mode}) trainable={sum(p.numel() for p in qwen_p+head_p)/1e6:.2f}M "
        f"(qwen={sum(p.numel() for p in qwen_p)/1e6:.2f}M, heads={sum(p.numel() for p in head_p)/1e6:.2f}M) | uniform={args.uniform_only}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": qwen_p, "lr": float(args.qwen_lr), "weight_decay": float(args.weight_decay)},
            {"params": head_p, "lr": float(args.head_lr), "weight_decay": float(args.weight_decay)},
        ],
        betas=(0.9, 0.95),
        fused=(dev.type == "cuda"),
    )

    lens_map = {c: np.asarray([len(v) for v in trains[c]["y"]]) for c in names}
    counts = np.asarray([len(lens_map[c]) for c in names], dtype=np.float64)
    probs = (counts ** 0.65) / (counts ** 0.65).sum()
    print(f"Stage-2 corpora={names} counts={counts.astype(int).tolist()} probs={probs.round(3).tolist()}", flush=True)

    rng = np.random.default_rng(int(args.seed))
    val_subs = {c: np.linspace(0, len(vals[c]["y"]) - 1, min(64, len(vals[c]["y"])), dtype=int).tolist() for c in names}

    # Chereme-part weights: [Body(1.0), Wrist-SE3(1.50), LHand(1.35), RHand(1.35)]
    d_b, d_w, d_l, d_r = codec.latent_dims
    part_w = torch.tensor([1.0] * d_b + [1.50] * d_w + [1.35] * d_l + [1.35] * d_r, device=dev)
    part_w = part_w / part_w.mean()

    def _swap_ema(apply: bool, backup: dict[str, Tensor] | None = None) -> dict[str, Tensor]:
        if apply:
            bk = {}
            with torch.no_grad():
                for n, p in llm.named_parameters():
                    if n in ema_shadow:
                        bk[n] = p.detach().clone()
                        p.copy_(ema_shadow[n].to(p.dtype))
            return bk
        assert backup is not None
        with torch.no_grad():
            for n, p in llm.named_parameters():
                if n in backup:
                    p.copy_(backup[n])
        return {}

    @torch.no_grad()
    def _eval_val_multi() -> dict[str, float]:
        bk = _swap_ema(True)
        llm.eval()
        res = {}
        eval_steps = 16 if llm.pred_type == "v" else 6
        eval_cfg = 1.5 if llm.pred_type == "v" else 1.25
        for c in names:
            vdtw = vaw = 0.0
            for st in range(0, len(val_subs[c]), 16):
                ix = val_subs[c][st : st + 16]
                y, s3, pm, s2m, tids, tm, lg, _, _ = _collate_cache(vals[c], ix, tok, dev)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    dur_v = llm.predict_duration(tids, tm, lg) if llm.use_lexical_phase else None
                    td_v = dur_v["tok_dur"] if dur_v is not None else None
                    ht_v = dur_v["h_text"] if dur_v is not None else None
                    y_gen = llm.sample(tids, tm, lg, pm, steps=eval_steps, cfg_scale=eval_cfg, seed=st, uniform=args.uniform_only, tok_dur=td_v, h_text=ht_v)
                    dec = codec.decode(scale.inverse(y_gen, pm), pm, fk)
                pr_r = dec.rot41.float()[:, 0::2]
                pr_e = dec.expr.float()[:, 0::2]
                bsz, sl = pr_r.shape[:2]
                j76, lh21, rh21 = fk.forward_from_rotmats(pr_r.reshape(-1, 41, 3, 3), pr_e.reshape(-1, 10), chunk=2048)
                pst = extract_chereme_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3), face_norm=dec.pose_133[:, 0::2, 120:133], frame_mask=s2m)
                pst["activity"] = torch.sigmoid(dec.act_logits[:, 0::2])
                gst = unpack_chereme_state(s3)
                dtw_o = chereme_bound_soft_dtw_divergence(pst, gst, s2m, gamma=0.12, band=18, hold_boost=0.45)
                env_o = full_orientation_envelope_loss(pst, gst, s2m)
                vdtw += float(dtw_o["soft_dtw"].item()) * len(ix)
                vaw += float(env_o["amp_wrist"].item()) * len(ix)
            res[c] = vdtw / len(val_subs[c])
            res[f"{c}_aw"] = vaw / len(val_subs[c])
        res["macro"] = float(np.mean([res[c] for c in names]))
        _swap_ema(False, bk)
        return res

    def _fmt_vr(v: dict[str, float]) -> str:
        return ", ".join(f"{k}:{v[k]:.3f}(aw={v[k + '_aw']:.2f})" for k in names)

    best_val = float("inf")
    best_step = 0
    if args.init_ckpt is not None and not switched_v:
        vr0 = _eval_val_multi()
        best_val = vr0["macro"]
        print(f"s2 step=    0 (init) | val({_fmt_vr(vr0)}, macro={vr0['macro']:.3f})", flush=True)
    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))
    warmup_steps = min(500, max(100, int(args.steps) // 10))

    for step in range(int(args.steps)):
        llm.train()
        fac = cosine_warmup(step, warmup_steps, int(args.steps), 0.05)
        opt.param_groups[0]["lr"] = float(args.qwen_lr) * fac
        opt.param_groups[1]["lr"] = float(args.head_lr) * fac
        opt.zero_grad(set_to_none=True)

        tx1 = tfk = tdur = 0.0
        do_fk = (step >= 200) and ((step + 1) % int(args.fk_every) == 0)

        for acc_i in range(accum):
            c = names[int(rng.choice(len(names), p=probs))]
            ix = _sample_bucket_indices(lens_map[c], int(args.batch), rng)
            y, s3, pm, s2m, tids, tm, lg, yl, _ = _collate_cache(
                trains[c], ix, tok, dev, speed_aug=float(args.speed_aug), rng=rng,
            )
            bsz, m_len, dim = y.shape
            pmf = pm.float()

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                is_v = llm.pred_type == "v"
                gst = unpack_chereme_state(s3)
                l_sal = y.new_zeros(())
                sal_gt = None
                td_tr = None
                ht_tr = None
                sw_smcc = float(args.smcc_train_weight)
                if llm.use_lexical_phase:
                    with torch.no_grad():
                        d_tr = llm.predict_duration(tids, tm, lg)
                        td_tr = d_tr["tok_dur"].detach()
                        ht_tr = d_tr["h_text"].detach()
                if llm.use_adaptive_anchors or sw_smcc > 0.0:
                    sal_gt = compute_smcc_anchor_salience(gst, s2m, pool_stride=2)[:, :m_len]
                if llm.use_adaptive_anchors:
                    sal_out = llm.predict_anchor_salience(tids, tm, pm, tok_dur=td_tr, h_text=ht_tr)
                    l_sal = salience_pgl_loss(sal_out["logits"], sal_gt, pm)
                    t_mat = sample_salience_training_times(sal_gt, uniform_only=args.uniform_only)
                else:
                    t_mat = sample_staggered_training_times(bsz, m_len, dev, uniform_only=args.uniform_only, logit_normal=is_v)
                eps = sample_smooth_gp_noise((bsz, m_len, dim), device=dev, ell=llm.gp_ell)
                y_t = ((1.0 - t_mat[:, :, None]) * eps + t_mat[:, :, None] * y) * pmf[:, :, None]
                drop_m = torch.rand((bsz,), device=dev) < float(args.uncond_drop)

                out_fl = llm.forward_flow(
                    tids, tm, lg, y_t, t_mat, pm,
                    drop_text_mask=drop_m,
                    text_token_drop_p=float(args.text_token_drop),
                    tok_dur=td_tr,
                    sal_prob=sal_gt if llm.use_adaptive_anchors else None,
                    h_text=ht_tr,
                )
                x1_hat = out_fl["x1_hat"]
                l_lstd = y.new_zeros(())

                if is_v:
                    v_hat = out_fl["v_hat"]
                    v_tgt = y - eps
                    l_x1 = (((v_hat - v_tgt).square() * part_w[None, None, :]).mean(dim=-1) * pmf).sum() / pmf.sum().clamp_min(1.0)
                    if m_len > 1:
                        vm = (pm[:, 1:] & pm[:, :-1]).float()
                        dv = (((v_hat[:, 1:] - v_hat[:, :-1]) - (v_tgt[:, 1:] - v_tgt[:, :-1])).square() * part_w[None, None, :]).mean(dim=-1)
                        l_vel = (dv * vm).sum() / vm.sum().clamp_min(1.0)
                    else:
                        l_vel = l_x1.new_zeros(())
                else:
                    # 1. Clean-target x1 flow MSE (+ optional FVS-style training-only GT SMCC articulation emphasis!)
                    if llm.use_adaptive_anchors:
                        need_w = (0.70 + 0.60 * t_mat) * pmf
                    else:
                        need_w = (1.0 - 0.5 * t_mat) * pmf
                    if sw_smcc > 0.0 and sal_gt is not None:
                        need_w = need_w * ((1.0 - 0.5 * sw_smcc) + sw_smcc * sal_gt)
                    l_x1 = (((x1_hat - y).square() * part_w[None, None, :]).mean(dim=-1) * need_w).sum() / need_w.sum().clamp_min(1.0)

                    # 2. Temporal latent velocity consistency
                    if m_len > 1:
                        vm = (pm[:, 1:] & pm[:, :-1]).float()
                        dv = (((x1_hat[:, 1:] - x1_hat[:, :-1]) - (y[:, 1:] - y[:, :-1])).square() * part_w[None, None, :]).mean(dim=-1)
                        l_vel = (dv * vm).sum() / vm.sum().clamp_min(1.0)
                    else:
                        l_vel = l_x1.new_zeros(())

                    # 2b. Lightweight latent temporal-std preservation on mid/high-t (zero FK cost, prevents How2Sign amplitude collapse!)
                    if llm.use_adaptive_anchors and m_len > 2:
                        t_clip = (t_mat * pmf).sum(dim=1) / pmf.sum(dim=1).clamp_min(1.0)
                        hi_m = t_clip >= 0.30
                        if hi_m.any():
                            pm_hi = pmf[hi_m]
                            den_hi = pm_hi.sum(dim=1, keepdim=True).clamp_min(1.0)

                            def _tstd(z_in: Tensor) -> Tensor:
                                mu_z = (z_in.float() * pm_hi.unsqueeze(-1)).sum(dim=1, keepdim=True) / den_hi.unsqueeze(-1)
                                var_z = ((z_in.float() - mu_z).square() * pm_hi.unsqueeze(-1)).sum(dim=1) / den_hi
                                return (var_z + 1e-4).sqrt()

                            lr_std = torch.log((_tstd(x1_hat[hi_m]) + 1e-3) / (_tstd(y[hi_m]) + 1e-3))
                            l_lstd = F.smooth_l1_loss(lr_std, torch.zeros_like(lr_std), beta=0.15) + 0.35 * F.relu(-lr_std).square().mean()

                # 3. Exact 3D SMPL-X FK + Arm-Chain + Full-SO(3) Palm + Landmarks + Canonical Handshape + Finger Geo
                #    Weight FK by t^1.5 for adaptive anchors (or t^2 for v-pred) so low-t noise NEVER pulls fingers to mean claw!
                l_fk = l_x1.new_zeros(())
                if do_fk and acc_i == 0:
                    dec = codec.decode(scale.inverse(x1_hat, pm), pm, fk)
                    pr_r = dec.rot41.float()[:, 0::2]
                    pr_e = dec.expr.float()[:, 0::2]
                    sl = pr_r.shape[1]
                    j76, lh21, rh21 = fk.forward_from_rotmats(pr_r.reshape(-1, 41, 3, 3), pr_e.reshape(-1, 10), chunk=2048)
                    pst = extract_chereme_state(j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3), face_norm=dec.pose_133[:, 0::2, 120:133], frame_mask=s2m)
                    s2f = s2m.float()
                    if is_v:
                        t_s2 = t_mat.repeat_interleave(2, dim=1)[:, :sl]
                        s2w = s2f * t_s2.square()
                    elif llm.use_adaptive_anchors:
                        t_s2 = t_mat.repeat_interleave(2, dim=1)[:, :sl]
                        s2w = s2f * (0.20 + 0.80 * t_s2.pow(1.5))
                    else:
                        s2w = s2f
                    if sw_smcc > 0.0 and sal_gt is not None:
                        sal_s2 = sal_gt.repeat_interleave(2, dim=1)[:, :sl]
                        s2w = s2w * ((1.0 - 0.5 * sw_smcc) + sw_smcc * sal_s2)
                    den = s2w.sum(dim=1).clamp_min(1e-3)

                    def _e3(a: Tensor, g: Tensor, sc: float) -> Tensor:
                        d = ((a - g).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
                        return ((d * s2w).sum(dim=1) / den).mean()

                    dp = ((pst["palm_rot"] - gst["palm_rot"]).square().sum(dim=(-1, -2)) + 1e-8).sqrt().mean(dim=-1) / 0.50
                    fg_d = (pst["finger_geo"].float() - gst["finger_geo"].float()).abs().mean(dim=(-1, -2)) / 0.015
                    df = F.smooth_l1_loss(pst["face"], gst["face"], beta=0.1, reduction="none").mean(dim=-1)
                    da = F.binary_cross_entropy_with_logits(dec.act_logits.float()[:, 0::2], gst["activity"].float(), reduction="none").mean(dim=-1)
                    l_fk = (
                        0.18 * _e3(pst["body"], gst["body"], 0.12)
                        + 0.14 * _e3(pst["arm_chain"], gst["arm_chain"], 0.09)
                        + 0.16 * _e3(pst["landmarks"], gst["landmarks"], 0.12)
                        + 0.18 * ((dp * s2w).sum(dim=1) / den).mean()
                        + 0.14 * 0.5 * (_e3(pst["lhand_c"], gst["lhand_c"], 0.035) + _e3(pst["rhand_c"], gst["rhand_c"], 0.035))
                        + 0.12 * ((fg_d * s2w).sum(dim=1) / den).mean()
                        + 0.04 * ((df * s2w).sum(dim=1) / den).mean()
                        + 0.04 * ((da * s2w).sum(dim=1) / den).mean()
                    )

                # 4. Calibrated Non-Regressive Duration loss on an UNBUCKETED random batch (every 4 steps -> prevents 30x Qwen3 duration memorization!)
                if acc_i == 0 and (step % 4 == 0):
                    dur_ix = rng.integers(len(lens_map[c]), size=min(32, len(lens_map[c]))).tolist()
                    dur_texts = [trains[c]["texts"][i] for i in dur_ix]
                    dur_tids, dur_tm = tok.encode_batch(dur_texts, device=dev)
                    dur_lg = torch.tensor([trains[c]["lang"][i] for i in dur_ix], dtype=torch.long, device=dev)
                    dur_yl = torch.tensor([len(trains[c]["y"][i]) for i in dur_ix], dtype=torch.long, device=dev)
                    dur_out = llm.predict_duration(dur_tids, dur_tm, dur_lg)
                    l_dur = llm.duration_field.compute_loss(dur_out, dur_yl, dur_tm)
                else:
                    l_dur = l_x1.new_zeros(())

                total = (l_x1 + 0.35 * l_vel + 0.12 * l_sal + 0.06 * l_lstd) / accum + (float(args.fk_weight) * l_fk if acc_i == 0 else 0.0) + (0.20 * l_dur if acc_i == 0 else 0.0)

            total.backward()
            tx1 += float(l_x1.item()) / accum
            if acc_i == 0:
                tfk = float(l_fk.item())
                tdur = float(l_dur.item())

        torch.nn.utils.clip_grad_norm_(qwen_p + head_p, 1.0)
        opt.step()

        with torch.no_grad():
            ema_d = min(0.995, float(step + 1) / float(step + 20))
            for n, p in llm.named_parameters():
                if n in ema_shadow:
                    ema_shadow[n].mul_(ema_d).add_(p.detach().float(), alpha=1.0 - ema_d)

        if (step + 1) % 500 == 0 and (step + 1) % int(args.interval) != 0:
            print(f"s2 step={step+1:5d} x1={tx1:.4f} fk={tfk:.4f} dur={tdur:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

        if (step + 1) % int(args.interval) == 0 or step + 1 == int(args.steps):
            vr = _eval_val_multi()
            if vr["macro"] < best_val:
                best_val = vr["macro"]
                best_step = step + 1
                bk = _swap_ema(True)
                atomic_save(
                    {
                        "llm": llm.save_state_dict(bf16_backbone=True),
                        "llm_cfg": llm.config_dict(),
                        "step": best_step,
                        "val_score": best_val,
                        "val_per_corpus": vr,
                        "uniform_only": bool(args.uniform_only),
                    },
                    args.out_dir / f"{args.out_name}.pt",
                )
                _swap_ema(False, bk)
            if step + 1 == int(args.steps):
                bk = _swap_ema(True)
                atomic_save(
                    {
                        "llm": llm.save_state_dict(bf16_backbone=True),
                        "llm_cfg": llm.config_dict(),
                        "step": step + 1,
                        "val_score": vr["macro"],
                        "val_per_corpus": vr,
                        "uniform_only": bool(args.uniform_only),
                    },
                    args.out_dir / f"{args.out_name}_last.pt",
                )
                _swap_ema(False, bk)
            print(
                f"s2 step={step+1:5d} x1={tx1:.4f} fk={tfk:.4f} dur={tdur:.4f} "
                f"| val({_fmt_vr(vr)}, macro={vr['macro']:.3f}) "
                f"best={best_val:.3f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Stage 3: Continuous Anchor-GET (CA-GET) Encoder Co-Evolution
# ---------------------------------------------------------------------------


def cmd_run_caget(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck_llm = torch.load(args.llm_ckpt, map_location="cpu", weights_only=True)
    fk = KinemaSMPLX().to(dev).eval()

    codec = KinemaCheremeCodec(**uc["codec_cfg"]).to(dev)
    codec.load_state_dict(uc["codec"], strict=True)
    # CRITICAL: strictly freeze decoder (zero shortcut!), unfreeze ONLY encoder E_phi!
    codec.set_decoder_trainable(False)
    codec.set_encoder_trainable(True)
    ref_enc = copy.deepcopy(codec).eval()
    ref_enc.requires_grad_(False)

    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(uc["standardizer"], strict=True)

    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
    llm = CheremeAnchorFlowLLM(DEFAULT_QWEN_PATH, **ck_llm["llm_cfg"]).to(dev).eval()
    llm.load_saved_state_dict(ck_llm["llm"])
    llm.requires_grad_(False)  # Strictly frozen LLM with input gradients active!
    if hasattr(llm.qwen, "gradient_checkpointing_enable"):
        llm.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    names = ("phoenix", "csl", "how2sign")
    tr_sets = {c: _preload_split(c, "train") for c in names}
    counts = np.array([len(tr_sets[c]["poses"]) for c in names], dtype=np.float64)
    probs = (counts ** 0.65) / (counts ** 0.65).sum()

    enc_params = codec.encoder_parameters()
    opt = torch.optim.AdamW(enc_params, lr=float(args.lr), betas=(0.9, 0.95), weight_decay=0.01, fused=(dev.type == "cuda"))
    rng = np.random.default_rng(int(args.seed))
    t0 = time.monotonic()

    print(f"Running Continuous Anchor-GET (CA-GET) on E_phi ({sum(p.numel() for p in enc_params)/1e6:.2f}M params) for {args.steps} steps...", flush=True)
    for step in range(int(args.steps)):
        codec.train()
        opt.param_groups[0]["lr"] = float(args.lr) * cosine_warmup(step, 150, int(args.steps), 0.10)
        c = names[int(rng.choice(len(names), p=probs))]
        ix = _sample_bucket_indices(tr_sets[c]["lens"], int(args.batch), rng)
        x, fm, texts, lg = _collate_raw(tr_sets[c], ix, dev, multiple=codec.stride)
        tids, tmask = tok.encode_batch(texts, device=dev)

        with torch.no_grad():
            z_ref, _, _ = ref_enc.encode(x, fm, fk)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lo = continuous_anchor_get_loss(
                codec, scale, llm, fk, x, fm, tids, tmask, lg, z_ref,
                get_weight=float(args.get_weight), drift_weight=float(args.drift_weight),
            )
        lo["total"].backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
        opt.step()

        if (step + 1) % 200 == 0 or step + 1 == int(args.steps):
            print(
                f"ca-get step={step+1:4d} rec={lo['rec'].item():.4f} get_3d={lo['get_3d'].item():.4f} drift={lo['drift'].item():.4f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    codec.eval()
    # Re-fit standardizer on updated E_phi latents
    s1 = torch.zeros(codec.latent_dim, dtype=torch.float64, device=dev)
    s2 = torch.zeros(codec.latent_dim, dtype=torch.float64, device=dev)
    n_tok = 0
    with torch.no_grad():
        for c in names:
            d = tr_sets[c]
            for st in range(0, len(d["poses"]), 64):
                ix = list(range(st, min(len(d["poses"]), st + 64)))
                x, fm, _, _ = _collate_raw(d, ix, dev, multiple=codec.stride)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    z, tm, _ = codec.encode(x, fm, fk)
                zv = z[tm].double()
                s1 += zv.sum(dim=0)
                s2 += zv.square().sum(dim=0)
                n_tok += len(zv)
    mu = (s1 / max(n_tok, 1)).float()
    sd = ((s2 / max(n_tok, 1) - mu.double().square()).clamp_min(1e-6).sqrt()).float()
    scale.mean.copy_(mu)
    scale.scale.copy_(sd.clamp_min(scale.std_floor))

    out_pt = args.out_dir / "chereme_codec_caget.pt"
    atomic_save(
        {
            "codec": {k: v.detach().cpu().clone() for k, v in codec.state_dict().items()},
            "codec_cfg": codec.config_dict(),
            "standardizer": scale.state_dict(),
            "n_tokens": int(n_tok),
            "caget_steps": int(args.steps),
        },
        out_pt,
    )
    print(f"Saved CA-GET co-evolved codec -> {out_pt}", flush=True)


# ---------------------------------------------------------------------------
# Train-Only Fine-Grained Contrastive Sign Reader (ZERO SiCLIP Leakage!)
# ---------------------------------------------------------------------------


def cmd_train_reader(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tr = torch.load(args.cache_dir / args.corpus / "train.pt", map_location="cpu", weights_only=True)
    n_tot = len(tr["y"])
    # Strict train-only 92/8 split for reader model selection (NEVER touches official val/test!)
    rng = np.random.default_rng(int(args.seed) + 77)
    perm = rng.permutation(n_tot)
    n_ho = min(512, max(128, int(0.08 * n_tot)))
    ho_idx = perm[:n_ho].tolist()
    fit_idx = perm[n_ho:].tolist()

    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
    # Use strictly frozen pretrained Qwen3 text encoder (no motion weights, no SiCLIP!)
    from transformers import Qwen3Model
    qwen_txt = Qwen3Model.from_pretrained(DEFAULT_QWEN_PATH, local_files_only=True, dtype=torch.bfloat16).to(dev).eval()
    qwen_txt.requires_grad_(False)

    reader = TrainOnlyContrastiveSignReader(
        text_dim=int(qwen_txt.config.hidden_size),
        feat3d_dim=118,
        width=int(args.width),
        layers=int(args.layers),
        heads=int(args.heads),
    ).to(dev)
    opt = torch.optim.AdamW(reader.parameters(), lr=float(args.lr), betas=(0.9, 0.95), weight_decay=0.02, fused=(dev.type == "cuda"))

    def _encode_qwen_txt(tids: Tensor, tm: Tensor) -> Tensor:
        with torch.no_grad():
            return qwen_txt(input_ids=tids, attention_mask=tm.long(), use_cache=False).last_hidden_state.float()

    @torch.no_grad()
    def _eval_ho() -> float:
        reader.eval()
        r1s = []
        for st in range(0, len(ho_idx), 45):
            ix = ho_idx[st : st + 45]
            if len(ix) < 16:
                continue
            _, s3, _, s2m, tids, tm, _, _, texts = _collate_cache(tr, ix, tok, dev)
            ht = _encode_qwen_txt(tids, tm)
            f3 = extract_reader_3d_features(unpack_chereme_state(s3))
            lo = reader.contrastive_loss(reader.encode_text(ht, tm), tm, reader.encode_motion(f3, s2m), s2m, _text_hash_tensor(texts, dev))
            r1s.append(float(lo["r1"].item()))
        return float(np.mean(r1s))

    best_r1 = -1.0
    t0 = time.monotonic()
    for step in range(int(args.steps)):
        reader.train()
        opt.param_groups[0]["lr"] = float(args.lr) * cosine_warmup(step, 200, int(args.steps), 0.05)
        ix = [fit_idx[j] for j in rng.integers(len(fit_idx), size=int(args.batch))]
        _, s3, _, s2m, tids, tm, _, _, texts = _collate_cache(tr, ix, tok, dev)
        ht = _encode_qwen_txt(tids, tm)
        f3 = extract_reader_3d_features(unpack_chereme_state(s3))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lo = reader.contrastive_loss(reader.encode_text(ht, tm), tm, reader.encode_motion(f3, s2m), s2m, _text_hash_tensor(texts, dev))
        lo["loss"].backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        opt.step()

        if (step + 1) % 300 == 0 or step + 1 == int(args.steps):
            ho_r1 = _eval_ho()
            if ho_r1 > best_r1:
                best_r1 = ho_r1
                atomic_save(
                    {
                        "reader": reader.state_dict(),
                        "ho_r1": best_r1,
                        "corpus": args.corpus,
                        "width": int(args.width),
                        "layers": int(args.layers),
                        "heads": int(args.heads),
                    },
                    args.out_dir / f"reader_{args.corpus}.pt",
                )
            print(f"reader[{args.corpus}] step={step+1:4d} loss={lo['loss'].item():.4f} tr_r1={lo['r1'].item()*100:.1f}% | ho_r1={ho_r1*100:.1f}% best={best_r1*100:.1f}% ({time.monotonic()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: Per-Corpus E2E 6-Step Staggered 3D Chereme-Binding + Energy-Score + Semantic Rollout
# ---------------------------------------------------------------------------


def cmd_train_stage4(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(args.seed), True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train = torch.load(args.cache_dir / args.corpus / "train.pt", map_location="cpu", weights_only=True)
    val = torch.load(args.cache_dir / args.corpus / "val.pt", map_location="cpu", weights_only=True)
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)

    fk = KinemaSMPLX().to(dev).eval()
    codec = KinemaCheremeCodec(**uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(ck0["codec"] if "codec" in ck0 else uc["codec"], strict=True)
    codec.requires_grad_(False)
    if args.co_adapt_decoder:
        codec.set_encoder_trainable(False)
        codec.set_decoder_trainable(True)
        print(
            f"Stage-4 Continuous End-to-End Decoder Co-Adaptation (E2E-Dec) enabled: "
            f"{sum(p.numel() for p in codec.decoder_parameters())/1e6:.2f}M decoder params, "
            f"dec_lr={args.dec_lr}, rec_w={args.dec_rec_weight}",
            flush=True,
        )
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(uc["standardizer"], strict=True)
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)

    llm_cfg = dict(ck0["llm_cfg"])
    llm = CheremeAnchorFlowLLM(DEFAULT_QWEN_PATH, **llm_cfg).to(dev)
    llm.load_saved_state_dict(ck0["llm"])
    if args.unlock_full and llm.train_mode == "lora":
        n_m = llm.unlock_full_transformer()
        print(f"Stage-4 Progressive Unlocking: merged {n_m} LoRA layers into full 440M FP32 Qwen3!", flush=True)
    if args.enable_proprio:
        llm.enable_proprio_feedback()
        print("Stage-4 Closed-Loop 3D Proprioceptive Chereme Feedback (CL-PCF) enabled (zero-init identity)!", flush=True)
    if args.enable_lpa:
        llm.enable_lexical_phase()
        print("Stage-4 Duration-Aligned Lexical Phase Anchoring (LPA) enabled (zero-init identity)!", flush=True)
    if args.grad_ckpt and hasattr(llm.qwen, "gradient_checkpointing_enable"):
        llm.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    prop_fn = make_proprio_feedback_fn(codec, scale, fk) if llm.use_proprio_feedback else None

    # Optional Train-Only Contrastive Sign Reader (zero SiCLIP leakage!)
    reader = None
    qwen_txt_ref = None
    if args.reader_pt is not None and Path(args.reader_pt).is_file() and float(args.sem_weight) > 0.0:
        rck = torch.load(args.reader_pt, map_location="cpu", weights_only=True)
        reader = TrainOnlyContrastiveSignReader(
            text_dim=llm.dim,
            feat3d_dim=118,
            width=int(rck.get("width", 384)),
            layers=int(rck.get("layers", 3)),
            heads=int(rck.get("heads", 6)),
        ).to(dev).eval()
        reader.load_state_dict(rck["reader"], strict=True)
        reader.requires_grad_(False)
        from transformers import Qwen3Model
        qwen_txt_ref = Qwen3Model.from_pretrained(DEFAULT_QWEN_PATH, local_files_only=True, dtype=torch.bfloat16).to(dev).eval()
        qwen_txt_ref.requires_grad_(False)
        print(f"Loaded Train-Only Contrastive Sign Reader ({args.reader_pt}, ho_r1={rck.get('ho_r1', 0)*100:.1f}%) sem_w={args.sem_weight}", flush=True)

    ema_shadow = {n: p.detach().float().clone() for n, p in llm.named_parameters() if p.requires_grad}
    dec_ema_shadow = (
        {n: p.detach().float().clone() for n, p in codec.named_parameters() if p.requires_grad}
        if args.co_adapt_decoder
        else {}
    )
    l2sp_ref = (
        {n: p.detach().to(torch.bfloat16).clone() for n, p in llm.named_parameters() if p.requires_grad and n.startswith("qwen.")}
        if float(args.l2sp_weight) > 0.0
        else {}
    )
    if l2sp_ref:
        print(f"Stage-4 L2-SP Multilingual Anchor active (weight={args.l2sp_weight}, tensors={len(l2sp_ref)})", flush=True)
    qwen_p = [p for n, p in llm.named_parameters() if p.requires_grad and n.startswith("qwen.")]
    head_p = [p for n, p in llm.named_parameters() if p.requires_grad and not n.startswith("qwen.")]
    dec_p = [p for p in codec.parameters() if p.requires_grad] if args.co_adapt_decoder else []
    param_groups = [
        {"params": qwen_p, "lr": float(args.qwen_lr), "weight_decay": float(args.weight_decay)},
        {"params": head_p, "lr": float(args.head_lr), "weight_decay": float(args.weight_decay)},
    ]
    if dec_p:
        param_groups.append({"params": dec_p, "lr": float(args.dec_lr), "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(dev.type == "cuda"))

    lens = np.asarray([len(v) for v in train["y"]])
    rng = np.random.default_rng(int(args.seed))
    val_sub = np.linspace(0, len(val["y"]) - 1, min(192, len(val["y"])), dtype=int).tolist()
    d_b, d_w, d_l, d_r = codec.latent_dims
    part_w = torch.tensor([1.0] * d_b + [1.50] * d_w + [1.35] * d_l + [1.35] * d_r, device=dev)
    part_w = part_w / part_w.mean()
    uniform = bool(args.uniform_only or ck0.get("uniform_only", False))

    ses = None  # CAF-SES: optional sign-level supervision, training only
    if args.ses_arm:
        from .ses.loss import SignLoss

        ses = SignLoss(
            args.ses_arm, train, torch.load(args.ses_windows, map_location="cpu", weights_only=False), dev,
            ratio=float(args.ses_ratio), reader=args.ses_reader, seed=int(args.seed), balance=float(args.ses_balance),
        )

    def _decode_s2(y_gen: Tensor, pm: Tensor, s2m: Tensor) -> dict[str, Tensor]:
        dec = codec.decode(scale.inverse(y_gen, pm), pm, fk)
        pr_r = dec.rot41.float()[:, 0::2]
        pr_e = dec.expr.float()[:, 0::2]
        bsz, sl = pr_r.shape[:2]
        j76, lh21, rh21 = fk.forward_from_rotmats(pr_r.reshape(-1, 41, 3, 3), pr_e.reshape(-1, 10), chunk=2048)
        st = extract_chereme_state(
            j76.view(bsz, sl, 76, 3), lh21.view(bsz, sl, 21, 3), rh21.view(bsz, sl, 21, 3),
            face_norm=dec.pose_133.float()[:, 0::2, 120:133], frame_mask=s2m,
        )
        st["activity"] = torch.sigmoid(dec.act_logits.float()[:, 0::2])
        st["act_logits"] = dec.act_logits.float()[:, 0::2]
        return st

    def _swap_ema(apply: bool, backup: tuple[dict[str, Tensor], dict[str, Tensor]] | None = None):
        if apply:
            bk_l, bk_d = {}, {}
            with torch.no_grad():
                for n, p in llm.named_parameters():
                    if n in ema_shadow:
                        bk_l[n] = p.detach().clone()
                        p.copy_(ema_shadow[n].to(p.dtype))
                for n, p in codec.named_parameters():
                    if n in dec_ema_shadow:
                        bk_d[n] = p.detach().clone()
                        p.copy_(dec_ema_shadow[n].to(p.dtype))
            return (bk_l, bk_d)
        assert backup is not None
        bk_l, bk_d = backup
        with torch.no_grad():
            for n, p in llm.named_parameters():
                if n in bk_l:
                    p.copy_(bk_l[n])
            for n, p in codec.named_parameters():
                if n in bk_d:
                    p.copy_(bk_d[n])
        return ({}, {})

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float, float]:
        bk = _swap_ema(True)
        llm.eval()
        codec.eval()
        vdtw = vdyn = vamp_w = vamp_hw = 0.0
        for st in range(0, len(val_sub), 12):
            ix = val_sub[st : st + 12]
            y, s3, pm, s2m, tids, tm, lg, _, _ = _collate_cache(val, ix, tok, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                dur_v = llm.predict_duration(tids, tm, lg) if llm.use_lexical_phase else None
                td_v = dur_v["tok_dur"] if dur_v is not None else None
                ht_v = dur_v["h_text"] if dur_v is not None else None
                y_gen = llm.sample(
                    tids, tm, lg, pm,
                    steps=int(args.rollout_steps), cfg_scale=1.0, seed=st, uniform=uniform,
                    proprio_fn=prop_fn, tok_dur=td_v, h_text=ht_v,
                )
            pst = _decode_s2(y_gen, pm, s2m)
            gst = unpack_chereme_state(s3)
            dtw_o = chereme_bound_soft_dtw_divergence(
                pst, gst, s2m,
                gamma=float(args.soft_dtw_gamma), band=18, hold_boost=float(args.hold_boost),
                exact_dtw_weight=float(args.exact_dtw_weight),
            )
            env_o = full_orientation_envelope_loss(pst, gst, s2m)
            vdtw += float(dtw_o["soft_dtw"].item()) * len(ix)
            vdyn += float(dtw_o["dynamics"].item()) * len(ix)
            vamp_w += float(env_o["amp_wrist"].item()) * len(ix)
            vamp_hw += float(env_o["amp_hand_world"].item()) * len(ix)
        n = len(val_sub)
        _swap_ema(False, bk)
        return vdtw / n, vdyn / n, vamp_w / n, vamp_hw / n

    b_dtw, b_dyn, b_aw, b_ahw = _eval_val()
    best_val = b_dtw + 0.25 * b_dyn
    best_step = 0
    print(f"s4[{args.corpus}] step=   0 (init) | val_dtw={b_dtw:.4f} dyn={b_dyn:.4f} amp_w={b_aw:.3f} amp_hw={b_ahw:.3f} best={best_val:.4f}@0", flush=True)

    t0 = time.monotonic()
    accum = max(1, int(args.grad_accum))

    for step in range(int(args.steps)):
        llm.train()
        if args.co_adapt_decoder:
            codec.train()
        fac = cosine_warmup(step, 150, int(args.steps), 0.10)
        opt.param_groups[0]["lr"] = float(args.qwen_lr) * fac
        opt.param_groups[1]["lr"] = float(args.head_lr) * fac
        if dec_p:
            opt.param_groups[2]["lr"] = float(args.dec_lr) * fac
        opt.zero_grad(set_to_none=True)

        tdtw = trep = tenv = tsem = tfl = 0.0
        for _ in range(accum):
            ix = _sample_bucket_indices(lens, int(args.batch), rng)
            y, s3, pm, s2m, tids, tm, lg, yl, texts = _collate_cache(
                train, ix, tok, dev, speed_aug=float(args.speed_aug), rng=rng,
            )
            bsz, m_len, dim = y.shape
            pmf = pm.float()
            gst = unpack_chereme_state(s3)
            if int(args.ckpt_above) > 0:  # checkpoint only the batches that would not fit
                if m_len + tids.shape[1] > int(args.ckpt_above):
                    llm.qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                else:
                    llm.qwen.gradient_checkpointing_disable()

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                td_tr = None
                ht_tr = None
                if llm.use_lexical_phase:
                    with torch.no_grad():
                        d_tr = llm.predict_duration(tids, tm, lg)
                        td_tr = d_tr["tok_dur"].detach()
                        ht_tr = d_tr["h_text"].detach()
                # 1. M=2 Independent Differentiable 6-Step Staggered Coarse-to-Fine Rollout!
                tids2 = tids.repeat(2, 1)
                tm2 = tm.repeat(2, 1)
                lg2 = lg.repeat(2)
                pm2 = pm.repeat(2, 1)
                s2m2 = s2m.repeat(2, 1)
                td_tr2 = td_tr.repeat(2, 1) if td_tr is not None else None
                ht_tr2 = ht_tr.repeat(2, 1, 1) if ht_tr is not None else None
                y_ab = llm.rollout_differentiable(
                    tids2, tm2, lg2, pm2,
                    steps=int(args.rollout_steps),
                    detach_steps=int(args.detach_steps),
                    uniform=uniform,
                    proprio_fn=prop_fn,
                    tok_dur=td_tr2,
                    h_text=ht_tr2,
                )
                st_ab = _decode_s2(y_ab, pm2, s2m2)
                gst2 = {k: v.repeat(2, *([1] * (v.ndim - 1))) for k, v in gst.items()}

                dtw_o = chereme_bound_soft_dtw_divergence(
                    st_ab, gst2, s2m2,
                    gamma=float(args.soft_dtw_gamma), band=18, hold_boost=float(args.hold_boost),
                    part_aux_weight=float(args.part_aux_weight),
                    body_aux_share=float(args.body_aux_share),
                    finger_aux_share=float(args.finger_aux_share),
                    body_coupled_boost=float(args.body_coupled_boost),
                    idle_arm_weight=float(args.idle_arm_weight),
                    exact_dtw_weight=float(args.exact_dtw_weight),
                    length_scale_ref=float(args.length_scale_ref),
                )
                l_dtw = dtw_o["soft_dtw"] + 0.25 * dtw_o["dynamics"]

                st_a = {k: v[:bsz] for k, v in st_ab.items()}
                st_b = {k: v[bsz:] for k, v in st_ab.items()}
                l_rep = full_orientation_energy_score_loss(st_a, st_b, gst, s2m, beta=float(args.es_beta))["loss"] if float(args.es_beta) > 0.0 else l_dtw.new_zeros(())
                l_env = full_orientation_envelope_loss(st_ab, gst2, s2m2, under_weight=float(args.env_under_weight))["total"] if float(args.env_weight) > 0.0 else l_dtw.new_zeros(())

                # 2. Train-Only Fine-Grained Contrastive Semantic Loss (zero SiCLIP leakage!)
                l_sem = l_dtw.new_zeros(())
                if reader is not None and qwen_txt_ref is not None and bsz >= 4:
                    with torch.no_grad():
                        ht_ref = qwen_txt_ref(input_ids=tids, attention_mask=tm.long(), use_cache=False).last_hidden_state.float()
                        t_emb = reader.encode_text(ht_ref, tm)
                    f3_a = extract_reader_3d_features(st_a)
                    m_emb_a = reader.encode_motion(f3_a, s2m)
                    l_sem = reader.contrastive_loss(t_emb, tm, m_emb_a, s2m, _text_hash_tensor(texts, dev))["loss"]

                # Backward rollout losses first so peak VRAM stays low and MoT mot_mask shapes are 100% grad-ckpt safe!
                loss_roll = l_dtw + l_rep + float(args.env_weight) * l_env + float(args.sem_weight) * l_sem
                if ses is not None:
                    loss_roll = loss_roll + ses(st_ab, gst2, s2m2, ix, y_ab, l_dtw)
            (loss_roll / accum).backward()

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                # 3. Staggered Flow + CFG Anchor (preserves Smooth-GP field & CFG capability!)
                is_v = llm.pred_type == "v"
                l_sal = y.new_zeros(())
                sal_gt = None
                if llm.use_adaptive_anchors:
                    sal_gt = compute_smcc_anchor_salience(gst, s2m, pool_stride=2)[:, :m_len]
                    sal_out = llm.predict_anchor_salience(tids, tm, pm, tok_dur=td_tr, h_text=ht_tr)
                    l_sal = salience_pgl_loss(sal_out["logits"], sal_gt, pm)
                    t_mat = sample_salience_training_times(sal_gt, uniform_only=uniform)
                else:
                    t_mat = sample_staggered_training_times(bsz, m_len, dev, uniform_only=uniform, logit_normal=is_v)
                eps = sample_smooth_gp_noise((bsz, m_len, dim), device=dev, ell=llm.gp_ell)
                y_t = ((1.0 - t_mat[:, :, None]) * eps + t_mat[:, :, None] * y) * pmf[:, :, None]
                drop_m = torch.rand((bsz,), device=dev) < float(args.uncond_drop)
                out_fl = llm.forward_flow(tids, tm, lg, y_t, t_mat, pm, drop_text_mask=drop_m, tok_dur=td_tr, sal_prob=sal_gt, h_text=ht_tr)
                if is_v:
                    l_flow = (((out_fl["v_hat"] - (y - eps)).square() * part_w[None, None, :]).mean(dim=-1) * pmf).sum() / pmf.sum().clamp_min(1.0)
                else:
                    x1_h = out_fl["x1_hat"]
                    need_w = ((0.70 + 0.60 * t_mat) if llm.use_adaptive_anchors else (1.0 - 0.5 * t_mat)) * pmf
                    l_flow = (((x1_h - y).square() * part_w[None, None, :]).mean(dim=-1) * need_w).sum() / need_w.sum().clamp_min(1.0)

                # 4. Calibrated Duration Anchor on an UNBUCKETED random batch (every 2 steps -> prevents duration memorization!)
                if step % 2 == 0:
                    dur_ix = rng.integers(len(lens), size=min(32, len(lens))).tolist()
                    dur_texts = [train["texts"][i] for i in dur_ix]
                    dur_tids, dur_tm = tok.encode_batch(dur_texts, device=dev)
                    dur_lg = torch.tensor([train["lang"][i] for i in dur_ix], dtype=torch.long, device=dev)
                    dur_yl = torch.tensor([len(train["y"][i]) for i in dur_ix], dtype=torch.long, device=dev)
                    l_dur = llm.duration_field.compute_loss(llm.predict_duration(dur_tids, dur_tm, dur_lg), dur_yl, dur_tm)
                else:
                    l_dur = l_flow.new_zeros(())

                # 5. Clean-GT 3D Decoder Anchor (keeps co-adapted decoder strictly on the physical SMPL-X manifold!)
                l_dec_rec = l_flow.new_zeros(())
                if args.co_adapt_decoder and float(args.dec_rec_weight) > 0.0:
                    pst_clean = _decode_s2(y, pm, s2m)
                    s2f = s2m.float()
                    den = s2f.sum(dim=1).clamp_min(1.0)

                    def _e3c(a: Tensor, g: Tensor, sc: float) -> Tensor:
                        d = ((a - g).square().sum(dim=-1) + 1e-10).sqrt().mean(dim=-1) / sc
                        return ((d * s2f).sum(dim=1) / den).mean()

                    dp_c = ((pst_clean["palm_rot"] - gst["palm_rot"]).square().sum(dim=(-1, -2)) + 1e-8).sqrt().mean(dim=-1) / 0.50
                    l_dec_rec = (
                        0.30 * _e3c(pst_clean["body"], gst["body"], 0.12)
                        + 0.22 * _e3c(pst_clean["landmarks"], gst["landmarks"], 0.12)
                        + 0.22 * ((dp_c * s2f).sum(dim=1) / den).mean()
                        + 0.26 * 0.5 * (_e3c(pst_clean["lhand_c"], gst["lhand_c"], 0.035) + _e3c(pst_clean["rhand_c"], gst["rhand_c"], 0.035))
                    )

                loss_aux = float(args.flow_weight) * l_flow + 0.25 * l_dur + 0.10 * l_sal + float(args.dec_rec_weight) * l_dec_rec

            (loss_aux / accum).backward()
            tdtw += float(l_dtw.item()) / accum
            trep += float(l_rep.item()) / accum
            tenv += float(l_env.item()) / accum
            tsem += float(l_sem.item()) / accum
            tfl += float(l_flow.item()) / accum

        torch.nn.utils.clip_grad_norm_(qwen_p + head_p + dec_p, 1.0)
        opt.step()
        if ses is not None:
            ses.step()

        with torch.no_grad():
            if l2sp_ref:
                alpha_sp = float(opt.param_groups[0]["lr"]) * float(args.l2sp_weight)
                for n, p in llm.named_parameters():
                    if n in l2sp_ref:
                        p.add_(l2sp_ref[n].float() - p, alpha=alpha_sp)
            ema_d = min(0.995, float(step + 1) / float(step + 20))
            for n, p in llm.named_parameters():
                if n in ema_shadow:
                    ema_shadow[n].mul_(ema_d).add_(p.detach().float(), alpha=1.0 - ema_d)
            for n, p in codec.named_parameters():
                if n in dec_ema_shadow:
                    dec_ema_shadow[n].mul_(ema_d).add_(p.detach().float(), alpha=1.0 - ema_d)

        if (step + 1) % 100 == 0 and (step + 1) % int(args.interval) != 0:
            print(f"s4[{args.corpus}] step={step+1:4d} dtw={tdtw:.4f} rep={trep:.4f} env={tenv:.4f} sem={tsem:.4f} fl={tfl:.4f} ({time.monotonic()-t0:.1f}s)" + (f" ses={ses.log}" if ses is not None else ""), flush=True)

        if (step + 1) % int(args.interval) == 0 or step + 1 == int(args.steps):
            vdtw, vdyn, vaw, vahw = _eval_val()
            vscore = vdtw + 0.25 * vdyn
            snap = args.save_every > 0 and (step + 1) % args.save_every == 0 and step + 1 < int(args.steps)
            if snap or ((step + 1 == int(args.steps)) if args.save_last else (vscore < best_val)):
                best_val = vscore
                best_step = step + 1
                bk = _swap_ema(True)
                save_payload = {
                    "llm": llm.save_state_dict(bf16_backbone=True),
                    "llm_cfg": llm.config_dict(),
                    "step": best_step,
                    "val_score": best_val,
                    "corpus": args.corpus,
                    "uniform_only": uniform,
                    "rollout_steps": int(args.rollout_steps),
                }
                if args.co_adapt_decoder:
                    save_payload["codec"] = {k: v.detach().cpu().clone() for k, v in codec.state_dict().items()}
                    save_payload["codec_cfg"] = codec.config_dict()
                atomic_save(save_payload, args.out_dir / f"{args.out_name}{f'_{step + 1}' if snap else ''}.pt")
                _swap_ema(False, bk)
            print(
                f"s4[{args.corpus}] step={step+1:4d} dtw={tdtw:.4f} rep={trep:.4f} env={tenv:.4f} sem={tsem:.4f} "
                f"| val_dtw={vdtw:.4f} dyn={vdyn:.4f} amp_w={vaw:.3f} amp_hw={vahw:.3f} best={best_val:.4f}@{best_step} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Full 4-Pillar Validation Evaluation & Standalone Bundle Packing
# ---------------------------------------------------------------------------


@torch.no_grad()
def cmd_eval_val(args: argparse.Namespace) -> None:
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    yaml_p, lang_id = CORPORA[args.corpus]
    cfg = yaml.safe_load(Path(yaml_p).read_text())
    sp_val = load_sign_smplx_split(cfg, "val")
    ids = [x["name"] for x in sp_val.inputs]
    texts = [x["text"] for x in sp_val.inputs]
    targets = [np.asarray(sp_val.targets[i], dtype=np.float32) for i in range(len(ids))]

    fk = KinemaSMPLX().to(dev).eval()
    codec = KinemaCheremeCodec(**uc["codec_cfg"]).to(dev).eval()
    codec.load_state_dict(ck["codec"] if "codec" in ck else uc["codec"], strict=True)
    scale = LatentStandardizer(dim=codec.latent_dim).to(dev).eval()
    scale.load_state_dict(uc["standardizer"], strict=True)
    tok = Qwen3TokenizerAdapter(DEFAULT_QWEN_PATH, max_length=128)
    llm = CheremeAnchorFlowLLM(DEFAULT_QWEN_PATH, **ck["llm_cfg"]).to(dev).eval()
    llm.load_saved_state_dict(ck["llm"])
    uniform = bool(args.uniform_only or ck.get("uniform_only", False))

    def _run_draw(draw_idx: int) -> list[np.ndarray]:
        preds = []
        for st in range(0, len(ids), 32):
            ix = list(range(st, min(len(ids), st + 32)))
            tids, tmask = tok.encode_batch([texts[i] for i in ix], device=dev)
            lg = torch.full((len(ix),), lang_id, dtype=torch.long, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                dur_out = llm.predict_duration(tids, tmask, lg)
                units = torch.round(dur_out["total_units"]).long().clamp(10, 100)
                pmask = torch.arange(int(units.max().item()), device=dev)[None] < units[:, None]
                noises = []
                for idx_i, u_i in zip(ix, units.tolist(), strict=True):
                    g = torch.Generator(device=dev).manual_seed(stable_seed(f"{args.corpus}:{ids[idx_i]}", 0, draw_idx))
                    noises.append(sample_smooth_gp_noise((1, u_i, llm.latent_dim), device=dev, ell=llm.gp_ell, generator=g)[0])
                noise = pad_sequence(noises, batch_first=True).to(dev)
                prop_fn = make_proprio_feedback_fn(codec, scale, fk) if llm.use_proprio_feedback else None
                y_gen = llm.sample(
                    tids, tmask, lg, pmask,
                    steps=int(args.steps_ode), cfg_scale=float(args.cfg_scale),
                    noise=noise, uniform=uniform, proprio_fn=prop_fn,
                    tok_dur=dur_out["tok_dur"], h_text=dur_out["h_text"],
                )
                dec = codec.decode(scale.inverse(y_gen, pmask), pmask, fk)
            p_np = dec.pose_133.float().cpu().numpy()
            for row, u_i in zip(p_np, units.tolist(), strict=True):
                preds.append(row[: u_i * codec.stride].copy())
        return preds

    preds = _run_draw(0)
    preds_d2 = _run_draw(1)
    scores = evaluate_val_predictions(
        args.corpus, ids, preds, targets, fk, args.out_dir, args.tag,
        preds_draw2=preds_d2, run_siclip=not args.skip_siclip,
    )
    out_json = args.out_dir / f"{args.tag}_val_metrics.json"
    out_json.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"[{args.tag}] " + json.dumps(scores, indent=2), flush=True)


def cmd_pack_bundle(args: argparse.Namespace) -> None:
    uc = torch.load(args.codec_pt, map_location="cpu", weights_only=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    atomic_save(
        {
            "codec": ck["codec"] if "codec" in ck else uc["codec"],
            "codec_cfg": ck.get("codec_cfg", uc["codec_cfg"]),
            "standardizer": uc["standardizer"],
            "llm": ck["llm"],
            "llm_cfg": ck["llm_cfg"],
            "ode_steps": int(args.steps_ode),
            "cfg_scale": float(args.cfg_scale),
            "cfg_interval": (0.10, 0.90),
            "uniform": bool(ck.get("uniform_only", False)),
            "qwen_path": DEFAULT_QWEN_PATH,
        },
        args.out_pt,
    )
    print(f"Packed standalone CAF-Sign bundle -> {args.out_pt}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("train-codec")
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--steps", type=int, default=22000)
    p1.add_argument("--batch", type=int, default=64)
    p1.add_argument("--lr", type=float, default=3e-4)
    p1.add_argument("--interval", type=int, default=2000)
    p1.add_argument("--stride", type=int, default=4)
    p1.add_argument("--d-part", type=int, default=32)
    p1.add_argument("--enc-width", type=int, default=256)
    p1.add_argument("--dec-width", type=int, default=512)
    p1.add_argument("--heads", type=int, default=8)
    p1.add_argument("--dec-blocks", type=int, default=4)
    p1.add_argument("--dropout", type=float, default=0.10)
    p1.add_argument("--arm-chain-v2", action="store_true")
    p1.add_argument("--seed", type=int, default=0)

    pc = sub.add_parser("cache-data")
    pc.add_argument("--codec-pt", type=Path, required=True)
    pc.add_argument("--cache-dir", type=Path, required=True)
    pc.add_argument("--corpora", default="phoenix,csl,how2sign")

    p2 = sub.add_parser("train-stage2-multi")
    p2.add_argument("--cache-dir", type=Path, required=True)
    p2.add_argument("--codec-pt", type=Path, required=True)
    p2.add_argument("--out-dir", type=Path, required=True)
    p2.add_argument("--out-name", default="caf_s2_multi")
    p2.add_argument("--corpora", default="phoenix,csl,how2sign")
    p2.add_argument("--init-ckpt", type=Path, default=None)
    p2.add_argument("--train-mode", choices=["full_transformer", "lora", "mot_lora", "full_all"], default="full_transformer")
    p2.add_argument("--lora-r", type=int, default=64)
    p2.add_argument("--steps", type=int, default=30000)
    p2.add_argument("--batch", type=int, default=16)
    p2.add_argument("--grad-accum", type=int, default=2)
    p2.add_argument("--interval", type=int, default=2000)
    p2.add_argument("--qwen-lr", type=float, default=1.0e-4)
    p2.add_argument("--head-lr", type=float, default=2.5e-4)
    p2.add_argument("--weight-decay", type=float, default=0.05)
    p2.add_argument("--head-dropout", type=float, default=0.10)
    p2.add_argument("--text-token-drop", type=float, default=0.08)
    p2.add_argument("--uncond-drop", type=float, default=0.12)
    p2.add_argument("--gp-ell", type=float, default=1.15)
    p2.add_argument("--fk-weight", type=float, default=0.45)
    p2.add_argument("--fk-every", type=int, default=2)
    p2.add_argument("--speed-aug", type=float, default=0.0)
    p2.add_argument("--pred-type", choices=["x1", "v"], default="x1")
    p2.add_argument("--lexical-phase", action="store_true")
    p2.add_argument("--smcc-train-weight", type=float, default=0.0)
    p2.add_argument("--adaptive-anchors", action="store_true")
    p2.add_argument("--uniform-only", action="store_true")
    p2.add_argument("--unlock-full", action="store_true")
    p2.add_argument("--grad-ckpt", action="store_true")
    p2.add_argument("--seed", type=int, default=0)

    p3 = sub.add_parser("run-caget")
    p3.add_argument("--codec-pt", type=Path, required=True)
    p3.add_argument("--llm-ckpt", type=Path, required=True)
    p3.add_argument("--out-dir", type=Path, required=True)
    p3.add_argument("--steps", type=int, default=2500)
    p3.add_argument("--batch", type=int, default=16)
    p3.add_argument("--lr", type=float, default=8e-5)
    p3.add_argument("--get-weight", type=float, default=0.35)
    p3.add_argument("--drift-weight", type=float, default=0.12)
    p3.add_argument("--seed", type=int, default=0)

    pr = sub.add_parser("train-reader")
    pr.add_argument("--cache-dir", type=Path, required=True)
    pr.add_argument("--out-dir", type=Path, required=True)
    pr.add_argument("--corpus", choices=list(CORPORA), required=True)
    pr.add_argument("--steps", type=int, default=3000)
    pr.add_argument("--batch", type=int, default=48)
    pr.add_argument("--lr", type=float, default=3e-4)
    pr.add_argument("--width", type=int, default=384)
    pr.add_argument("--layers", type=int, default=3)
    pr.add_argument("--heads", type=int, default=6)
    pr.add_argument("--seed", type=int, default=0)

    p4 = sub.add_parser("train-stage4")
    p4.add_argument("--cache-dir", type=Path, required=True)
    p4.add_argument("--codec-pt", type=Path, required=True)
    p4.add_argument("--init-ckpt", type=Path, required=True)
    p4.add_argument("--out-dir", type=Path, required=True)
    p4.add_argument("--out-name", default="caf_s4")
    p4.add_argument("--corpus", choices=list(CORPORA), required=True)
    p4.add_argument("--reader-pt", type=Path, default=None)
    p4.add_argument("--steps", type=int, default=2500)
    p4.add_argument("--batch", type=int, default=6)
    p4.add_argument("--grad-accum", type=int, default=2)
    p4.add_argument("--interval", type=int, default=250)
    p4.add_argument("--qwen-lr", type=float, default=3.0e-5)
    p4.add_argument("--head-lr", type=float, default=1.0e-4)
    p4.add_argument("--weight-decay", type=float, default=0.04)
    p4.add_argument("--rollout-steps", type=int, default=6)
    p4.add_argument("--detach-steps", type=int, default=2)
    p4.add_argument("--hold-boost", type=float, default=0.45)
    p4.add_argument("--part-aux-weight", type=float, default=0.35)
    p4.add_argument("--body-aux-share", type=float, default=0.55)
    p4.add_argument("--finger-aux-share", type=float, default=0.0)
    p4.add_argument("--body-coupled-boost", type=float, default=1.25)
    p4.add_argument("--idle-arm-weight", type=float, default=0.18)
    p4.add_argument("--exact-dtw-weight", type=float, default=0.0)
    p4.add_argument("--soft-dtw-gamma", type=float, default=0.12)
    p4.add_argument("--length-scale-ref", type=float, default=0.0)
    p4.add_argument("--es-beta", type=float, default=0.18)
    p4.add_argument("--env-weight", type=float, default=0.22)
    p4.add_argument("--env-under-weight", type=float, default=0.35)
    p4.add_argument("--sem-weight", type=float, default=0.08)
    p4.add_argument("--flow-weight", type=float, default=0.30)
    p4.add_argument("--speed-aug", type=float, default=0.0)
    p4.add_argument("--l2sp-weight", type=float, default=0.0)
    p4.add_argument("--uncond-drop", type=float, default=0.12)
    p4.add_argument("--uniform-only", action="store_true")
    p4.add_argument("--unlock-full", action="store_true")
    p4.add_argument("--enable-proprio", action="store_true")
    p4.add_argument("--enable-lpa", action="store_true")
    p4.add_argument("--co-adapt-decoder", action="store_true")
    p4.add_argument("--dec-lr", type=float, default=1.5e-5)
    p4.add_argument("--dec-rec-weight", type=float, default=0.30)
    p4.add_argument("--grad-ckpt", action="store_true")
    p4.add_argument("--seed", type=int, default=0)
    p4.add_argument("--ckpt-above", type=int, default=0, help="checkpoint only batches with more text+motion tokens than this")
    p4.add_argument("--save-last", action="store_true", help="save the final EMA weights, no selection on validation clips")
    p4.add_argument("--save-every", type=int, default=0, help="with --save-last: also keep EMA snapshots every this many steps (a multiple of --interval)")
    p4.add_argument("--ses-arm", default="", help="sign-level loss, see ses/loss.py; empty = off")
    p4.add_argument("--ses-windows", type=Path, default=None)
    p4.add_argument("--ses-reader", type=Path, default=None)
    p4.add_argument("--ses-balance", type=float, default=0.5, help="frequency exponent of the per-sign weight; 0 weighs every use the same")
    p4.add_argument("--ses-ratio", type=float, default=0.15, help="gradient norm of the sign loss over that of the DTW loss")

    pe = sub.add_parser("eval-val")
    pe.add_argument("--codec-pt", type=Path, required=True)
    pe.add_argument("--ckpt", type=Path, required=True)
    pe.add_argument("--out-dir", type=Path, required=True)
    pe.add_argument("--corpus", choices=list(CORPORA), required=True)
    pe.add_argument("--steps-ode", type=int, default=6)
    pe.add_argument("--cfg-scale", type=float, default=1.25)
    pe.add_argument("--uniform-only", action="store_true")
    pe.add_argument("--skip-siclip", action="store_true")
    pe.add_argument("--tag", required=True)

    pb = sub.add_parser("pack-bundle")
    pb.add_argument("--codec-pt", type=Path, required=True)
    pb.add_argument("--ckpt", type=Path, required=True)
    pb.add_argument("--out-pt", type=Path, required=True)
    pb.add_argument("--steps-ode", type=int, default=6)
    pb.add_argument("--cfg-scale", type=float, default=1.25)

    args = ap.parse_args()
    {
        "train-codec": cmd_train_codec,
        "cache-data": cmd_cache_data,
        "train-stage2-multi": cmd_train_stage2,
        "run-caget": cmd_run_caget,
        "train-reader": cmd_train_reader,
        "train-stage4": cmd_train_stage4,
        "eval-val": cmd_eval_val,
        "pack-bundle": cmd_pack_bundle,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
