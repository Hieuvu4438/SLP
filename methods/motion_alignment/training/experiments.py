"""Experiment matrix presets matching docs/proposal11_motion_alignment/06_experiments.md §3."""

from __future__ import annotations

import copy
from typing import Any

PRESET_DESCRIPTIONS: dict[str, str] = {
    "D_direct": "Direct flow matching on 133-D normalized poses (stride 1, no codec)",
    "D_flat": "Flat 133-D autoencoder (96D, stride 2) + flow",
    "A0": "Parted AE (shared hands, 24x4=96D), no teacher guidance (mandatory baseline)",
    "A1": "Parted AE + frozen random-init MaDiS (3 parts)",
    "A2": "Parted AE + MaDiS hands only",
    "A3": "Parted AE + MaDiS 3 parts (body, lhand, rhand)",
    "A4": "Parted AE + MaDiS 3 parts + Uni-Sign coord (proposed full method)",
    "A4_swapped": "Swapped-teacher control (hands <- Uni-Sign 256D, coord <- MaDiS 1536D)",
    "A5": "A4 with MotionBERT replacing MaDiS for body",
    "A6": "Parted AE + Uni-Sign coord only",
    "A6_random": "Parted AE + frozen random-init Uni-Sign coord only",
    "A7_random": "A4 with both MaDiS and Uni-Sign randomly initialized & frozen",
    "A7_shuffle": "A4 with derangement-shuffled real teacher features within (source, bucket, lang)",
    "A7_circular": "A4 with circularly shifted (S/2) real teacher features",
    "T_A0": "A0 + SIGNTOK-inspired sentence & bidirectional word text alignment",
    "T_A4": "A4 + SIGNTOK-inspired sentence & bidirectional word text alignment",
    "V_vae": "Parted VAE (KL beta=1e-4, warmup 5k), no teacher guidance",
    "V_random": "Parted VAE + random-init MaDiS & Uni-Sign",
    "V_A4": "Parted VAE + full A4 teacher guidance",
    "J_teacher": "A4 + SSL masked extra view predicting clean teacher features",
    "J_ema": "A4 + SSL masked extra view predicting EMA student fusion tokens (JEPA)",
    "V2_phase": "Compact flow with explicit phase and multi-scale endpoint loss",
    "V2_repa": "Phase flow with early REPA on MaDiS and Uni-Sign",
    "V2_thmr": "THMR coordination teacher, text alignment and temporal REPA",
    "F0": "Frozen codec + pure linear flow matching",
    "F1_repa": "Frozen codec + FM + REPA alignment at flow block 3 (decay 30%->50%)",
    "F2_repa_e": "REPA-E joint adaptation (FM stopped at encoder, REPA through x_t)",
    "F_decoder_ft": "Auxiliary decoder fine-tuning on flow residuals t in [0.60, 0.95]",
}


def list_presets() -> list[str]:
    return list(PRESET_DESCRIPTIONS.keys())


def apply_experiment_preset(
    base_cfg: dict[str, Any],
    preset: str,
    *,
    budget: str = "full",
) -> dict[str, Any]:
    """Return a deep-copied config with preset overrides and budget scaling applied.

    ``budget`` in {"full", "pilot", "smoke"}:
      - ``full``:  codec 30k, duration 8k, flow 100k (06_experiments.md §1)
      - ``pilot``: codec 12k, duration 8k, flow 20k, flow warmup 1k (06_experiments.md §3)
      - ``smoke``: tiny CPU/GPU end-to-end verification budget
    """
    if preset not in PRESET_DESCRIPTIONS:
        raise ValueError(f"Unknown preset {preset!r}. Available: {list_presets()}")
    cfg = copy.deepcopy(base_cfg)
    m = cfg["method"] if "method" in cfg else cfg
    m["preset"] = preset

    teachers = m["teachers"]
    codec = m["codec"]
    guide = codec["guide"]
    text_align = codec["text_align"]
    ssl_cfg = codec["ssl_extra_view"]
    flow = m["flow"]

    # Reset arm-specific flags to clean A0 base before enabling preset features
    codec["arch"] = "parted"
    codec["kind"] = "ae"
    codec["stride"] = 2
    codec["z_dims"] = [24, 24, 24, 24]
    codec["share_hand_trunk"] = True
    codec["use_coord"] = True
    codec["fusion_cross_part"] = True
    codec["beta_kl"] = 0.0
    teachers["enabled"] = False
    teachers["control"] = "none"
    teachers["body_target"] = "madis"
    teachers["hand_target"] = "madis"
    teachers["coordination_target"] = "unisign"
    guide["enabled"] = False
    guide["active_groups"] = [True, True, True, True]
    text_align["enabled"] = False
    ssl_cfg["enabled"] = False
    flow["repa"]["enabled"] = False
    flow["joint"]["enabled"] = False
    flow["decoder_ft"]["enabled"] = False

    if preset == "D_direct":
        codec["arch"] = "direct"
        codec["stride"] = 1
    elif preset == "D_flat":
        codec["arch"] = "flat"
    elif preset == "A0":
        pass
    elif preset == "A1":
        teachers["enabled"] = True
        teachers["control"] = "random"
        teachers["coordination_target"] = None
        guide["enabled"] = True
        guide["active_groups"] = [True, True, True, False]
    elif preset == "A2":
        teachers["enabled"] = True
        teachers["body_target"] = None
        teachers["coordination_target"] = None
        guide["enabled"] = True
        guide["active_groups"] = [False, True, True, False]
    elif preset == "A3":
        teachers["enabled"] = True
        teachers["coordination_target"] = None
        guide["enabled"] = True
        guide["active_groups"] = [True, True, True, False]
    elif preset == "A4":
        teachers["enabled"] = True
        guide["enabled"] = True
    elif preset == "A4_swapped":
        teachers["enabled"] = True
        teachers["control"] = "swapped"
        guide["enabled"] = True
    elif preset == "A5":
        teachers["enabled"] = True
        teachers["body_target"] = "motionbert"
        guide["enabled"] = True
    elif preset == "A6":
        teachers["enabled"] = True
        teachers["body_target"] = None
        teachers["hand_target"] = None
        guide["enabled"] = True
        guide["active_groups"] = [False, False, False, True]
    elif preset == "A6_random":
        teachers["enabled"] = True
        teachers["body_target"] = None
        teachers["hand_target"] = None
        teachers["control"] = "random"
        guide["enabled"] = True
        guide["active_groups"] = [False, False, False, True]
    elif preset == "A7_random":
        teachers["enabled"] = True
        teachers["control"] = "random"
        guide["enabled"] = True
    elif preset == "A7_shuffle":
        teachers["enabled"] = True
        teachers["control"] = "shuffle"
        guide["enabled"] = True
    elif preset == "A7_circular":
        teachers["enabled"] = True
        teachers["control"] = "circular_shift"
        guide["enabled"] = True
    elif preset == "T_A0":
        text_align["enabled"] = True
    elif preset == "T_A4":
        teachers["enabled"] = True
        guide["enabled"] = True
        text_align["enabled"] = True
    elif preset == "V_vae":
        codec["kind"] = "vae"
        codec["beta_kl"] = float(codec["posterior_variant"]["beta"])
    elif preset == "V_random":
        codec["kind"] = "vae"
        codec["beta_kl"] = float(codec["posterior_variant"]["beta"])
        teachers["enabled"] = True
        teachers["control"] = "random"
        guide["enabled"] = True
    elif preset == "V_A4":
        codec["kind"] = "vae"
        codec["beta_kl"] = float(codec["posterior_variant"]["beta"])
        teachers["enabled"] = True
        guide["enabled"] = True
    elif preset == "J_teacher":
        teachers["enabled"] = True
        guide["enabled"] = True
        ssl_cfg["enabled"] = True
        ssl_cfg["target_mode"] = "teacher"
    elif preset == "J_ema":
        teachers["enabled"] = True
        guide["enabled"] = True
        ssl_cfg["enabled"] = True
        ssl_cfg["target_mode"] = "ema_jepa"
    elif preset in {"V2_phase", "V2_repa", "V2_thmr"}:
        flow.update(width=256, heads=8, blocks=6, dropout=0.08,
                    phase_conditioning=True, trajectory_weight=0.35)
        flow["train"].update(updates=15000, warmup=500, patience=3,
                             batch=48, microbatch=48, eval_every=500)
        if preset != "V2_phase":
            teachers["enabled"] = True
            flow["repa"].update(enabled=True, layer=3, weight=0.05)
        if preset == "V2_thmr":
            teachers["coordination_target"] = "thmr"
            guide.update(enabled=True, coord_align_weight=0.5, weight=0.05)
            text_align.update(enabled=True, contrastive_words=True)
            codec["train"]["microbatch"] = 16
            flow["repa"]["temporal"] = True
    elif preset == "F0":
        pass
    elif preset == "F1_repa":
        teachers["enabled"] = True
        flow["repa"]["enabled"] = True
    elif preset == "F2_repa_e":
        teachers["enabled"] = True
        guide["enabled"] = True
        flow["repa"]["enabled"] = True
        flow["joint"]["enabled"] = True
    elif preset == "F_decoder_ft":
        flow["decoder_ft"]["enabled"] = True

    if budget == "pilot":
        codec["train"]["updates"] = 12000
        flow["train"]["updates"] = 20000
        flow["train"]["warmup"] = 1000
        if preset.startswith("V2_"):
            flow["train"].update(updates=5000, warmup=500)
    elif budget == "smoke":
        codec["train"]["updates"] = 4
        codec["train"]["warmup"] = 1
        codec["train"]["batch"] = 4
        codec["train"]["microbatch"] = 2
        codec["train"]["eval_every"] = 2
        codec["guide"]["start"] = 1
        codec["guide"]["ramp_end"] = 2
        m["duration"]["train"]["updates"] = 4
        m["duration"]["train"]["warmup"] = 1
        m["duration"]["train"]["batch"] = 4
        m["duration"]["train"]["microbatch"] = 2
        m["duration"]["train"]["eval_every"] = 2
        flow["train"]["updates"] = 4
        flow["train"]["warmup"] = 1
        flow["train"]["batch"] = 4
        flow["train"]["microbatch"] = 2
        flow["train"]["eval_every"] = 2
        flow["joint"]["updates"] = 4
        flow["joint"]["warmup"] = 1
        flow["decoder_ft"]["updates"] = 4
    elif budget != "full":
        raise ValueError(f"Unknown budget {budget!r}; expected 'full', 'pilot', or 'smoke'")

    return cfg
