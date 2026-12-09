"""Paired native-SOKE development evaluation and paper-metric provenance."""

from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch

from slp.data.sign_smplx import fps24_indices, madis_crop
from slp.evaluation.smplx_fk import SMPLXJoints

from ..method import decode_latents, sample_latents
from ..scoring import hand_kinematics, score_pair, sequence_joints
from .data import CROP
from .masks import rng_for
from .probe import physical_metrics

GEO = dict(soke_dtw_jpe_hand=.45, soke_dtw_jpe_body=.25,
           soke_dtw_pa_jpe_hand=.20, soke_dtw_pa_jpe_body_ua=.10)
DETAIL_GEO = ("soke_dtw_jpe_all", "soke_dtw_pa_jpe_all",
              "soke_dtw_pa_jpe_avg_full", "soke_dtw_pa_jpe_avg_ua")
HAND = "soke_dtw_jpe_hand"
BODY = "soke_dtw_jpe_body"


@contextmanager
def sampler(trainer, steps):
    # Only inference gets a cheap sampler. This does not change saved training identity.
    opts = trainer.hp["flow"]
    old = opts["heun_steps"]
    opts["heun_steps"] = steps
    try:
        yield
    finally:
        opts["heun_steps"] = old


def shuffled_captions(clips, seed):
    """Find a same-language and near-duration caption derangement, excluding duplicates."""
    strata = defaultdict(list)
    for i, c in enumerate(clips):
        strata[c.item["lang"]].append(i)
    order = list(range(len(clips)))
    for language, ids in strata.items():
        ids.sort(key=lambda i: (len(clips[i].paired_indices), clips[i].key))
        blocks = [list(block) for block in np.array_split(ids, max(1, len(ids) // 12))]
        for block in blocks:
            if len(block) <= 1:
                continue
            rng = rng_for(seed, "caption-shuffle", language, tuple(block))
            perm = list(rng.permutation(block))
            possibilities = [perm[i:] + perm[:i] for i in range(1, len(perm))]
            donor = min(possibilities, key=lambda p: sum(
                clips[i].item["text"] == clips[j].item["text"] for i, j in zip(perm, p, strict=True)))
            for i, j in zip(perm, donor, strict=True):
                order[i] = j
    return order


def hand_static_fraction(track, fps):
    """Fraction of frame intervals with mean wrist-relative hand speed below 5 mm/s."""
    _, left, right = track
    hands = np.concatenate((left - left[:, :1], right - right[:, :1]), axis=1)
    speed = np.linalg.norm(np.diff(hands, axis=0), axis=-1).mean(-1) * fps
    return float(np.mean(speed < .005))


class DevelopmentEvaluator:
    """Memoize reference joint tracks across candidates under one asset/protocol identity."""

    def __init__(self, trainer, source, *, split='val', bt=None):
        self.trainer = trainer
        self.source = source
        self.split = split
        self.bt = bt
        self.fk = SMPLXJoints(str(trainer.device), model_dir=trainer.hp["smplx_dir"],
                              stats=trainer.hp["soke_stats"])
        self.references = {}
        self.reference_dynamics = {}
        self.references_neutral = {}

    def tracks(self, clips, *, neutral):
        missing = [c for c in clips if c.key not in self.references
                   or (neutral and c.key not in self.references_neutral)]
        if not missing:
            return [self.references[c.key] for c in clips]
        mean, std = [x.cpu().numpy() for x in self.trainer.export_buffers[1:]]
        raw = [self.source.raw(c)[2][c.paired_indices] for c in missing]
        if any(c.key not in self.references for c in missing):
            tracks = sequence_joints([(x - mean) / (std + 1e-10) for x in raw], self.fk)
            self.references.update(zip((c.key for c in missing), tracks, strict=True))
        if neutral:
            for x in raw:
                x[:, 120:] = 0
            self.references_neutral.update(zip((c.key for c in missing), sequence_joints(
                [(x - mean) / (std + 1e-10) for x in raw], self.fk), strict=True))
        return [self.references[c.key] for c in clips]

    @torch.no_grad()
    def oracle(self, decoder, clips, *, details=True):
        trainer = self.trainer
        outputs, details_rows = {}, {}
        decoder.eval()
        for cpu in self.source.sequential(clips):
            batch = cpu.to(trainer.device)
            x = trainer.normalized(batch)
            with trainer.autocast():
                pose = decoder(x, batch.available, batch.valid)
            if details:
                phys = physical_metrics(trainer, cpu, pose.float(), x, batch.available)
                details_rows.update({a["v2_key"]: {k: float(v[i]) for k, v in phys.items()}
                                     for i, a in enumerate(cpu.items)})
            from ..pose import export_soke

            with torch.autocast(trainer.device.type, enabled=False):
                out = export_soke(trainer.pose_stats.inverse(pose.float()),
                                  *trainer.export_buffers).cpu().numpy()
            outputs.update({a["v2_key"]: out[i, :int(cpu.lengths[i])]
                            for i, a in enumerate(cpu.items)})
        report = self.score(clips, [outputs[c.key] for c in clips], "codec_oracle", details=details)
        for key, row in details_rows.items():
            report["per_clip"][key].update(row)
        return report

    @torch.no_grad()
    def generated(self, clips, steps, *, length_mode="predicted", shuffle_seed=None,
                  details=True, prediction_file=None, semantic=False):
        trainer = self.trainer
        inputs = [c.item | {"v2_key": c.key} for c in clips]
        lengths = [len(c.paired_indices) for c in clips] if length_mode == "oracle" else None
        donors = list(range(len(inputs)))
        if shuffle_seed is not None:
            if length_mode != "oracle":
                raise ValueError("Caption-shuffle diagnostic requires oracle duration")
            donors = shuffled_captions(clips, shuffle_seed)
        captions = [inputs[i] | {"text": inputs[j]["text"], "v2_key": inputs[j]["v2_key"]}
                    for i, j in enumerate(donors)]
        out = []
        with sampler(trainer, steps):
            for z, frames in sample_latents(trainer, captions, lengths=lengths, noise_items=inputs):
                out.extend(decode_latents(trainer, trainer.codec.decoder, z, frames))
        if prediction_file is not None:
            keys = [c.key.replace("/", "__") for c in clips]
            if len(keys) != len(set(keys)):
                raise ValueError("Colliding normalized prediction archive IDs")
            np.savez_compressed(prediction_file, **dict(zip(keys, out, strict=True)))
        result = self.score(clips, out, length_mode, details=details)
        if semantic and self.bt is not None:
            mean, std = [x.cpu().numpy() for x in trainer.export_buffers[1:]]
            references = [(self.source.raw(c)[2][c.paired_indices] - mean) / (std + 1e-10)
                          for c in clips]
            result["internal_bt"] = self.bt.report(clips, out, references)
            result["bt_status"] = "internal train-only BLEU; official SOKE B-T unavailable"
        result["sampler"] = {"name": "heun", "steps": steps, "nfe": steps * 2,
                             "cfg": trainer.hp["flow"]["cfg"],
                             "noise_key": "seed, clip ID, sign language"}
        if shuffle_seed is not None:
            result["caption_donor"] = {c.key: clips[j].key for c, j in zip(clips, donors, strict=True)}
            result["changed_caption_fraction"] = sum(a["text"] != b["text"]
                                                     for a, b in zip(inputs, captions, strict=True)) / len(inputs)
        return result

    def score_madis_reference(self, clips, predictions):
        """Score the exact same predictions against the MaDiS linspace-24fps How2Sign reference."""
        h2s = [(c, p) for c, p in zip(clips, predictions, strict=True) if c.item["src"] == "how2sign"]
        if not h2s:
            return None
        mean, std = [x.cpu().numpy() for x in self.trainer.export_buffers[1:]]
        refs = []
        for c, _ in h2s:
            raw = self.source.raw(c)[2]
            idx = (fps24_indices(len(raw), c.source_fps, "madis")
                   if c.source_fps > 24 else np.arange(len(raw)))
            cropped = raw[madis_crop(idx, **CROP)]
            refs.append((cropped - mean) / (std + 1e-10))
        pred_tracks = sequence_joints([p for _, p in h2s], self.fk)
        ref_tracks = sequence_joints(refs, self.fk)
        rows = [score_pair(p, q, diagnostics=True)
                for p, q in zip(pred_tracks, ref_tracks, strict=True)]
        keys = list(GEO) + ["soke_dtw_pa_jpe_body", *DETAIL_GEO]
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    def score(self, clips, predictions, mode, *, details):
        if any(c.split != self.split for c in clips):
            raise ValueError(f"Evaluator expects only its declared split ({self.split})")
        if not predictions or any(p.ndim != 2 or p.shape[1] != 133 or not len(p)
                                  or not np.isfinite(p).all() for p in predictions):
            raise ValueError("Expected finite, nonempty SOKE 133D prediction per clip")
        pred = sequence_joints(predictions, self.fk)
        ref = self.tracks(clips, neutral=details)
        rows = {}
        for c, motion, p, q in zip(clips, predictions, pred, ref, strict=True):
            errors = score_pair(p, q, diagnostics=details)
            if details:
                errors["neutral_reference"] = score_pair(p, self.references_neutral[c.key],
                                                         diagnostics=True)
            # Uniform timestamps only: repeated/irregular benchmark indices are excluded.
            raw_dt = np.diff(c.paired_indices) / c.source_fps
            fps_by_language = self.trainer.hp["v2"].get("inference_fps_by_language", {})
            output_fps = (c.nominal_fps if mode in {"codec_oracle", "oracle"}
                          else fps_by_language.get(c.item["lang"], c.nominal_fps))
            uniform = np.allclose(raw_dt, 1 / output_fps, atol=1e-8, rtol=0)
            speed = accel = ref_speed = ref_accel = None
            if uniform:
                if c.key not in self.reference_dynamics:
                    self.reference_dynamics[c.key] = hand_kinematics(q)
                speed, accel = hand_kinematics(p)
                ref_speed, ref_accel = self.reference_dynamics[c.key]
                speed *= c.nominal_fps
                ref_speed *= c.nominal_fps
                accel *= c.nominal_fps ** 2
                ref_accel *= c.nominal_fps ** 2
            target_len = len(c.paired_indices)
            rows[c.key] = errors | dict(predicted_frames=len(motion), reference_frames=target_len,
                                        prediction_fps_nominal=output_fps,
                                        reference_fps_nominal=c.nominal_fps,
                                        duration_error_seconds=len(motion)/output_fps - target_len/c.nominal_fps,
                                        speed=float(speed) if uniform else None,
                                        accel=float(accel) if uniform else None,
                                        ref_speed=float(ref_speed) if uniform else None,
                                        ref_accel=float(ref_accel) if uniform else None,
                                        static_fraction=hand_static_fraction(p, c.nominal_fps) if uniform else None,
                                        ref_static_fraction=hand_static_fraction(q, c.nominal_fps) if uniform else None)
        valid = [r for r in rows.values() if r["speed"] is not None]
        if not valid:
            raise ValueError("Dynamics guard has no uniformly sampled native reference clips")
        metrics = list(GEO) + ["soke_dtw_pa_jpe_body"] + (list(DETAIL_GEO) if details else [])
        per_corpus = {}
        neutral_per_corpus = {}
        corpus_dynamics = {}
        for name in sorted({c.item["src"] for c in clips}):
            corpus = [r for key, r in rows.items() if key.split("/", 1)[0] == name]
            per_corpus[name] = {k: float(np.mean([r[k] for r in corpus])) for k in metrics}
            if details:
                neutral_per_corpus[name] = {
                    k: float(np.mean([r["neutral_reference"][k] for r in corpus]))
                    for k in metrics
                }
            c_valid = [r for r in corpus if r["speed"] is not None]
            if c_valid:
                corpus_dynamics[name] = {
                    "dynamics_count": len(c_valid),
                    "speed_ratio": float(sum(r["speed"] for r in c_valid) / max(
                        sum(r["ref_speed"] for r in c_valid), 1e-12)),
                    "accel_ratio": float(sum(r["accel"] for r in c_valid) / max(
                        sum(r["ref_accel"] for r in c_valid), 1e-12)),
                    "mean_static_fraction": float(np.mean([r["static_fraction"] for r in c_valid])),
                    "mean_reference_static_fraction": float(np.mean(
                        [r["ref_static_fraction"] for r in c_valid])),
                }
        groups = np.array_split(sorted(rows.values(), key=lambda x: x["reference_frames"]), 4)
        out = dict(per_clip=rows, corpus_metrics=per_corpus,
                   metrics={k: float(np.mean([r[k] for r in rows.values()])) for k in metrics},
                   dynamics_count=len(valid), corpus_dynamics=corpus_dynamics, duration_mode=mode,
                   duration_mae_seconds=float(np.mean([abs(r["duration_error_seconds"])
                                                       for r in rows.values()])),
                   duration_quartile_signed_bias_seconds=[
                       float(np.mean([r["duration_error_seconds"] for r in q])) for q in groups if len(q)],
                   speed_ratio=float(sum(r["speed"] for r in valid) / max(
                       sum(r["ref_speed"] for r in valid), 1e-12)),
                   accel_ratio=float(sum(r["accel"] for r in valid) / max(
                       sum(r["ref_accel"] for r in valid), 1e-12)),
                   mean_static_fraction=float(np.mean([r["static_fraction"] for r in valid])),
                   mean_reference_static_fraction=float(np.mean([r["ref_static_fraction"] for r in valid])),
                   soke_bt_bleu4=None,
                   bt_status="geometry-only provisional; verified SOKE scorer unavailable")
        if details:
            out["neutral_reference_corpus_metrics"] = neutral_per_corpus
            out["neutral_reference_metrics"] = {
                k: float(np.mean([r["neutral_reference"][k] for r in rows.values()]))
                for k in metrics
            }
        return out
