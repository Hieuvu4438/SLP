"""Multi-fidelity candidate selection study orchestrator (05_Fast_Candidate_Selection_Protocol.md).

Implements the complete 6 -> 4 -> 2 -> finalist pipeline on a single GPU:
- Phase 0 (audit): SOKE upstream parity, train-only motion-event & C0 R-bank calibration,
  all-13-family mask simulator audit, fixed stratified train_probe / dev_screen / dev_confirm IDs.
- Rung A: 6 candidates x SSL 8k (on full planned horizon), periodic snapshots, teacher selection
  by frozen ridge probe + same-position rank/variance + optional shallow full-H oracle,
  representation guards, promote 4 (protecting healthy J-only & C0).
- Rung B: 4 candidates x SSL resume -> 20k, compact codec pilot 4k, oracle eval, flow pilot 8k,
  predicted-length E_geo + true-vs-shuffled caption test (oracle T, identical noise) + generation
  guards, promote 2-3 finalists.
- Rung C: finalists x SSL resume -> 40k, codec 20k, flow 20k, full dev (or dev_confirm) evaluation,
  paired cluster bootstrap (2,000 draws), rank transfer (Spearman/Kendall).
- Rung D: finalists + reference J-only to convergence (cap 60k/80k SSL, 30k/50k AE, 30k/40k flow)
  across confirmation seeds (17, 29, 43), write final_lock.json.
- Locked Test: strictly gated by final_lock.json; never touches test during selection.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from ..architecture.autoencoder import LatentSpace
from ..data_and_masking.data import (
    ConcatSplit,
    canonical_hash,
    load_split,
    load_stats,
    neutral_face_normalized,
    stats_hash,
    stratified_cohort,
)
from ..evaluation_and_selection.evaluate import (
    SMPLXJoints,
    evaluate_predictions,
    is_uniform_native_clip,
    shuffled_captions,
    verify_soke_parity,
)
from ..architecture.jepa import FrameEncoder, JointTimeJEPA, SignJEPA, default_manual_graph_distances
from ..data_and_masking.masking import (
    LEGACY_POLICIES,
    MaskPolicy,
    calibrate_motion_and_mask_bank,
    load_mask_bank,
    policy_sha256,
    resolve_policy,
    save_mask_bank,
)
from ..architecture.method import Method
from ..evaluation_and_selection.probe import (
    PROBE_WEIGHTS,
    evaluate_ridge_probe,
    evaluate_ridge_probe_joint_time,
    latent_spectrum_report,
)
from ..evaluation_and_selection.select import (
    GEO_WEIGHTS,
    GEO_WEIGHTS_EQUAL,
    GEO_WEIGHTS_HAND_HEAVY,
    e_geo,
    e_probe,
    generation_guards,
    improvement_pct,
    paired_cluster_bootstrap,
    promote_candidates,
    rank_transfer,
    representation_guards,
)
from ..architecture.stages import (
    calibrate,
    encode_split,
    file_sha256,
    load_jepa,
    load_space,
    save_space,
    space_spec,
    train_autoencoder,
    train_full_h,
    train_jepa,
)
from ..data_and_masking.training import RunContext

REGISTRY_COLUMNS = (
    "study", "method", "candidate", "policy_hash", "seed", "phase", "stage",
    "ssl_step", "ckpt_sha", "codec_sha", "flow_sha", "fps_policy", "data_scope",
    "train_ids_hash", "dev_ids_hash", "actual_updates", "valid_frames",
    "target_slots", "body_target_fraction", "mask_fallback", "elapsed_gpu_s",
    "probe_finger", "probe_wrist", "probe_vel", "probe_bimanual", "rank",
    "variance", "shuffle_gap", "oracle_hand", "oracle_body", "jpe_hand",
    "jpe_body", "pa_hand", "pa_body_ua", "pa_body_full", "dtw_pathlen",
    "bt_bleu_internal", "bt_bleu_soke", "bt_status", "speed_ratio",
    "accel_ratio", "duration_mae_seconds", "sampler", "nfe", "cfg", "score",
    "guards", "decision", "reason",
)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class ExperimentRegistry:
    """Append-only CSV & JSONL experiment registry with all 48 protocol columns (05 §10)."""

    def __init__(self, out_dir: Path):
        self.csv_path = out_dir / "registry.csv"
        self.jsonl_path = out_dir / "registry.jsonl"
        out_dir.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict[str, Any]) -> None:
        normalized = {col: row.get(col) for col in REGISTRY_COLUMNS}
        with self.jsonl_path.open("a", encoding="utf-8") as fj:
            fj.write(json.dumps(normalized, default=str) + "\n")
        write_header = not self.csv_path.is_file()
        with self.csv_path.open("a", newline="", encoding="utf-8") as fc:
            writer = csv.DictWriter(fc, fieldnames=list(REGISTRY_COLUMNS))
            if write_header:
                writer.writeheader()
            writer.writerow(normalized)


def estimate_study_budget(study_cfg: dict) -> dict[str, Any]:
    """Estimate cumulative SSL / AE / Flow updates for the multi-fidelity schedule vs naive full."""
    candidates = list(study_cfg["candidates"])
    rungs = study_cfg["rungs"]
    n_init = len(candidates)
    planned_ssl = int(rungs["D"]["ssl"])
    planned_ae = int(rungs["D"]["codec"])
    planned_flow = int(rungs["D"]["flow"])

    n_a = n_init
    n_b = int(rungs["A"]["keep"])
    n_c = int(rungs["B"]["keep"])
    n_d = int(rungs["C"]["keep"])
    seeds_d = 1 + len(study_cfg.get("confirm_seeds", []))

    ssl_a = n_a * int(rungs["A"]["ssl"])
    ssl_b = n_b * max(0, int(rungs["B"]["ssl"]) - int(rungs["A"]["ssl"]))
    ssl_c = n_c * max(0, int(rungs["C"]["ssl"]) - int(rungs["B"]["ssl"]))
    ssl_d_s0 = n_d * max(0, planned_ssl - int(rungs["C"]["ssl"]))
    ssl_d_confirm = n_d * max(0, seeds_d - 1) * planned_ssl

    search_ssl = ssl_a + ssl_b + ssl_c
    naive_ssl = n_init * planned_ssl
    saved_pct = 100.0 * (1.0 - search_ssl / max(1, naive_ssl))

    return {
        "n_candidates": n_init,
        "schedule_counts": {"A": n_a, "B": n_b, "C": n_c, "D_finalists": n_d, "D_seeds": seeds_d},
        "ssl_updates": {
            "rung_A": ssl_a,
            "rung_B_incremental": ssl_b,
            "rung_C_incremental": ssl_c,
            "search_subtotal_A_to_C": search_ssl,
            "naive_all_candidates_full": naive_ssl,
            "search_ssl_savings_pct": round(saved_pct, 2),
            "rung_D_seed0_finish": ssl_d_s0,
            "rung_D_confirm_seeds": ssl_d_confirm,
        },
        "codec_updates": {
            "rung_B": n_b * int(rungs["B"]["codec"]),
            "rung_C": n_c * int(rungs["C"]["codec"]),
            "rung_D_all_seeds": n_d * seeds_d * planned_ae,
        },
        "flow_updates": {
            "rung_B": n_b * int(rungs["B"]["flow"]),
            "rung_C": n_c * int(rungs["C"]["flow"]),
            "rung_D_all_seeds": n_d * seeds_d * planned_flow,
        },
    }


class MultiFidelityStudy:
    """State-machine orchestrator for Multi-Mask SignRAE candidate selection."""

    def __init__(self, base_config: dict, study_config: dict, out_dir: Path, *,
                 stats_dir: Path, smplx_dir: Path, soke_root: Path,
                 device: str = "auto", logger: logging.Logger | None = None):
        self.base_cfg = copy.deepcopy(base_config)
        self.study_cfg = copy.deepcopy(study_config)
        self.out_dir = Path(out_dir)
        self.stats_dir = Path(stats_dir)
        self.smplx_dir = Path(smplx_dir)
        self.soke_root = Path(soke_root)
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self.logger = logger or logging.getLogger("multimask_signrae.study")
        self.registry = ExperimentRegistry(self.out_dir)
        self.shared_dir = self.out_dir / "shared"
        self.shared_dir.mkdir(parents=True, exist_ok=True)
        self._fk: SMPLXJoints | None = None

        # Lock study configuration SHA-256 on first creation; fail closed on drift during resume.
        lock_file = self.shared_dir / "study_config_lock.json"
        cfg_hash = canonical_hash({"study": self.study_cfg, "stats_sha": stats_hash(self.stats_dir)})
        if lock_file.is_file():
            prev = _read_json(lock_file)
            if prev.get("config_sha256") != cfg_hash:
                raise ValueError(
                    f"Study config drifted from locked hash in {lock_file}; use a new --out directory."
                )
        else:
            _write_json(lock_file, {"config_sha256": cfg_hash, "study": self.study_cfg})

        self.face_policy = str(self.study_cfg.get("face_policy", "neutral"))
        self.corpora = list(self.study_cfg.get("corpora", ["phoenix_smplx"]))
        self.primary_dataset = self.corpora[0]
        self.fps_overrides = dict(self.study_cfg.get("fps_overrides", {}))
        self.stats_sha = stats_hash(self.stats_dir)
        mean, std = load_stats(self.stats_dir)
        self.soke_mean, self.soke_std = mean, std
        self.neutral_face_t = torch.from_numpy(neutral_face_normalized(mean, std))
        self._hand_mean: np.ndarray | None = None

        self.train_splits = [
            load_split(
                self.base_cfg["datasets"][name], "train", self.stats_dir,
                face_policy=self.face_policy, fps_overrides=self.fps_overrides,
            )
            for name in self.corpora
        ]
        self.val_splits = [
            load_split(
                self.base_cfg["datasets"][name], "val", self.stats_dir,
                face_policy=self.face_policy, fps_overrides=self.fps_overrides,
            )
            for name in self.corpora
        ]
        self.train_union = (
            self.train_splits[0] if len(self.train_splits) == 1 else ConcatSplit(self.train_splits)
        )
        self.val_union = (
            self.val_splits[0] if len(self.val_splits) == 1 else ConcatSplit(self.val_splits)
        )
        self.primary_train = self.train_splits[0]
        self.primary_val = self.val_splits[0]
        # Official SOKE reference keeps original GT jaw/expression (04 §1.2).
        self.primary_val_official = load_split(
            self.base_cfg["datasets"][self.primary_dataset], "val", self.stats_dir,
            face_policy="full", fps_overrides=self.fps_overrides,
        )

    @property
    def fk(self) -> SMPLXJoints:
        if self._fk is None:
            self._fk = SMPLXJoints(self.smplx_dir, self.stats_dir, str(self.device))
        return self._fk

    @property
    def hand_mean(self) -> np.ndarray:
        if self._hand_mean is None:
            from slp.skeleton_fk import SkeletonFK
            self._hand_mean = SkeletonFK(self.smplx_dir, self.stats_dir).hand_mean[:40].cpu().numpy()
        return self._hand_mean

    def _candidate_hp(self, candidate: str) -> dict:
        hp = _deep_merge(self.base_cfg["method"], self.study_cfg.get("method", {}))
        hp["device"] = str(self.device)
        hp["face_policy"] = self.face_policy
        hp["jepa"]["mask"]["policy"] = candidate
        hp["jepa"]["mask"]["manual_only"] = (self.face_policy == "neutral")
        if candidate == "R-only":
            hp["jepa"]["mask"]["part_matched_random"] = True
        custom = self.study_cfg.get("custom_policies", {}).get(candidate)
        if custom is not None:
            hp["jepa"]["mask"]["custom_weights"] = dict(custom)
        return hp

    def _load_or_build_cohorts(self) -> dict[str, Any]:
        path = self.shared_dir / "cohorts.json"
        if path.is_file():
            return _read_json(path)
        seed = int(self.study_cfg["seed"])
        audit_n = int(self.study_cfg.get("audit_train_per_corpus", 1024)) * len(self.corpora)
        probe_n = int(self.study_cfg.get("probe_train_per_corpus", 1024)) * len(self.corpora)
        screen_n = int(self.study_cfg.get("screen_clips_per_corpus", 128))

        train_audit_ids = stratified_cohort(self.train_union, audit_n, seed, "train_audit")
        train_probe_ids = stratified_cohort(self.train_union, probe_n, seed, "train_probe")
        dev_screen_ids = stratified_cohort(self.primary_val, screen_n, seed, "dev_screen")
        all_dev_ids = list(range(len(self.primary_val)))
        screen_set = set(dev_screen_ids)
        dev_confirm_ids = [i for i in all_dev_ids if i not in screen_set] or dev_screen_ids

        cohorts = {
            "train_audit_ids": train_audit_ids,
            "train_probe_ids": train_probe_ids,
            "dev_screen_ids": dev_screen_ids,
            "dev_confirm_ids": dev_confirm_ids,
            "dev_full_ids": all_dev_ids,
            "train_ids_hash": canonical_hash(train_probe_ids),
            "dev_screen_hash": canonical_hash(dev_screen_ids),
            "dev_full_hash": canonical_hash(all_dev_ids),
        }
        _write_json(path, cohorts)
        return cohorts

    def run_audit(self) -> dict[str, Any]:
        """Phase 0: upstream SOKE parity + train-only motion bank + 13-family mask audit."""
        cohorts = self._load_or_build_cohorts()
        parity_path = self.shared_dir / "parity.json"
        if not parity_path.is_file():
            real_clips = [self.primary_train.targets[0], self.primary_val.targets[0]]
            parity = verify_soke_parity(
                self.soke_root, self.stats_dir, self.smplx_dir,
                device=str(self.device), real_clips=real_clips,
            )
            _write_json(parity_path, parity)
        else:
            parity = _read_json(parity_path)

        bank_path = self.shared_dir / "mask_bank.json"
        audit_path = self.shared_dir / "mask_audit.json"
        if not bank_path.is_file() or not audit_path.is_file():
            enc_kind = str(self.study_cfg.get("method", {}).get("encoder", {}).get("kind", "frame"))
            patch = 2 if enc_kind == "joint_time" else 1
            bank, audit = calibrate_motion_and_mask_bank(
                self.train_union,
                cohorts["train_audit_ids"],
                patch=patch,
                seed=int(self.study_cfg["seed"]),
                draws=int(self.study_cfg.get("audit_draws", 8)),
            )
            save_mask_bank(bank, bank_path)
            _write_json(audit_path, audit)
        else:
            audit = _read_json(audit_path)

        return {"parity": parity, "audit": audit, "cohorts": cohorts}

    def _random_encoder_probe(self, cohorts: dict, seed: int) -> dict[str, Any]:
        """Random frozen teacher baseline for representation collapse guard (04 §5, 05 §7.2)."""
        path = self.shared_dir / f"random_probe_seed{seed}.json"
        if path.is_file():
            return _read_json(path)
        hp = self._candidate_hp("J-only")
        cfg = hp["jepa"]
        enc_kind = str(hp.get("encoder", {}).get("kind", "frame"))
        train_probe = [i for i in cohorts["train_probe_ids"] if i < len(self.primary_train)]
        if not train_probe:
            train_probe = stratified_cohort(
                self.primary_train, min(1024, len(self.primary_train)), seed, "primary_train_probe"
            )
        torch.manual_seed(seed)
        if enc_kind == "joint_time":
            jt = cfg.get("joint_time", {})
            model_jt = JointTimeJEPA(
                distances=default_manual_graph_distances(),
                patch=int(jt.get("patch", 2)),
                width=int(jt.get("width", 192)),
                heads=int(jt.get("heads", 6)),
                local_blocks=int(jt.get("local_blocks", 2)),
                global_blocks=int(jt.get("global_blocks", 4)),
                local_window=int(jt.get("local_window", 8)),
                relative_limit=int(jt.get("relative_limit", 64)),
                mlp_ratio=float(jt.get("mlp_ratio", 4.0)),
                dropout=float(jt.get("dropout", 0.0)),
                pred_width=int(jt.get("pred_width", 192)),
                pred_depth=int(jt.get("pred_depth", 4)),
                pred_heads=int(jt.get("pred_heads", 6)),
            ).to(self.device).eval()
            probe = evaluate_ridge_probe_joint_time(
                model_jt.teacher, model_jt.standardizer,
                self.primary_train, self.primary_val,
                train_probe, cohorts["dev_screen_ids"],
                self.stats_dir, self.smplx_dir, self.device,
                ridge_lambda=float(self.study_cfg.get("ridge_lambda", 1e-3)),
            )
        else:
            model = SignJEPA(
                width=cfg["width"], depth=cfg["depth"], heads=cfg["heads"],
                pred_width=cfg["pred_width"], pred_depth=cfg["pred_depth"], pred_heads=cfg["pred_heads"],
                mlp_ratio=cfg["mlp_ratio"], input_velocity=cfg["input_velocity"],
                feature_layers=cfg["feature_layers"], manual_only=(self.face_policy == "neutral"),
            ).to(self.device).eval()
            probe = evaluate_ridge_probe(
                model.teacher, cfg["feature_layers"], self.primary_train, self.primary_val,
                train_probe, cohorts["dev_screen_ids"],
                self.stats_dir, self.smplx_dir, self.device,
                ridge_lambda=float(self.study_cfg.get("ridge_lambda", 1e-3)),
                neutral_face=self.neutral_face_t if self.face_policy == "neutral" else None,
            )
        _write_json(path, probe)
        return probe

    def _select_teacher_ckpt(
        self, candidate: str, ssl_dir: Path, current_step: int, cohorts: dict, seed: int
    ) -> tuple[Path, dict[str, Any]]:
        """Compare all saved snapshots in [teacher_anchor, current_step] on fixed ridge probes."""
        anchor = int(self.study_cfg.get("teacher_anchor", 4000))
        snap_steps = sorted(
            {int(s) for s in self.study_cfg.get("ssl_snapshots", []) if anchor <= int(s) < current_step}
            | ({anchor} if anchor < current_step else set())
        )
        ckpts: list[tuple[int, Path]] = []
        for s in snap_steps:
            p = ssl_dir / "snapshots" / f"jepa_step_{s}.pt"
            if p.is_file():
                ckpts.append((s, p))
        latest_p = ssl_dir / "jepa.pt"
        ckpts.append((current_step, latest_p))

        train_probe = [i for i in cohorts["train_probe_ids"] if i < len(self.primary_train)]
        if not train_probe:
            train_probe = stratified_cohort(
                self.primary_train, min(1024, len(self.primary_train)), seed, "primary_train_probe"
            )
        dev_probe = cohorts["dev_screen_ids"]
        scored = []
        for step_num, path in ckpts:
            probe_file = ssl_dir / f"probe_step_{step_num}.json"
            if probe_file.is_file():
                probe_res = _read_json(probe_file)
            else:
                jepa, arch, _jmeta = load_jepa(path, self.device)
                if isinstance(jepa, SignJEPA):
                    probe_res = evaluate_ridge_probe(
                        jepa.teacher, int(arch["feature_layers"]),
                        self.primary_train, self.primary_val,
                        train_probe, dev_probe,
                        self.stats_dir, self.smplx_dir, self.device,
                        ridge_lambda=float(self.study_cfg.get("ridge_lambda", 1e-3)),
                        neutral_face=self.neutral_face_t if self.face_policy == "neutral" else None,
                    )
                else:
                    assert isinstance(jepa, JointTimeJEPA)
                    probe_res = evaluate_ridge_probe_joint_time(
                        jepa.teacher, jepa.standardizer,
                        self.primary_train, self.primary_val,
                        train_probe, dev_probe,
                        self.stats_dir, self.smplx_dir, self.device,
                        ridge_lambda=float(self.study_cfg.get("ridge_lambda", 1e-3)),
                    )
                _write_json(probe_file, probe_res)
            scored.append((step_num, path, probe_res))

        if len(scored) == 1:
            return scored[0][1], scored[0][2]
        # Rank all candidate snapshots relative to the earliest (anchor) snapshot via E_probe.
        ref_metrics = scored[0][2]["metrics"]
        ranked = sorted(
            scored,
            key=lambda item: (e_probe(item[2]["metrics"], ref_metrics), -item[0]),
        )
        best_step, best_path, best_probe = ranked[0]
        cur_step, cur_path, cur_probe = scored[-1]
        # Prefer current checkpoint if within 2% relative E_probe of the best snapshot.
        if e_probe(cur_probe["metrics"], best_probe["metrics"]) <= math.log(1.02):
            return cur_path, cur_probe
        return best_path, best_probe

    def _eval_oracle_codec(self, space: LatentSpace, dev_ids: list[int]) -> dict[str, Any]:
        space.eval()
        preds, refs, keys, fps_list, uniform_list = [], [], [], [], []
        for idx in dev_ids:
            # Encode neutral input pose, score against official SOKE GT reference (+ neutral track).
            pose_in = np.asarray(self.primary_val.targets[idx], dtype=np.float32)
            pose_ref = np.asarray(self.primary_val_official.targets[idx], dtype=np.float32)
            t = torch.from_numpy(pose_in).unsqueeze(0).to(self.device)
            L = torch.tensor([len(pose_in)], device=self.device, dtype=torch.long)
            with torch.no_grad():
                mean, _ = space.posterior(t, L)
                recon = space.decode(mean, L)[0].cpu().numpy()
            preds.append(recon)
            refs.append(pose_ref)
            item = self.primary_val.inputs[idx]
            keys.append(f"{item.get('src', 'phoenix')}/{item['name']}")
            fmeta = self.primary_val_official.frame_metadata(idx)
            fps_list.append(float(fmeta["effective_fps"]))
            uniform_list.append(is_uniform_native_clip(fmeta))
        return evaluate_predictions(
            preds, refs, self.fk, keys=keys,
            fps_list=fps_list,
            is_uniform_list=uniform_list,
            expect_neutral_face=(self.face_policy == "neutral"),
            include_neutral_reference_track=True,
            corpus=self.primary_val_official.name,
        )

    def _eval_flow_dev(self, model: Method, dev_ids: list[int], seed: int, *,
                       oracle_length: bool = False, shuffle_test: bool = False) -> dict[str, Any]:
        items = [self.primary_val_official.inputs[i] for i in dev_ids]
        refs = [np.asarray(self.primary_val_official.targets[i], dtype=np.float32) for i in dev_ids]
        keys = [f"{it.get('src', 'phoenix')}/{it['name']}" for it in items]
        oracle_lens = [len(r) for r in refs]
        fmetas = [self.primary_val_official.frame_metadata(i) for i in dev_ids]
        fps_list = [float(fm["effective_fps"]) for fm in fmetas]
        uniform_list = [is_uniform_native_clip(fm) for fm in fmetas]

        preds = model.predict(items, oracle_lengths=oracle_lens if oracle_length else None)
        res = evaluate_predictions(
            preds, refs, self.fk, keys=keys, fps_list=fps_list,
            is_uniform_list=uniform_list,
            expect_neutral_face=(self.face_policy == "neutral"),
            include_neutral_reference_track=True,
            corpus=self.primary_val_official.name,
        )
        if shuffle_test:
            shuf_items, changed_frac = shuffled_captions(items, oracle_lens, seed=seed)
            # Identical latent noise keyed by original names + oracle lengths (04 §4 D2, 05 §7.4).
            orig_names = [str(it["name"]) for it in items]
            true_oracle_preds = (
                preds if oracle_length else model.predict(items, oracle_lengths=oracle_lens)
            )
            shuf_oracle_preds = model.predict(
                shuf_items, oracle_lengths=oracle_lens, noise_names=orig_names
            )
            true_eval = (
                res
                if oracle_length
                else evaluate_predictions(
                    true_oracle_preds, refs, self.fk, keys=keys, fps_list=fps_list,
                    is_uniform_list=uniform_list,
                    expect_neutral_face=(self.face_policy == "neutral"),
                    include_neutral_reference_track=False,
                    corpus=self.primary_val_official.name,
                )
            )
            shuf_eval = evaluate_predictions(
                shuf_oracle_preds, refs, self.fk, keys=keys, fps_list=fps_list,
                is_uniform_list=uniform_list,
                expect_neutral_face=(self.face_policy == "neutral"),
                include_neutral_reference_track=False,
                corpus=self.primary_val_official.name,
            )
            # Positive delta means shuffled error > true error (true caption is strictly better).
            boot = paired_cluster_bootstrap(
                shuf_eval["per_clip"], true_eval["per_clip"], GEO_WEIGHTS,
                seed=seed, draws=int(self.study_cfg.get("bootstrap_draws", 2000)),
            )
            res["shuffle_diag"] = {
                "changed_caption_fraction": changed_frac,
                "true_oracle_metrics": true_eval["metrics"],
                "shuffled_oracle_metrics": shuf_eval["metrics"],
                **boot,
            }
        return res

    def run_rung(self, rung_name: str, active: list[str], seed: int,
                 cohorts: dict[str, Any], motion_bank: dict[str, Any]) -> dict[str, Any]:
        seed_dir = self.out_dir / f"seed{seed}"
        rung_json = seed_dir / f"rung_{rung_name}.json"
        if rung_json.is_file():
            saved = _read_json(rung_json)
            if saved.get("active") != list(active):
                raise ValueError(
                    f"Persisted {rung_json} has active={saved.get('active')} != {list(active)}"
                )
            self.logger.info("Reusing completed rung %s (seed=%d) from %s", rung_name, seed, rung_json)
            return saved
        rung_cfg = self.study_cfg["rungs"][rung_name]
        ssl_target = int(rung_cfg["ssl"])
        planned_ssl = int(self.study_cfg["rungs"]["D"]["ssl"])
        snaps = set(int(x) for x in self.study_cfg.get("ssl_snapshots", []))
        dev_ids = (
            cohorts["dev_screen_ids"]
            if rung_name in ("A", "B")
            else (
                cohorts["dev_confirm_ids"]
                if (rung_name == "C" and self.study_cfg.get("holdout_confirm", False))
                else cohorts["dev_full_ids"]
            )
        )
        rand_probe = self._random_encoder_probe(cohorts, seed)
        branch_results: dict[str, dict[str, Any]] = {}

        # Always run reference candidate first so downstream relative scores & guards exist.
        ref_name = str(self.study_cfg.get("reference", "J-only"))
        ordered = ([ref_name] if ref_name in active else []) + [c for c in active if c != ref_name]

        for candidate in ordered:
            hp = self._candidate_hp(candidate)
            cand_dir = seed_dir / candidate
            ssl_dir = cand_dir / "ssl"
            ssl_dir.mkdir(parents=True, exist_ok=True)
            ctx = RunContext(ssl_dir, seed, self.logger)

            jepa_path = ssl_dir / "jepa.pt"
            resume_path = ssl_dir / "jepa_resume.pt"
            need_ssl = True
            if jepa_path.is_file():
                _, _, jmeta = load_jepa(jepa_path, torch.device("cpu"))
                if int(jmeta.get("step", 0)) >= ssl_target:
                    need_ssl = False

            ssl_info: dict[str, Any] = {"step": ssl_target, "elapsed_s": 0.0, "valid_frames": 0, "target_slots": 0}
            if need_ssl:
                torch.manual_seed(seed)
                enc_kind = str(hp.get("encoder", {}).get("kind", "frame"))
                dev_policy = MaskPolicy(
                    "C4", manual_only=(self.face_policy == "neutral"),
                    patch=2 if enc_kind == "joint_time" else 1, bank=motion_bank,
                )
                _, _, ssl_info = train_jepa(
                    self.train_union, self.val_union, hp, self.device, hp["precision"], ctx,
                    jepa_path,
                    val_limit=int(hp.get("val_limit", 128)),
                    motion_bank=motion_bank,
                    resume_path=resume_path,
                    stop_step=ssl_target,
                    planned_total=planned_ssl,
                    snapshot_steps=snaps,
                    snapshot_dir=ssl_dir / "snapshots",
                    stats_sha=self.stats_sha,
                    soke_stats=(self.soke_mean, self.soke_std),
                    hand_mean=self.hand_mean if enc_kind == "joint_time" else None,
                    dev_policy=dev_policy,
                )

            teacher_path, probe_res = self._select_teacher_ckpt(
                candidate, ssl_dir, ssl_target, cohorts, seed
            )
            teacher_sha = file_sha256(teacher_path)
            jepa_model, jepa_arch, jepa_meta = load_jepa(teacher_path, self.device)
            pol_sha = policy_sha256(
                candidate,
                custom_weights=self.study_cfg.get("custom_policies", {}).get(candidate),
                manual_only=(self.face_policy == "neutral"),
            )

            entry: dict[str, Any] = {
                "candidate": candidate,
                "policy_hash": pol_sha,
                "ssl_step": int(jepa_meta.get("step", ssl_target)),
                "ckpt_sha": teacher_sha,
                "ssl_info": ssl_info,
                "probe": probe_res,
                "codec_sha": None,
                "flow_sha": None,
                "full_h_mse": None,
                "oracle": None,
                "generation": None,
            }

            # Rung A optional shallow full-H oracle decoder.
            full_h_updates = int(rung_cfg.get("full", 0))
            if full_h_updates > 0:
                fh_dir = cand_dir / f"rung_{rung_name}_full_h"
                fh_dir.mkdir(parents=True, exist_ok=True)
                sp_fh = LatentSpace(**space_spec(hp, jepa_arch, encoder_kind=jepa_meta.get("encoder_kind", "frame"))).to(self.device)
                sp_fh.set_neutral_face(self.neutral_face_t)
                if sp_fh.provider is not None:
                    sp_fh.provider.set_soke_assets(
                        torch.from_numpy(self.soke_mean),
                        torch.from_numpy(self.soke_std),
                        torch.from_numpy(self.hand_mean),
                    )
                sp_fh.load_teacher(jepa_model)
                _, fh_info = train_full_h(
                    sp_fh, self.primary_train, self.primary_val, hp,
                    self.device, hp["precision"], RunContext(fh_dir, seed, self.logger),
                    fh_dir / "full_h.pt", updates=full_h_updates,
                    val_indices=cohorts["dev_screen_ids"],
                )
                entry["full_h_mse"] = float(fh_info["best"]) if math.isfinite(fh_info["best"]) else None

            # Rungs B, C, D: compact codec + oracle eval + velocity flow + dev generation + shuffle.
            codec_updates = int(rung_cfg.get("codec", 0))
            flow_updates = int(rung_cfg.get("flow", 0))
            if codec_updates > 0:
                ae_dir = cand_dir / f"rung_{rung_name}_ae"
                ae_dir.mkdir(parents=True, exist_ok=True)
                ae_path = ae_dir / "ae.pt"
                spec = space_spec(hp, jepa_arch, encoder_kind=jepa_meta.get("encoder_kind", "frame"))
                torch.manual_seed(seed)
                space = LatentSpace(**spec).to(self.device)
                space.set_neutral_face(self.neutral_face_t)
                if space.provider is not None:
                    space.provider.set_soke_assets(
                        torch.from_numpy(self.soke_mean),
                        torch.from_numpy(self.soke_std),
                        torch.from_numpy(self.hand_mean),
                    )
                space.load_teacher(jepa_model)
                ae_meta = {
                    "teacher_sha256": teacher_sha,
                    "mask_policy": candidate,
                    "policy_sha256": pol_sha,
                    "stats_sha256": self.stats_sha,
                }
                train_autoencoder(
                    space, spec, self.train_union, self.val_union, hp,
                    self.device, hp["precision"], RunContext(ae_dir, seed, self.logger),
                    ae_path, val_limit=int(hp.get("val_limit", 128)),
                    updates=codec_updates,
                    patience=int(self.study_cfg.get("codec_patience", 5)),
                    min_early_stop=int(self.study_cfg.get("min_stage_early_stop", 10000)),
                    extra_meta=ae_meta,
                )
                space.eval().requires_grad_(False)
                cal = calibrate(space, self.primary_train, hp, self.device)
                save_space(space, spec, ae_path, extra={"calibration": cal, **ae_meta})
                entry["codec_sha"] = file_sha256(ae_path)

                # Oracle codec eval + latent spectrum diagnostics.
                entry["oracle"] = self._eval_oracle_codec(space, dev_ids)
                primary_probe_ids = [i for i in cohorts["train_probe_ids"] if i < len(self.primary_train)][:256]
                if not primary_probe_ids:
                    primary_probe_ids = stratified_cohort(
                        self.primary_train, min(256, len(self.primary_train)), seed, "primary_lat_spec"
                    )
                tr_lat = encode_split(
                    space, self.primary_train,
                    primary_probe_ids,
                    self.device, int(hp.get("workers", 0)),
                )
                dv_lat = encode_split(
                    space, self.primary_val, dev_ids, self.device, int(hp.get("workers", 0))
                )
                entry["latent_spectrum"] = latent_spectrum_report(
                    space, tr_lat, dv_lat, list(tr_lat), list(dv_lat), self.device,
                    min_std=float(hp["latent"]["min_std"]),
                )

                if flow_updates > 0:
                    flow_dir = cand_dir / f"rung_{rung_name}_flow"
                    flow_dir.mkdir(parents=True, exist_ok=True)
                    hp_flow = copy.deepcopy(hp)
                    hp_flow["init_ae"] = str(ae_path.resolve())
                    hp_flow["latent"]["recalibrate"] = True
                    run_cfg = {
                        "method": hp_flow,
                        "data": {"name": self.primary_dataset, **self.base_cfg["datasets"][self.primary_dataset]},
                        "seed": seed,
                    }
                    (flow_dir / "config.yaml").write_text(
                        yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8"
                    )
                    method = Method(run_cfg, RunContext(flow_dir, seed, self.logger))
                    flow_info = method.fit(
                        self.primary_train, self.primary_val,
                        val_indices=dev_ids, updates=flow_updates,
                        patience=int(self.study_cfg.get("flow_patience", 5)),
                        min_early_stop=int(self.study_cfg.get("min_stage_early_stop", 10000)),
                    )
                    entry["flow_sha"] = flow_info.get("model_sha256")
                    gen_res = self._eval_flow_dev(
                        method, dev_ids, seed=seed, oracle_length=False, shuffle_test=True
                    )
                    entry["generation"] = gen_res
                    _write_json(flow_dir / "dev_eval.json", gen_res)

            branch_results[candidate] = entry

        # Score candidates relative to reference & apply guardrails.
        ref_entry = branch_results[ref_name]
        scoring_rows: dict[str, dict[str, Any]] = {}
        for cand, ent in branch_results.items():
            if ent["generation"] is not None:
                score = e_geo(ent["generation"]["metrics"], ref_entry["generation"]["metrics"])
                boot = paired_cluster_bootstrap(
                    ent["generation"]["per_clip"], ref_entry["generation"]["per_clip"],
                    GEO_WEIGHTS, seed=seed, draws=int(self.study_cfg.get("bootstrap_draws", 2000)),
                )
                issues = representation_guards(ent["probe"], ref_entry["probe"], rand_probe)
                issues += generation_guards(
                    ent["generation"], ref_entry["generation"], ent["generation"].get("shuffle_diag")
                )
                ent["e_geo_sensitivity"] = {
                    "equal": e_geo(ent["generation"]["metrics"], ref_entry["generation"]["metrics"], GEO_WEIGHTS_EQUAL),
                    "hand_heavy": e_geo(ent["generation"]["metrics"], ref_entry["generation"]["metrics"], GEO_WEIGHTS_HAND_HEAVY),
                }
                ent["paired_bootstrap"] = boot
                scoring_rows[cand] = {
                    "score": score,
                    "improvement_pct": improvement_pct(score),
                    "paired_ci95": boot["ci95"],
                    "issues": issues,
                }
            else:
                score = e_probe(ent["probe"]["metrics"], ref_entry["probe"]["metrics"])
                boot = paired_cluster_bootstrap(
                    ent["probe"]["clips"], ref_entry["probe"]["clips"],
                    PROBE_WEIGHTS, seed=seed, draws=int(self.study_cfg.get("bootstrap_draws", 2000)),
                )
                issues = representation_guards(ent["probe"], ref_entry["probe"], rand_probe)
                ent["paired_bootstrap"] = boot
                scoring_rows[cand] = {
                    "score": score,
                    "improvement_pct": improvement_pct(score),
                    "paired_ci95": boot["ci95"],
                    "issues": issues,
                }

        keep = int(rung_cfg.get("keep", len(active)))
        protected = list(self.study_cfg.get("protected", ["J-only", "C0"]))
        promoted = promote_candidates(scoring_rows, keep=keep, protected=protected, rescue=True)
        # Keep a finite reference control measurable at the next rung so E_geo has a denominator.
        if ref_name not in promoted and ref_name in branch_results and np.isfinite(scoring_rows[ref_name]["score"]):
            promoted.insert(0, ref_name)
        if rung_name == "B" and promoted == [ref_name]:
            # An inconclusive shuffle CI at 8k pilot flow can gain power at 20k; other guards stay binding.
            rescued_pool = [
                c for c, sr in scoring_rows.items()
                if c != ref_name
                and len(sr["issues"]) == 1
                and "true-vs-shuffled" in sr["issues"][0]
                and (branch_results[c]["generation"] or {}).get("shuffle_diag", {}).get("delta", 0.0) > 0.0
            ]
            if rescued_pool:
                promoted.append(min(rescued_pool, key=lambda c: (scoring_rows[c]["score"], c)))

        # Write full 48-column experiment registry rows.
        for cand, ent in branch_results.items():
            sr = scoring_rows[cand]
            pm = ent["probe"]["metrics"]
            pos = ent["probe"]["positions"]
            om = ent["oracle"]["metrics"] if ent["oracle"] else {}
            gm = ent["generation"]["metrics"] if ent["generation"] else {}
            shuf = ent["generation"].get("shuffle_diag") if ent["generation"] else None
            decision = "promoted" if cand in promoted else ("failed" if sr["issues"] else "stopped")
            reason = "; ".join(sr["issues"]) if sr["issues"] else (
                f"score={sr['score']:.4f} ({sr['improvement_pct']:+.2f}%)"
            )
            self.registry.append(
                {
                    "study": self.study_cfg.get("study", "multimask_signrae"),
                    "method": self.study_cfg.get("method_name", "signrae_r1"),
                    "candidate": cand,
                    "policy_hash": ent["policy_hash"],
                    "seed": seed,
                    "phase": f"rung_{rung_name}",
                    "stage": "flow" if ent["generation"] else "probe",
                    "ssl_step": ent["ssl_step"],
                    "ckpt_sha": ent["ckpt_sha"],
                    "codec_sha": ent["codec_sha"],
                    "flow_sha": ent["flow_sha"],
                    "fps_policy": self.study_cfg.get("fps", "soke_native"),
                    "data_scope": "+".join(self.corpora),
                    "train_ids_hash": cohorts["train_ids_hash"],
                    "dev_ids_hash": cohorts["dev_screen_hash"] if rung_name in ("A", "B") else cohorts["dev_full_hash"],
                    "actual_updates": ent["ssl_step"],
                    "valid_frames": ent["ssl_info"].get("valid_frames", 0),
                    "target_slots": ent["ssl_info"].get("target_slots", 0),
                    "body_target_fraction": ent["ssl_info"].get("last_val", {}).get("body_target_fraction"),
                    "mask_fallback": ent["ssl_info"].get("last_val", {}).get("mask_fallback"),
                    "elapsed_gpu_s": ent["ssl_info"].get("elapsed_s", 0.0),
                    "probe_finger": pm["fingertip_mm"],
                    "probe_wrist": pm["wrist_mm"],
                    "probe_vel": pm["velocity_ms"],
                    "probe_bimanual": pm["bimanual_mm"],
                    "rank": pos["effective_rank"],
                    "variance": pos["variance"],
                    "shuffle_gap": shuf["delta"] if shuf else None,
                    "oracle_hand": om.get("soke_dtw_jpe_hand"),
                    "oracle_body": om.get("soke_dtw_jpe_body"),
                    "jpe_hand": gm.get("soke_dtw_jpe_hand"),
                    "jpe_body": gm.get("soke_dtw_jpe_body"),
                    "pa_hand": gm.get("soke_dtw_pa_jpe_hand"),
                    "pa_body_ua": gm.get("soke_dtw_pa_jpe_body_ua"),
                    "pa_body_full": gm.get("soke_dtw_pa_jpe_body_full"),
                    "dtw_pathlen": gm.get("dtw_pathlen_hand"),
                    "bt_bleu_internal": gm.get("bt_bleu_internal"),
                    "bt_bleu_soke": gm.get("bt_bleu_soke"),
                    "bt_status": gm.get("bt_status", "unavailable_unverified_checkpoint"),
                    "speed_ratio": gm.get("speed_ratio"),
                    "accel_ratio": gm.get("accel_ratio"),
                    "duration_mae_seconds": gm.get("duration_mae_seconds"),
                    "sampler": self.base_cfg["method"]["sampler"].get("solver", "euler"),
                    "nfe": self.base_cfg["method"]["sampler"].get("steps", 5),
                    "cfg": self.base_cfg["method"]["sampler"].get("cfg_scale", 1.0),
                    "score": sr["score"],
                    "guards": "|".join(sr["issues"]) if sr["issues"] else "PASS",
                    "decision": decision,
                    "reason": reason,
                }
            )

        summary = {
            "rung": rung_name,
            "seed": seed,
            "reference": ref_name,
            "active": active,
            "promoted": promoted,
            "scores": scoring_rows,
            "proxy_vs_gen_transfer": (
                rank_transfer(
                    {c: e_probe(branch_results[c]["probe"]["metrics"], ref_entry["probe"]["metrics"]) for c in branch_results},
                    {c: scoring_rows[c]["score"] for c in branch_results},
                )
                if ref_entry["generation"] is not None
                else None
            ),
        }
        _write_json(seed_dir / f"rung_{rung_name}.json", summary)
        return summary

    def execute(self, until: str = "A") -> dict[str, Any]:
        """Run study stages sequentially up to 'audit', 'A', 'B', 'C', or 'D'."""
        order = ("audit", "A", "B", "C", "D")
        if until not in order:
            raise ValueError(f"until must be one of {order}, got {until!r}")
        audit_out = self.run_audit()
        if until == "audit":
            return audit_out

        cohorts = audit_out["cohorts"]
        motion_bank = load_mask_bank(self.shared_dir / "mask_bank.json")
        seed = int(self.study_cfg["seed"])
        active = list(self.study_cfg["candidates"])
        results: dict[str, Any] = {"audit": audit_out["audit"]}

        for rung_name in ("A", "B", "C", "D"):
            if not active:
                self.logger.warning("No candidates passed guardrails before rung %s; stopping.", rung_name)
                break
            res = self.run_rung(rung_name, active, seed, cohorts, motion_bank)
            results[rung_name] = res
            active = res["promoted"]
            if rung_name == until:
                break

        # If Rung D finished on seed 0, optionally run confirm_seeds and lock finalists.
        if until == "D" and active:
            confirm_seeds = list(self.study_cfg.get("confirm_seeds", []))
            all_seeds = [seed, *confirm_seeds]
            per_seed = {str(seed): results.get("D")}
            for cseed in confirm_seeds:
                per_seed[str(cseed)] = self.run_rung("D", active, int(cseed), cohorts, motion_bank)
            ref_name = str(self.study_cfg.get("reference", "J-only"))
            cand_summary: dict[str, Any] = {}
            for cname in active:
                scores_s = [float(per_seed[str(s)]["scores"][cname]["score"]) for s in all_seeds]
                cis_s = [per_seed[str(s)]["scores"][cname]["paired_ci95"] for s in all_seeds]
                issues_s = [per_seed[str(s)]["scores"][cname]["issues"] for s in all_seeds]
                cand_summary[cname] = {
                    "mean_e_geo": float(np.mean(scores_s)),
                    "std_e_geo": float(np.std(scores_s, ddof=1)) if len(scores_s) > 1 else None,
                    "eligible": all(not iss for iss in issues_s),
                    "beats_ref_all_seeds": all(ci[1] < 0.0 for ci in cis_s),
                }
            eligible_alts = [
                n for n in active
                if n != ref_name and cand_summary[n]["eligible"]
                and cand_summary[n]["mean_e_geo"] < 0.0
                and cand_summary[n]["beats_ref_all_seeds"]
            ]
            eligible_alts.sort(key=lambda n: cand_summary[n]["mean_e_geo"])
            winner = None
            if eligible_alts:
                best_geo = cand_summary[eligible_alts[0]]["mean_e_geo"]
                near = [n for n in eligible_alts if cand_summary[n]["mean_e_geo"] - best_geo <= math.log(1.02)]
                custom = self.study_cfg.get("custom_policies", {})
                def _complexity(n: str) -> int:
                    if n in LEGACY_POLICIES:
                        return 0
                    try:
                        w = resolve_policy(n, custom.get(n))
                    except ValueError:
                        return 0
                    return int(bool({"S", "B"} & set(w)))
                near.sort(key=lambda n: (_complexity(n), cand_summary[n]["mean_e_geo"], n))
                winner = near[0]
            permitted: dict[str, dict[str, dict[str, str]]] = {}
            for s in all_seeds:
                permitted[str(s)] = {}
                for cname in active:
                    ckpt = self.out_dir / f"seed{s}" / cname / "rung_D_flow" / "checkpoints" / "model.pt"
                    if ckpt.is_file():
                        permitted[str(s)][cname] = {"path": str(ckpt), "sha256": file_sha256(ckpt)}
            lock = {
                "study": self.study_cfg.get("study"),
                "reference": ref_name,
                "winner": winner,
                "status": "finalist geometry only" if winner else "no demonstrated winner",
                "finalists": active,
                "seeds": all_seeds,
                "candidate_summary": cand_summary,
                "permitted_test_checkpoints": permitted,
                "per_seed": per_seed,
                "locked": True,
            }
            _write_json(self.out_dir / "final_lock.json", lock)
            results["final_lock"] = lock
        return results

    def run_locked_test(self, candidate: str, seed: int) -> dict[str, Any]:
        """Strictly gated final test evaluation (only permitted after final_lock.json exists!)."""
        from datetime import datetime

        lock_path = self.out_dir / "final_lock.json"
        if not lock_path.is_file():
            raise PermissionError(
                f"Test evaluation blocked: {lock_path} does not exist. Complete Rung D and lock first."
            )
        lock = _read_json(lock_path)
        if candidate not in lock.get("finalists", []) or int(seed) not in [int(s) for s in lock.get("seeds", [])]:
            raise PermissionError(
                f"Candidate={candidate!r}, seed={seed} is not recorded in {lock_path}"
            )
        flow_dir = self.out_dir / f"seed{seed}" / candidate / "rung_D_flow"
        ckpt = flow_dir / "checkpoints" / "model.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Locked checkpoint not found: {ckpt}")
        pinned = lock.get("permitted_test_checkpoints", {}).get(str(seed), {}).get(candidate)
        if pinned is not None and file_sha256(ckpt) != pinned["sha256"]:
            raise ValueError(f"Locked checkpoint SHA-256 mismatch for {ckpt}")

        # Official SOKE test reference retains original GT face; neutral track reported alongside.
        ds_cfg = self.base_cfg["datasets"][self.primary_dataset]
        test_split = load_split(
            ds_cfg, "test", self.stats_dir,
            face_policy="full", fps_overrides=self.fps_overrides,
        )
        # Disjointness guard: ensure test IDs do not overlap train or val.
        dev_ids_set = {it["name"] for it in self.primary_train.inputs} | {it["name"] for it in self.primary_val.inputs}
        test_ids_set = {it["name"] for it in test_split.inputs}
        if dev_ids_set & test_ids_set:
            raise ValueError(f"Test split overlaps train/val IDs: {sorted(dev_ids_set & test_ids_set)[:5]}")

        audit_log = Path("results/test_access_log.jsonl")
        if audit_log.parent.is_dir():
            with audit_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "time": datetime.now().astimezone().isoformat(),
                    "event": "test_evaluation_started",
                    "method": "multimask_signrae",
                    "study": self.study_cfg.get("study"),
                    "dataset": self.primary_dataset,
                    "candidate": candidate,
                    "seed": int(seed),
                    "checkpoint_sha256": file_sha256(ckpt),
                }) + "\n")

        hp = self._candidate_hp(candidate)
        run_cfg = {
            "method": hp,
            "data": {"name": self.primary_dataset, **ds_cfg},
            "seed": int(seed),
        }
        test_dir = self.out_dir / "test" / f"seed{seed}" / candidate
        test_dir.mkdir(parents=True, exist_ok=True)
        model = Method(run_cfg, RunContext(test_dir, int(seed), self.logger))
        model.load_checkpoint(ckpt)
        preds = model.predict(test_split.inputs)
        corpus = test_split.name
        archive_keys = [(corpus + "/" + it["name"]).replace("/", "__") for it in test_split.inputs]
        archive_path = test_dir / "predictions_native.npz"
        np.savez_compressed(archive_path, **dict(zip(archive_keys, preds, strict=True)))

        refs = [np.asarray(test_split.targets[i], dtype=np.float32) for i in range(len(test_split))]
        fmetas = [test_split.frame_metadata(i) for i in range(len(test_split))]
        fps_list = [float(fm["effective_fps"]) for fm in fmetas]
        uniform_list = [is_uniform_native_clip(fm) for fm in fmetas]
        eval_keys = [f"{corpus}/{it['name']}" for it in test_split.inputs]

        madis_metrics = None
        if corpus == "how2sign":
            madis_split = load_split(
                ds_cfg, "test", self.stats_dir,
                face_policy="full", fps_overrides=self.fps_overrides, subsample_rule="madis",
            )
            madis_refs = [np.asarray(madis_split.targets[i], dtype=np.float32) for i in range(len(madis_split))]
            madis_metrics = evaluate_predictions(
                preds, madis_refs, self.fk, keys=eval_keys,
                fps_list=fps_list, is_uniform_list=uniform_list,
                expect_neutral_face=(self.face_policy == "neutral"),
                include_neutral_reference_track=False, corpus=corpus,
            )["metrics"]

        report = evaluate_predictions(
            preds, refs, self.fk, keys=eval_keys,
            fps_list=fps_list, is_uniform_list=uniform_list,
            expect_neutral_face=(self.face_policy == "neutral"),
            include_neutral_reference_track=True, corpus=corpus,
            madis_reference_metrics=madis_metrics,
        )
        report["checkpoint_sha256"] = file_sha256(ckpt)
        report["predictions_sha256"] = file_sha256(archive_path)
        _write_json(test_dir / "metrics.json", report)
        # Write SOKE/MaDiS/SignNMFlow/SEEL paper bundle compatible with v2/siclip.py & score-bt.
        from slp.data.soke_release import released_annotations
        _, ann_path = released_annotations(Path(ds_cfg["root"]), corpus, "test")
        bundle = {
            "paper": "https://arxiv.org/html/2411.17799v3#S4.SS1",
            "split": "test",
            "predictions_file": archive_path.name,
            "predictions_sha256": report["predictions_sha256"],
            "corpora": {
                corpus: {
                    "annotation_sha256": file_sha256(ann_path),
                    "official_clips": len(test_split),
                    "ids": archive_keys,
                    "source_ids": [it["name"] for it in test_split.inputs],
                    "geometry": report["metrics"],
                    "neutral_reference_geometry": report.get("neutral_reference_metrics"),
                    "madis_reference_geometry": madis_metrics,
                    "benchmarks": report["benchmarks"],
                    "soke_bt_bleu4": None,
                }
            },
        }
        _write_json(test_dir / "soke_table1.json", bundle)
        if audit_log.parent.is_dir():
            with audit_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "time": datetime.now().astimezone().isoformat(),
                    "event": "test_evaluation_completed",
                    "method": "multimask_signrae",
                    "study": self.study_cfg.get("study"),
                    "dataset": self.primary_dataset,
                    "candidate": candidate,
                    "seed": int(seed),
                    "metrics": report["metrics"],
                    "report": str((test_dir / "metrics.json").resolve()),
                }) + "\n")
        return report
