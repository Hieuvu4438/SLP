"""Single-worker, reproducible successive halving for Multi-Mask JEPA + RAE v2."""

import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import yaml

from ..method import save_inference
from ..soke_eval import sha256, write_json
from ..training import atomic_torch_save
from .audit import calibrate
from .back_translation import InternalBT, compare, verify_specs
from .data import CROP, SPLIT_SIZES, Source, cohort, index_splits, release_identity, upstream_parity
from .evaluate import GEO, HAND, DevelopmentEvaluator
from .masks import policy
from .optimize import FullDecoder, StudyTrainer, initialize
from .parity import verify
from .paper_eval import write_paper_bundle
from .probe import PROBE_WEIGHTS, latent_report, ridge_report
from .select import (generation_guards, macro_geo, paired_delta, promotion, rank_transfer,
                     representation_guards, weighted_log)

ROOT = Path(__file__).parent


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def config(path):
    defaults = yaml.safe_load((ROOT / "study.yaml").read_text())
    cfg = merge(defaults, yaml.safe_load(path.read_text()) if path else {})
    names = cfg["candidates"]
    if (len(names) != len(set(names)) or "J-only" not in names
            or (len(names) < 2 and not cfg.get("per_corpus_flow_updates"))
            or any(not n or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                "0123456789_-" for c in n) for n in names)):
        raise ValueError("Require unique safe candidate names including J-only")
    for name in names:
        policy(name, cfg["custom_policies"].get(name))
    if cfg["custom_policies"].get("J-only") is not None:
        raise ValueError("J-only must keep its reference policy")
    a, b, c, d = [cfg["rungs"][r] for r in "ABCD"]
    if not 1 <= a["ssl"] <= b["ssl"] <= c["ssl"] <= d["ssl"]:
        raise ValueError("SSL milestones must be positive and cumulative")
    if not (1 <= b["codec"] <= c["codec"] <= d["codec"] and
            1 <= b["flow"] <= c["flow"] <= d["flow"]):
        raise ValueError("Codec and flow budgets must be positive and nondecreasing")
    if not 1 <= cfg["teacher_anchor"] <= a["ssl"]:
        raise ValueError("Teacher anchor must occur at or before rung A")
    seeds = [cfg["seed"], *cfg["confirm_seeds"]]
    if len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    return cfg


def hash_value(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def read_json(p):
    return json.loads(p.read_text())


def freeze(path, payload):
    if path.exists():
        if hash_value(read_json(path)) != hash_value(payload):
            raise ValueError(f"Study provenance changed: {path}")
    else:
        write_json(path, payload)
    return sha256(path)


def interval_grid(budget, interval):
    if min(budget, interval) < 1:
        raise ValueError("Positive stage budget and interval required")
    return sorted({*range(interval, budget + 1, interval), budget})


def segmentation_label(name, weights):
    return name + "_event" if {"S", "B"}.intersection(weights) else name


class Study:
    def __init__(self, args):
        self.cfg = cfg = config(args.config)
        self.output = args.output.resolve()
        self.soke_root = args.soke_root
        self.packed = args.packed
        self.assets = release_identity(self.soke_root)
        hp = yaml.safe_load((ROOT.parent / "config.yaml").read_text())["method"]
        hp = merge(hp, cfg["method"])
        hp["smplx_dir"] = str((args.soke_root / "deps/smpl_models").resolve())
        hp["soke_stats"] = str((args.soke_root / "deps/stats").resolve())
        hp["v2"] = {"study": cfg["study"], "part_matched_R": cfg.get("part_matched_R", False)}
        hp["corpora"] = cfg["corpora"]
        hp["flow"]["heun_steps"] = cfg["full_heun_steps"]
        hp["stages"]["c1"]["steps"] = cfg["rungs"]["D"]["ssl"]
        hp["stages"]["c2"]["steps"] = cfg["rungs"]["D"]["codec"]
        hp["stages"]["c4"]["steps"] = cfg["rungs"]["D"]["flow"]
        hp["stages"]["length"]["steps"] = cfg["length_updates"]
        hp["stages"]["c3"]["steps"] = cfg["refine_updates"]
        if args.device:
            hp["device"] = args.device
        if hp["device"] == "auto":
            hp["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        if hp["fps"] != 25 or hp["min_frames"] != CROP["lo"] or hp["max_frames"] != CROP["hi"]:
            raise ValueError("v2 PHOENIX timebase and benchmark bounds are fixed")
        for opt in hp["stages"].values():
            opt["warmup"] = min(opt["warmup"], opt["steps"])
        hp["v2"]["data_scope"] = list(cfg["corpora"])
        hp["v2"]["inference_fps_by_language"] = {"de_DGS": 25., "en_ASL": 24.}
        if "csl" in cfg["corpora"]:
            hp["v2"]["inference_fps_by_language"]["zh_CSL"] = args.csl_fps
        code = {str(path.relative_to(ROOT.parent)): sha256(path)
                for path in sorted(ROOT.parent.rglob("*.py")) if "docs" not in path.parts}
        self.provenance = freeze(self.output / "recipe.json", {
            "study": cfg, "hparams": hp, "soke": self.assets, "source_files": code,
            "selection_score": GEO, "probe_score": PROBE_WEIGHTS,
            "segmentation_mode": "S_event/B_event; no linguistic boundary claim",
        })
        self.data, exclusions = index_splits(cfg["corpora"], args.packed, args.soke_root/"deps/stats",
                                            args.csl_fps)
        train, val = self.data["train"], self.data["val"]
        n_train, n_val = (sum(c.item["src"] == "phoenix" for c in rows) for rows in (train, val))
        if "phoenix" in cfg["corpora"] and (n_train, n_val) != SPLIT_SIZES["phoenix"][:2]:
            raise ValueError(f"Expected the full PHOENIX train/development cohort, got {(n_train, n_val)}")
        self.val_all = val
        self.bt_specs = cfg.get("internal_bt")
        if self.bt_specs is not None:
            verify_specs(self.bt_specs, train)
        self.screen = cohort(val, cfg["screen_clips_per_corpus"], cfg["seed"], "evaluation")
        selected = {c.key for c in self.screen}
        self.confirm = [c for c in val if c.key not in selected] if cfg["holdout_confirm"] else val
        if not self.confirm:
            raise ValueError("The held-out confirmation cohort is empty")
        self.probe_train = cohort(train, cfg["probe_train_per_corpus"], cfg["seed"], "probe-train")
        self.check_dev = cohort(self.screen, cfg["checkpoint_eval_clips_per_corpus"],
                                cfg["seed"], "downstream-checkpoints")
        fixture_clips = [c for split in ("train", "val") for c in
                         cohort(self.data[split], 3, cfg["seed"], "native-loader-parity")]
        parity = upstream_parity(fixture_clips, args.soke_root, args.raw_root)
        self.manifest = freeze(self.output / "manifest.json", {
            "train": [c.manifest() for c in train], "val": [c.manifest() for c in val],
            "exclusions": exclusions, "screen": [c.key for c in self.screen],
            "confirm": [c.key for c in self.confirm], "checkpoints_dev": [c.key for c in self.check_dev],
            "probe_train": [c.key for c in self.probe_train], "upstream_native_fixture_parity": parity,
            "cadence": {"phoenix": "RWTH native 25 fps", "csl_fps_verified_input": args.csl_fps,
                        "how2sign": "pinned SOKE frame selections + source timestamps"},
        })
        self.hp = hp
        self.cache = OrderedDict()
        self.shared = self.output / "shared"
        self.shared.mkdir(exist_ok=True)
        self.identity = {"recipe": self.provenance, "manifest": self.manifest}
        self.trainer = None
        self.ssl_source = self.clean_source = self.dev_ssl = self.dev_clean = None
        self.scorer = None

    def prepare(self, seed):
        cfg = self.cfg
        self.trainer = StudyTrainer(self.hp, self.output, seed)
        train, dev = self.data["train"], self.data["val"]
        t = self.trainer
        self.ssl_source = Source(train, t.hand_mean, t.hp, crops=t.hp["crop_lengths"], cache=self.cache)
        self.dev_ssl = Source(dev, t.hand_mean, t.hp, crops=t.hp["crop_lengths"], cache=self.cache)
        self.clean_source = Source(train, t.hand_mean, t.hp, paired=True, cache=self.cache)
        self.dev_clean = Source(dev, t.hand_mean, t.hp, paired=True, cache=self.cache)
        shared_stats = self.shared / "pose_stats.pt"
        if shared_stats.exists():
            state = torch.load(shared_stats, weights_only=True, map_location="cpu")
            if state["identity"] != self.identity:
                raise ValueError("Pose normalizer belongs to a different study")
            t.pose_stats.load_state_dict(state["model"])
        else:
            t.pose_stats_for(self.ssl_source, train)
            atomic_torch_save({"identity": self.identity, "model": t.pose_stats.state_dict()},
                              shared_stats)
        parity_file = self.shared / "parity.json"
        if not parity_file.exists():
            write_json(parity_file, verify(t, self.ssl_source, train, dev, self.soke_root))
        audit_file = self.shared / "mask_audit.json"
        if audit_file.exists():
            state = read_json(audit_file)
            if state["identity"] != self.identity:
                raise ValueError("Mask bank belongs to a different study")
            t.audit = state
        else:
            original = t.seed
            t.seed = cfg["seed"]
            t.audit = calibrate(t, self.ssl_source, train, cfg["audit_train_per_corpus"], cfg["audit_draws"])
            t.seed = original
            write_json(audit_file, t.audit | {"identity": self.identity})

    def probe(self, teacher, path):
        if path.exists():
            return read_json(path)
        report = ridge_report(self.trainer, teacher, self.clean_source, self.probe_train, self.screen,
                              ridge=self.cfg["ridge_lambda"])
        write_json(path, report)
        return report

    def train_ssl(self, candidate, stop):
        trainer, cfg = self.trainer, self.cfg
        weight = policy(candidate, cfg["custom_policies"].get(candidate))
        parent = self.output / f"seed{trainer.seed}" / candidate
        stage = parent / "ssl"
        model = initialize(trainer.seed, trainer.learner)
        budgets = [r["ssl"] for r in cfg["rungs"].values()]
        steps = set(cfg["ssl_snapshots"]) | set(budgets) | {cfg["teacher_anchor"]}
        snapshot = trainer.optimize(
            "SSL", model, self.ssl_source, stop, self.hp["stages"]["c1"], stage,
            self.identity | {"weights": weight}, seed_offset=0, weights=weight,
            snapshots=[s for s in steps if 1 <= s <= stop], checkpoint_every=cfg.get("ssl_checkpoint_every", 2000))
        result = {}
        probe_steps = sorted(
            {s for s in cfg["ssl_snapshots"] if cfg["teacher_anchor"] <= s <= stop}
            | {cfg["teacher_anchor"], stop}
        )
        for step in probe_steps:
            path = stage / f"step{step:06d}.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
            result[step] = self.probe(model.teacher, stage / f"probe{step:06d}.json")
            fixed = stage / f"fixed_bank{step:06d}.json"
            if not fixed.exists():
                write_json(fixed, trainer.fixed_bank(model, self.dev_ssl, self.check_dev))
        return snapshot, result

    def teacher(self, path):
        trainer = self.trainer
        state = torch.load(path, weights_only=True, map_location="cpu")
        if any(state["identity"].get(k) != value for k, value in self.identity.items()):
            raise ValueError(f"Teacher does not belong to this study: {path}")
        model = trainer.learner()
        model.load_state_dict(state["model"])
        return model.teacher.eval()

    def full_h(self, candidate, teacher_path, updates, rung):
        t = self.trainer
        directory = self.output / f"seed{t.seed}" / candidate / rung / "full"
        report_path = directory / "dev.json"
        if report_path.exists():
            return read_json(report_path)
        model = initialize(t.seed + 100, lambda: FullDecoder(
            self.teacher(teacher_path), t.geometry.distances, self.hp["codec"]["decoder"]).to(t.device))
        opts = self.hp["stages"]["c2"] | {"steps": updates, "warmup": min(updates, 200)}
        t.optimize("FULL", model, self.clean_source, updates, opts, directory,
                   self.identity | {"teacher_sha256": sha256(teacher_path)}, seed_offset=100)
        result = self.evaluator().oracle(model, self.screen)
        write_json(report_path, result)
        return result

    def evaluator(self):
        if self.scorer is None:
            bt = InternalBT(self.bt_specs, self.trainer.device) if self.bt_specs is not None else None
            self.scorer = DevelopmentEvaluator(self.trainer, self.dev_clean, bt=bt)
        return self.scorer

    def duration(self, *, directory=None, identity=None):
        t = self.trainer
        cfg = self.cfg
        if directory is None:
            directory = self.output / f"seed{t.seed}" / "length"
        if identity is None:
            identity = self.identity
        schedule = self.hp["stages"]["length"]
        model = initialize(t.seed + 200, lambda: t.make_duration(self.data["train"]))
        opts = interval_grid(cfg["length_updates"], cfg["length_eval_every"])

        @torch.no_grad()
        def validate(m, step):
            errors = []
            for cpu in self.dev_clean.sequential(self.screen, metadata_only=True):
                tokens, mask, language = t.text_for(cpu.items)
                predicted = m.lengths(tokens, mask, language, 400, 40).cpu().numpy()
                for p, n, item in zip(predicted, cpu.lengths.tolist(), cpu.items, strict=True):
                    errors.append(abs(p - n) / item["nominal_fps"])
            row = {"step": step, "mae_seconds": float(np.mean(errors))}
            write_json(directory / f"dev{step:06d}.json", row)
            return row

        t.optimize("LENGTH", model, self.clean_source, cfg["length_updates"], schedule, directory,
                   identity, seed_offset=200, snapshots=opts,
                   checkpoint_every=cfg["length_eval_every"], callback=validate)
        best = min((read_json(directory / f"dev{s:06d}.json") for s in opts),
                   key=lambda row: (row["mae_seconds"], row["step"]))
        path = directory / f"step{best['step']:06d}.pt"
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        model.eval().requires_grad_(False)
        t.duration = model
        return path

    def codec(self, candidate, directory, teacher_path, budget):
        t, cfg = self.trainer, self.cfg
        model = initialize(t.seed + 300, lambda: t.make_codec(self.teacher(teacher_path)))
        parent = directory / "codec"
        ident = self.identity | {"teacher_sha256": sha256(teacher_path), "candidate": candidate}
        opts = self.hp["stages"]["c2"]
        points = interval_grid(budget, cfg["codec_eval_every"])
        # Checkpoint ranking within an arm uses the same public weights; the denominator
        # is constant over that arm's snapshots. Cohort excludes the final confirmation.
        baseline = {"corpus_metrics": {
            c.item["src"]: dict.fromkeys(GEO, 1) for c in self.check_dev}}

        def validate(m, step):
            report = self.evaluator().oracle(m, self.check_dev, details=False)
            value = macro_geo(report, baseline)
            write_json(parent / f"dev{step:06d}.json", report | {"step": step, "score": value})
            return {"score": value}

        picked = self.optimized_checkpoints(
            "CODEC", model, parent, opts, points, ident, cfg["codec_patience"],
            seed_offset=300, checkpoint_every=cfg["codec_eval_every"], callback=validate)
        t.codec = model
        return picked

    def optimized_checkpoints(self, stage, model, parent, opts, points, ident, patience, **kwargs):
        t = self.trainer
        best = None
        stale = 0
        for step in points:
            t.optimize(stage, model, self.clean_source, step, opts, parent, ident, **kwargs)
            row = read_json(parent / f"dev{step:06d}.json")
            if best is None or row["score"] < best["score"]:
                best, stale = row, 0
            elif step >= self.cfg["min_stage_early_stop"]:
                stale += 1
            if patience and stale >= patience:
                break
        path = parent / f"step{best['step']:06d}.pt"
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        model.eval()
        return path

    @torch.no_grad()
    def flow_mse(self, model, latent):
        t = self.trainer
        rng = torch.Generator(device=t.device).manual_seed(self.cfg["seed"] + 900)
        total, n = 0., 0
        for cpu in self.dev_clean.sequential(self.check_dev, metadata_only=True):
            with t.autocast():
                loss, _ = t.objective_v2("FLOW", model, cpu, self.dev_clean, rng, None,
                                         latents=latent, fixed=True)
            batch = len(cpu.items)
            total += float(loss) * batch
            n += batch
        return total / n

    def flow(self, directory, budget, latent, identity, *, rung):
        t = self.trainer
        points = interval_grid(budget, self.cfg["flow_eval_every"])
        model = initialize(t.seed + 400, t.make_flow)
        t.flow = model
        parent = directory / "flow"
        base = {"corpus_metrics": {c.item["src"]: dict.fromkeys(GEO, 1)
                                               for c in self.check_dev}}

        def validate(m, step):
            report = self.evaluator().generated(self.check_dev, self.cfg["cheap_heun_steps"],
                                                 details=False)
            value = macro_geo(report, base)
            mse = self.flow_mse(m, latent)
            write_json(parent / f"dev{step:06d}.json", report |
                       {"step": step, "score": value, "fixed_noise_mse": mse})
            return {"score": value, "fixed_noise_mse": mse}

        path = self.optimized_checkpoints(
            "FLOW", model, parent, self.hp["stages"]["c4"], points, identity,
            self.cfg["flow_patience"], seed_offset=400,
            checkpoint_every=self.cfg["flow_eval_every"], callback=validate, latents=latent)
        if rung == "B" or self.cfg["cheap_heun_steps"] == self.cfg["full_heun_steps"]:
            return path
        options = [read_json(parent / f"dev{s:06d}.json") for s in points
                   if (parent / f"dev{s:06d}.json").is_file()]
        options.sort(key=lambda row: (row["score"], row["step"]))
        # The expensive sampler confirms only a fixed shortlist from the cheap generation scores.
        rows = []
        for option in options[:3]:
            step = option["step"]
            point = parent / f"step{step:06d}.pt"
            cache = parent / f"heun_full_dev{step:06d}.json"
            if cache.exists():
                rows.append(read_json(cache))
                continue
            model.load_state_dict(torch.load(point, weights_only=True, map_location="cpu")["model"])
            full = self.evaluator().generated(self.check_dev, self.cfg["full_heun_steps"],
                                              details=False)
            row = {"score": macro_geo(full, base), "step": step, "metrics": full["metrics"],
                   "sampler": full["sampler"], "checkpoint_sha256": sha256(point)}
            write_json(cache, row)
            rows.append(row)
        best = min(rows, key=lambda row: (row["score"], row["step"]))
        path = parent / f"step{best['step']:06d}.pt"
        if sha256(path) != best["checkpoint_sha256"]:
            raise ValueError("Full-sampler flow checkpoint mismatches cached score")
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        return path

    def refine(self, path, codec, provenance):
        """Train a decoder-only variant, retaining it only on matched generation and oracle."""
        t, cfg = self.trainer, self.cfg
        evaluator = self.evaluator()
        model = copy.deepcopy(codec)
        model.decoder.requires_grad_(True)
        options = self.hp["stages"]["c3"]
        steps = cfg["refine_updates"]
        original = t.codec
        short = cfg["cheap_heun_steps"]
        module = t.optimize("REFINE", model, self.clean_source, steps, options, path,
                            provenance, seed_offset=500)
        model.requires_grad_(False).eval()
        baseline = evaluator.generated(self.check_dev, short, details=False)
        oracle_base = evaluator.oracle(codec, self.check_dev, details=False)
        t.codec = model
        try:
            refined = evaluator.generated(self.check_dev, short, details=False)
            oracle = evaluator.oracle(model, self.check_dev, details=False)
        finally:
            t.codec = original
        geo = macro_geo(refined, baseline)
        oracle_geo = macro_geo(oracle, oracle_base)
        hand_improvement = refined["metrics"][HAND] <= baseline["metrics"][HAND]
        keep = geo < 0 and oracle_geo <= np.log(1.02) and hand_improvement
        if keep:
            t.codec = model
        return {"used": bool(keep), "predicted_delta_e_geo": geo, "oracle_delta_e_geo": oracle_geo,
                "decoder_variant_sha256": sha256(module), "input_flow_sha256": provenance["flow_sha256"]}

    def branch(self, name, rung, limits, teacher_path, length_path):
        t = self.trainer
        path = self.output / f"seed{t.seed}" / name / rung
        report = path / "result.json"
        if report.exists():
            return read_json(report)
        started = time.monotonic()
        trainer_identity = self.identity | {"teacher_sha256": sha256(teacher_path),
                                            "duration_sha256": sha256(length_path)}
        space_path = path.parent / "spaces" / trainer_identity["teacher_sha256"][:20]
        codec_path = self.codec(name, space_path, teacher_path, limits["codec"])
        codec = t.codec
        codec_id = trainer_identity | {"codec_sha256": sha256(codec_path)}
        flow_space = space_path / ("latent_" + codec_id["codec_sha256"][:20])
        flow_space.mkdir(parents=True, exist_ok=True)
        latent = t.latent_cache(codec, self.clean_source, self.data["train"], self.val_all,
                               flow_space / "latent_cache.pt", codec_id)
        spectrum_file = flow_space / "spectrum.json"
        if not spectrum_file.exists():
            write_json(spectrum_file, latent_report(codec, latent, self.probe_train, self.val_all))
        check_codec = self.evaluator().oracle(codec, self.check_dev, details=False)
        flow_path = self.flow(flow_space, limits["flow"], latent, codec_id, rung=rung)
        del latent
        refinement = None
        if rung == "D" and self.cfg["refine_updates"]:
            refinement = self.refine(path / "refine", codec, codec_id | {"flow_sha256": sha256(flow_path)})
            codec = t.codec
        check_flow = read_json(flow_path.parent / f"dev{int(flow_path.stem[4:]):06d}.json")
        clips = self.screen if rung == "B" else self.confirm if rung == "C" else self.val_all
        cheap = self.cfg["cheap_heun_steps"]
        full = cheap if rung == "B" else self.cfg["full_heun_steps"]
        evaluator = self.evaluator()
        path.mkdir(parents=True, exist_ok=True)
        native = path / "predictions_native.npz" if rung == "D" else None
        result = evaluator.generated(clips, full, semantic=True, prediction_file=native)
        if native is not None:
            write_paper_bundle(path, native, result, clips, self.packed)
        short = evaluator.generated(clips, cheap, details=False) if cheap != full else result
        oracle_clips = self.screen
        oracle = evaluator.oracle(codec, oracle_clips)
        aligned = evaluator.generated(oracle_clips, cheap, length_mode="oracle")
        shuffled = evaluator.generated(oracle_clips, cheap, length_mode="oracle",
                                       shuffle_seed=self.cfg["seed"])
        observed = {key for key, donor in shuffled["caption_donor"].items()
                    if donor != key}
        gap = paired_delta({k: shuffled["per_clip"][k] for k in observed},
                           {k: aligned["per_clip"][k] for k in observed}, {HAND: 1},
                           seed=self.cfg["seed"], draws=self.cfg["bootstrap_draws"], score="raw")
        gap["changed_caption_fraction"] = shuffled["changed_caption_fraction"]
        t.identity = codec_id | {"flow_sha256": sha256(flow_path)}
        path.mkdir(parents=True, exist_ok=True)
        save_inference(t, path / "model.pt")
        payload = dict(predicted=result, cheap=short, oracle=oracle, oracle_length=aligned,
                       shuffled=shuffled, shuffle_gap=gap, checkpoint_codec=check_codec,
                       checkpoint_flow=check_flow, checkpoint=str(path/"model.pt"),
                       checkpoints={k: {"path": str(p), "sha256": sha256(p)} for k, p in (
                           ("teacher", teacher_path), ("codec", codec_path), ("flow", flow_path),
                           ("length", length_path), ("model", path / "model.pt"))},
                       wall_seconds=time.monotonic() - started,
                       geometry_provisional=self.bt_specs is None,
                       refinement=refinement, latent_spectrum=str(spectrum_file))
        write_json(report, payload)
        return payload

    def rung(self, name, active, *, seed):
        cfg = self.cfg
        seed_path = self.output / f"seed{seed}"
        report_path = seed_path / f"rung_{name}.json"
        if report_path.exists():
            result = read_json(report_path)
            if result["active"] != active:
                raise ValueError(f"Persisted rung has a different cohort of candidates: {name}")
            return result
        t, limits = self.trainer, cfg["rungs"][name]
        seed_path.mkdir(parents=True, exist_ok=True)
        random_model = initialize(seed, t.encoder).to(t.device).eval()
        random = self.probe(random_model, seed_path / "random_probe.json")
        del random_model
        probes = {}
        for candidate in active:
            _, probes[candidate] = self.train_ssl(candidate, limits["ssl"])
        anchor = cfg["teacher_anchor"]
        rows = {}
        branches = {}
        length = self.duration() if name != "A" else None
        for candidate in active:
            scores = {}
            for step, probe in probes[candidate].items():
                ref = probes["J-only"][step]
                issues = representation_guards(probe, ref, random)
                scores[step] = (weighted_log(probe["metrics"], ref["metrics"], PROBE_WEIGHTS),
                                issues)
            current = limits["ssl"]
            selected_step = min(scores, key=lambda s: (bool(scores[s][1]), scores[s][0], -s))
            if not scores[current][1] and scores[current][0] <= scores[selected_step][0] + np.log(1.02):
                selected_step = current
            teacher_path = seed_path / candidate / "ssl" / f"step{selected_step:06d}.pt"
            score, issues = scores[selected_step]
            probe_ci = paired_delta(probes[candidate][selected_step]["clips"],
                                    probes["J-only"][selected_step]["clips"], PROBE_WEIGHTS,
                                    seed=cfg["seed"], draws=cfg["bootstrap_draws"])
            record = {"score": score, "probe_score": score, "issues": issues.copy(),
                      "teacher_step": selected_step, "teacher_sha256": sha256(teacher_path),
                      "candidate_label": segmentation_label(candidate, policy(
                          candidate, cfg["custom_policies"].get(candidate))),
                      "probe_ci95": probe_ci["ci95"], "teacher_choices": scores,
                      "anchor_step": anchor}
            if not issues and name == "A":
                full = self.full_h(candidate, teacher_path, limits["full"], name)
                record["full_h_oracle"] = full["metrics"]
                record["paired_ci95"] = probe_ci["ci95"]
            elif not issues:
                if candidate != "J-only" and "J-only" not in branches:
                    raise ValueError("J-only baseline collapsed. Recalibrate the common recipe.")
                b = self.branch(candidate, name, limits, teacher_path, length)
                branches[candidate] = b
                ref = branches["J-only"]["predicted"]
                pred = b["predicted"]
                record["issues"] += generation_guards(pred, ref, b["shuffle_gap"])
                if self.bt_specs is not None:
                    bt = compare(pred["internal_bt"], ref["internal_bt"], cfg["bootstrap_draws"], cfg["seed"])
                    record["internal_bt_delta"] = bt
                    for corpus, delta in bt.items():
                        if delta["delta_bleu4"] < -1:
                            record["issues"].append(f"{corpus} internal BLEU below reference minus one")
                result = paired_delta(pred["per_clip"], ref["per_clip"], GEO, seed=cfg["seed"],
                                      draws=cfg["bootstrap_draws"])
                raw_intervals = {
                    key: paired_delta(pred["per_clip"], ref["per_clip"], {key: 1.0},
                                      seed=cfg["seed"], draws=cfg["bootstrap_draws"], score="raw")
                    for key in pred["metrics"]
                }
                record.update(score=macro_geo(pred, ref), paired_ci95=result["ci95"],
                              paired_raw_metrics=raw_intervals,
                              predicted=pred["metrics"], shuffle_gap=b["shuffle_gap"],
                              checkpoint=b["checkpoint"], elapsed_seconds=b["wall_seconds"],
                              cheap_score=macro_geo(b["cheap"], branches["J-only"]["cheap"]))
            rows[candidate] = record
        proxy = {n: r["probe_score"] for n, r in rows.items() if n in branches}
        actual = {n: rows[n]["score"] for n in branches}
        transfer = rank_transfer(proxy, actual)
        keep = limits["keep"]
        if name == "B" and transfer["spearman"] is not None and transfer["spearman"] < .5:
            keep = max(keep, 3)
        promoted = promotion(rows, keep, ("J-only", "C0") if name == "A" else ("J-only",),
                             rescue=name in ("B", "C"))
        if "J-only" not in promoted and "J-only" in branches:
            # A finite failing J stays measurable as a matched control, never as a winner.
            promoted.insert(0, "J-only")
        rescued = None
        if name == "B" and promoted == ["J-only"]:
            # An inconclusive shuffle CI at 8k can gain power at 20k. Other guards remain binding.
            possible = [c for c, row in rows.items() if c != "J-only"
                        and row["issues"] == ["no paired positive true-caption advantage"]
                        and row["shuffle_gap"]["delta"] > 0]
            if possible:
                rescued = min(possible, key=lambda c: (rows[c]["score"], c))
                promoted.append(rescued)
        for row in rows.values():
            row["relative_improvement_pct"] = float(100 * (1 - np.exp(row["score"])))
        result = {"rung": name, "seed": seed, "active": active, "candidates": rows,
                  "promoted": promoted, "proxy_to_generation": transfer,
                  "rescued_inconclusive_caption_ci": rescued,
                  "cheap_to_full_sampler": rank_transfer(
                      {n: rows[n]["cheap_score"] for n in branches}, actual),
                  "decisions": {n: {"status": "promoted" if n in promoted else "stopped",
                                    "reason": rows[n]["issues"] or [
                                        "selected by fixed dev score and protected controls" if n in promoted
                                        else "outside capped promotion budget"]}
                                for n in active}}
        write_json(report_path, result)
        return result

    def execute(self, until):
        seed = self.cfg["seed"]
        self.prepare(seed)
        print("Audit ready; starting staged search", flush=True)
        if until == "audit":
            return {"phase": "audit", "audit": str(self.shared / "mask_audit.json")}
        active = self.cfg["candidates"]
        # Always evaluate J first to materialize the same-budget denominator.
        active = ["J-only", *[n for n in active if n != "J-only"]]
        for rung in "ABCD":
            minimum = 1 if self.cfg.get("finish_reference") else 2
            if len(active) < minimum and rung != "A":
                return {"phase": rung, "status": "no winner", "reason": "insufficient healthy arms"}
            print(f"Rung {rung}; seed={seed}; active={','.join(active)}", flush=True)
            result = self.rung(rung, active, seed=seed)
            if rung == until and rung != "D":
                return result
            if rung != "D":
                active = result["promoted"]
                active = sorted(active, key=lambda n: n != "J-only")
        self.scorer = None
        repeats = [result]
        for extra in self.cfg["confirm_seeds"]:
            self.prepare(extra)
            repeats.append(self.rung("D", active, seed=extra))
            self.scorer = None
        return self.lock(repeats, active)

    def lock(self, repeats, active):
        rows = {}
        for name in active:
            records = [r["candidates"][name] for r in repeats]
            scores = [r["score"] for r in records]
            rows[name] = {"mean_e_geo": float(np.mean(scores)), "std_e_geo": float(np.std(
                scores, ddof=1)) if len(scores) > 1 else None, "seeds": {
                    str(r["seed"]): rec for r, rec in zip(repeats, records, strict=True)},
                    "eligible": all(not rec["issues"] for rec in records)}
        alternatives = [
            name for name in active if name != "J-only" and rows[name]["eligible"]
            and rows[name]["mean_e_geo"] < 0
            and all(r["paired_ci95"][1] < 0 for r in rows[name]["seeds"].values())
        ]
        alternatives.sort(key=lambda name: rows[name]["mean_e_geo"])
        winner = None
        if alternatives:
            best_score = rows[alternatives[0]]["mean_e_geo"]
            near_best = [n for n in alternatives
                         if rows[n]["mean_e_geo"] - best_score <= np.log(1.02)]
            custom = self.cfg.get("custom_policies", {})
            # Within 2% relative score, prefer simpler policies without event boundaries (S/B).
            def complexity(name):
                try:
                    w = policy(name, custom.get(name))
                except KeyError:
                    return 0
                return int(bool({"S", "B"} & set(w)))
            near_best.sort(key=lambda n: (complexity(n), rows[n]["mean_e_geo"], n))
            winner = near_best[0]
        corpora = self.cfg.get("corpora", ["phoenix"])
        locked = {"identity": self.identity, "seed_count": len(repeats),
                  "status": ("finalist geometry with internal BT" if self.cfg.get("internal_bt")
                             else "finalist geometry only") if winner else "no demonstrated winner",
                  "winner": winner, "reference": "J-only", "candidates": rows,
                  "selection_inputs": "development only",
                  "soke_bt_bleu4": None,
                  "prior_test_access": ("legacy seed17 already observed"
                                        if "phoenix" in corpora else "none")}
        if self.cfg.get("test_d_finalists"):
            # Preregister descriptive test for every completed D arm even without a dev winner.
            locked["permitted_test_checkpoints"] = {
                str(run["seed"]): {
                    a: {"path": row["checkpoint"], "sha256": sha256(Path(row["checkpoint"]))}
                    for a, row in run["candidates"].items() if "checkpoint" in row
                } for run in repeats}
        elif winner:
            locked["permitted_test_checkpoints"] = {
                str(run["seed"]): {
                    a: {"path": run["candidates"][a]["checkpoint"],
                        "sha256": sha256(Path(run["candidates"][a]["checkpoint"]))}
                    for a in ("J-only", winner)
                } for run in repeats}
        freeze(self.output / "final_lock.json", locked)
        return locked
