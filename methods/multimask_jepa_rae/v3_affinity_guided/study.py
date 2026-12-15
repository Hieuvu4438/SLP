"""Affinity-guided multi-mask study for Method C (protocol 07 §4-§9, §11).

Stages (single worker, resumable, every artifact keyed by the frozen recipe and manifest):

* ``audit``  (A0)  pose normalizer, SOKE loader parity, R severity bank calibrated on equal
  core-mixture draws, family-law audit (``mask_audit.parquet``), optional extension sidecars.
* ``reference`` (A1a)  REF5 = J/H/C_h/W/T at 20% each, trained to the 12k cap on the 80k schedule;
  per-checkpoint health (ridge probe, fixed bank), fitted proxies, per-family gradients on the
  paired B/B' bank, exact TAG lookaheads, direct group checks, then the locked priority table.
* ``A``  (A1-A4)  8k fixed-step pilots: singles J,H,C_h,W,T,R; pairs JT,HC,HW,P-best,P-discord;
  triples HCT,HWT (+ adaptive); 0-1 quad (+ optional C0).  Each: probes, Full-H 1k, compact
  codec 4k, fresh latent flow 8k, generation on dev_screen with predicted duration and Heun25,
  oracle-length and caption-shuffle diagnostics.  Transfer table and signal validity follow.
* ``B``, ``C``, ``D``  promoted runs with required controls at 20k/40k/80k SSL (same 80k
  schedule, resumed), fresh downstream per teacher, D on dev_confirm with seeds 17/29/43,
  then a v2-compatible ``final_lock.json``.  The test split is never touched here.

Model code, losses, optimizer, evaluator and selection score are the locked v2 ones; only the
mask sampler is replaced (``AffinityTrainer``).
"""

import csv
import json
import math
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence

from ..method import save_inference
from ..pose import PARTS
from ..soke_eval import sha256, write_json
from ..training import atomic_torch_save
from ..v2_controlled_native25 import masks as v2masks
from ..v2_controlled_native25.audit import calibrate as v2_calibrate
from ..v2_controlled_native25.audit import metadata_window, motion_tracks, observed_patches
from ..v2_controlled_native25.back_translation import compare, verify_specs
from ..v2_controlled_native25.data import CROP, Source, cohort, index_splits, release_identity, upstream_parity
from ..v2_controlled_native25.evaluate import GEO, HAND
from ..flow import flow_training_pair, velocity_loss
from ..v2_controlled_native25.optimize import StudyTrainer, frame_intervals, initialize
from ..v2_controlled_native25.paper_eval import write_paper_bundle
from ..v2_controlled_native25.parity import verify
from ..v2_controlled_native25.probe import PROBE_WEIGHTS, latent_report
from ..v2_controlled_native25.select import (generation_guards, macro_geo, paired_delta, rank_transfer,
                         representation_guards, weighted_log)
from ..v2_controlled_native25.study import Study, freeze, merge, read_json
from . import (analysis, boundaries, extensions, mask_audit, measure, proxies, ranking, relations,
               tracks, transfer)
from . import families as fam
from . import sidecar as side
from .affinity import array, jsonable, relative_change
from .track_runs import TrackRuns

ROOT = Path(__file__).parent
LEGACY = (set(v2masks.FAMILIES) | {"C_hand"}) - set(fam.ORDER)  # S, B, S0, B0, E(T), C, C_hand
FIXED = (*fam.CORE, fam.BASELINE)  # fixed dev bank families (diagnostic only)
NEEDS_SIDECAR = {"Mj", "KA", "KB", "K0A", "K0B", "Gnear"}
SAFE = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def config(path, *, overrides=None):
    defaults = yaml.safe_load((ROOT / "study.yaml").read_text())
    cfg = merge(merge(defaults, overrides or {}), yaml.safe_load(Path(path).read_text()) if path else {})
    a, b, c, d = (cfg["rungs"][r] for r in "ABCD")
    if not 1 <= a["ssl"] <= b["ssl"] <= c["ssl"] <= d["ssl"]:
        raise ValueError("SSL budgets must be positive and cumulative on one schedule")
    if not (1 <= a["codec"] <= b["codec"] <= c["codec"] <= d["codec"]
            and 1 <= a["flow"] <= b["flow"] <= c["flow"] <= d["flow"]):
        raise ValueError("Codec and flow budgets must be positive and nondecreasing")
    ref = cfg["reference"]
    if sorted(ref["checkpoints"]) != ref["checkpoints"] or ref["checkpoints"][-1] != ref["cap"]:
        raise ValueError("Reference checkpoints must be sorted and end at the reference cap")
    if ref["cap"] > d["ssl"]:
        raise ValueError("The reference runs on the same 80k schedule")
    aff = cfg["affinity"]
    for key in ("finite_tag_steps", "same_batch_steps"):
        if not set(aff[key]) <= set(ref["checkpoints"]):
            raise ValueError(f"{key} must be reference checkpoints")
    if max(aff["finite_tag_batches"], aff["same_batch_batches"]) > aff["paired_batches"]:
        raise ValueError("Finite TAG uses a subset of the paired bank")
    seeds = [cfg["seed"], *cfg["confirm_seeds"]]
    if len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    if not cfg["holdout_confirm"]:
        raise ValueError("Protocol 07 separates dev_screen and dev_confirm")
    for name, weights in cfg["custom_policies"].items():
        if not name or set(name) - SAFE or name in fam.registry():
            raise ValueError(f"Unsafe or reserved custom policy name {name}")
        resolve(name, cfg)
    for name in cfg["search"]["singles"]:
        resolve(name if name.endswith("-only") else fam.candidate_id((name,)), cfg)
    return cfg


def parse(name):
    """Split ``base+intervention`` and ``row@background`` names (derived, recipe-stable)."""
    base, _, intervention = name.partition("+")
    row, _, background = base.partition("@")
    return row, background or None, intervention or None


def resolve(name, cfg):
    """Conditional family weights (percent) of a named candidate.

    Derived names keep the frozen recipe valid while extending the pool after core evidence:
    ``Ext-M1@H-C_h-T`` (matched extension row on a core background, §8), ``Rm@H-C_h-T``
    (Rmatch(S), §5.3) and ``J-T+pcgrad`` / ``J-T+reweight`` (same policy, §7.3 intervention).
    """
    row, background, intervention = parse(name)
    if intervention is not None:
        if intervention not in cfg["interventions"]:
            raise KeyError(f"Unknown intervention {intervention}")
        return resolve(row if background is None else f"{row}@{background}", cfg)
    if background is not None:
        if row == "Rm":
            resolve(background, cfg)
            return {"Rm": 100.0}
        rows = extensions.replacement_policies(resolve(background, cfg))
        if row not in rows:
            raise KeyError(f"No extension row {row} for background {background}")
        return rows[row]
    custom = cfg["custom_policies"].get(name)
    if custom is not None:
        if set(custom) & LEGACY:
            return v2masks.policy(name, custom)
        return fam.validate_weights(custom)
    table = fam.registry()
    if name in table:
        return table[name]
    if name in v2masks.POLICIES:  # legacy reproduction rows (e.g. C0): exact v2 policy
        return v2masks.policy(name)
    raise KeyError(f"Unknown candidate {name}")


def single(f):
    return fam.candidate_id((f,))


def write_csv(path, rows):
    rows = [jsonable(r) for r in rows]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                             for k, v in r.items()})
    tmp.replace(path)


def write_parquet(path, rows):
    import pandas as pd

    frame = pd.DataFrame([{k: json.dumps(v) if isinstance(v, (dict, list)) else v
                           for k, v in jsonable(r).items()} for r in rows])
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(jsonable(r), allow_nan=False) + "\n" for r in rows))
    tmp.replace(path)


class AffinityTrainer(StudyTrainer):
    """v2 trainer whose SSL objective draws masks with the protocol-07 sampler."""

    def __init__(self, hp, output, seed, audit=None):
        super().__init__(hp, output, seed, audit)
        self.r_bank = None        # {"R": {length_bin: [[ratio, body, left, right], ...]}}
        self.legacy_audit = None  # v2 calibration, only for legacy policies such as C0
        self.boundaries = None    # external lexical boundaries (FAST) for legacy S/B rows
        self.sidecars = None      # clip key -> native saliency/anchors (extensions only)
        self.extension_options = dict(hp.get("affinity_v3", {}).get("extension_options", {}))
        self.step = 0                 # current optimizer update (set by ``rate``; resume-safe)
        self.mae_clean = .2           # Method A clean-branch probability (1.0 = clean-only)
        self.pose_teacher = None      # Method B frozen teacher (None = raw pose FM)
        self.pose_lambda = .1
        self.pose_ramp = 5000
        self.intervention = None      # {"kind": "pcgrad"} or {"kind": "reweight", "weights": {}}

    def rate(self, step, opts):
        self.step = step
        return super().rate(step, opts)

    def sidecar_for(self, item):
        if self.sidecars is None or item["v2_key"] not in self.sidecars:
            return None
        return side.crop_sidecar(self.sidecars[item["v2_key"]], item, self.hp["patch"])

    def masks(self, cpu, source, weights, totals=None, *, fixed=False):
        if not fixed and set(weights) & LEGACY:
            if self.legacy_audit is None:
                raise ValueError("Legacy v2 policy requested without the v2 event calibration")
            if self.boundaries is not None:
                return self.boundary_masks(cpu, source, weights, totals)
            current, self.audit = self.audit, self.legacy_audit
            try:
                out = super().masks(cpu, source, weights, totals, fixed=False)
            finally:
                self.audit = current
            if isinstance(out, tuple):
                return out
            return out, [(item["src"], "legacy") for item in cpu.items]
        patch = self.hp["patch"]
        visible = cpu.available.clone()
        drawn = []
        use_sidecar = not fixed and bool(set(weights) & NEEDS_SIDECAR)
        for row, item in enumerate(cpu.items):
            n = int(cpu.lengths[row])
            observed = observed_patches(cpu.available[row, :n], patch)
            key = (self.seed, item["draw"], item["v2_key"], item["crop_offset"])
            if fixed:
                family = FIXED[int.from_bytes(item["v2_key"].encode(), "little") % len(FIXED)]
                m = fam.sample_family(observed, family, key=key, fps=item["nominal_fps"],
                                      patch=patch, bank=self.r_bank, part_matched=family == "R")
            else:
                m = fam.sample_policy(observed, weights, key=key, fps=item["nominal_fps"],
                                      patch=patch, bank=self.r_bank,
                                      sidecar=self.sidecar_for(item) if use_sidecar else None,
                                      extensions=self.extension_options)
            visible[row, :n] &= ~torch.from_numpy(m.hidden.repeat(patch, axis=0)[:n])
            drawn.append((item["src"], str(m.requested)))
            if totals is not None:
                rec, _ = mask_audit.record(m, observed, fps=item["nominal_fps"], patch=patch)
                tag = f"{item['src']}/{m.requested}"
                totals.add(tag + "/fallback", float(rec["fallback"]))
                totals.add(tag + "/ratio", rec["ratio"])
                totals.add(tag + "/target_slots", rec["target_slots"])
                for part in mask_audit.PART_NAMES:
                    totals.add(f"{tag}/{part}_target_slots", rec[f"{part}_slots"])
                totals.add(f"{tag}/effective/{m.effective}", 1.)
                totals.add(tag + "/max_span_seconds", rec["max_span_seconds"])
        return visible.to(self.device), drawn

    def objective_v2(self, stage, model, cpu, source, generator, totals, *, weights=None,
                     latents=None, fixed=False):
        if stage == "MAE":
            return self.mae_objective(model, cpu, source, weights, totals)
        if stage == "FLOW" and self.pose_teacher is not None:
            return self.pose_flow_objective(model, cpu, latents, generator, fixed)
        if stage != "SSL":
            return super().objective_v2(stage, model, cpu, source, generator, totals,
                                        weights=weights, latents=latents, fixed=fixed)
        if self.intervention is not None and not fixed:
            return self.intervened(model, cpu, source, weights, totals)
        batch = cpu.to(self.device)
        visible, drawn = self.masks(cpu, source, weights, totals, fixed=fixed)
        output = model(self.normalized(batch), batch, visible, diagnostic=fixed)
        if totals is not None:
            for (src, family), loss in zip(drawn, output[1].cpu().tolist(), strict=True):
                totals.add(f"{src}/{family}/loss", loss)
        return output[0], output[2] if fixed else {}


    def boundary_masks(self, cpu, source, weights, totals):
        """Exact v2 legacy rows with S/B events from external lexical boundaries (07 §8.4)."""
        patch = self.hp["patch"]
        visible = cpu.available.clone()
        drawn = []
        for row, item in enumerate(cpu.items):
            n = int(cpu.lengths[row])
            observed = observed_patches(cpu.available[row, :n], patch)
            key = (self.seed, item["draw"], item["v2_key"], item["crop_offset"])
            events, energy = (), None
            if set(weights) & (boundaries.EVENT_FAMILIES | {"E(T)"}):
                if item["v2_key"] not in self.tracks:
                    x, a, _ = source.sample(source.lookup[item["v2_key"]], "events")
                    self.tracks[item["v2_key"]] = motion_tracks(self, x, a)
                _, energy, _ = metadata_window(self.tracks[item["v2_key"]], item, patch, None)
                events = boundaries.events_for(self.boundaries, item, patch, len(observed))
            m = v2masks.sample(observed, weights, key=key, fps=item["nominal_fps"], patch=patch,
                               events=events, energy=energy, bank=self.legacy_audit["banks"],
                               part_matched=weights == {"R": 100})
            visible[row, :n] &= ~torch.from_numpy(m.hidden.repeat(patch, axis=0)[:n])
            drawn.append((item["src"], str(m.requested)))
            if totals is not None:
                rec = m.record(observed, item["nominal_fps"], patch, item["crop_offset"])
                tag = f"{item['src']}/{m.requested}"
                totals.add(tag + "/fallback", rec["fallback"])
                totals.add(tag + "/ratio", rec["ratio"])
                totals.add(f"{tag}/effective/{m.effective}", 1.)
                totals.add(tag + "/fast_events", len(events))
        return visible.to(self.device), drawn

    def intervened(self, model, cpu, source, weights, totals):
        """Per-family JEPA losses of the microbatch combined by PCGrad or reweighting (§7.3)."""
        batch = cpu.to(self.device)
        x = self.normalized(batch)
        visible, drawn = self.masks(cpu, source, weights, totals)
        rows = defaultdict(list)
        for i, (_, family) in enumerate(drawn):
            rows[family].append(i)
        n = len(drawn)
        losses = {f: model(x[r], measure.take(batch, r), visible[r])[0] for f, r in rows.items()}
        share = {f: len(r) / n for f, r in rows.items()}
        plain = sum(share[f] * losses[f] for f in losses)
        kind = self.intervention["kind"]
        if kind == "reweight":
            w = {f: float(self.intervention["weights"].get(f, 1.)) for f in losses}
            norm = sum(w[f] * share[f] for f in losses)
            return sum(w[f] * share[f] * losses[f] for f in losses) / norm, {}
        if kind != "pcgrad":
            raise ValueError(f"Unknown intervention {kind}")
        params = [p for p in model.parameters() if p.requires_grad]
        grads = []
        for f in sorted(losses):
            g = torch.autograd.grad(share[f] * losses[f], params, retain_graph=True,
                                    allow_unused=True)
            grads.append(torch.cat([(torch.zeros_like(p) if v is None else v).float().flatten()
                                    for p, v in zip(params, g, strict=True)]))
        key = (self.seed, cpu.items[0]["draw"], "pcgrad")
        gen = torch.Generator().manual_seed(int(v2masks.rng_for(*key).integers(2**62)))
        combined = tracks.pcgrad([g.cpu() for g in grads], gen).to(self.device)
        return tracks.surrogate(plain, params, combined), {}

    def mae_objective(self, model, cpu, source, weights, totals):
        batch = cpu.to(self.device)
        x = self.normalized(batch)
        visible, _ = self.masks(cpu, source, weights, totals)
        clean = tracks.clean_rows(self.seed, cpu.items, self.mae_clean).to(self.device)
        visible = torch.where(clean[:, None, None], batch.available, visible)
        pose = model(x, batch.available, batch.valid, visible)
        loss, parts = tracks.mae_loss(self, pose, x, batch, visible, clean,
                                      frame_intervals(cpu, self.device))
        return loss, parts

    def pose_flow_objective(self, model, cpu, latents, generator, fixed):
        """Raw-pose FM plus the gated, ramped frozen-teacher regularizer (file 02 §7.2)."""
        tokens, mask, language = self.text_for(cpu.items)
        z, valid = zip(*(latents[item["v2_key"]] for item in cpu.items))
        z = pad_sequence(z, batch_first=True).to(self.device)
        valid = pad_sequence(valid, batch_first=True).to(self.device)
        y = self.codec.stats(z)
        dropout = 0 if fixed else self.hp["flow"]["text_dropout"]
        path, velocity, predicted, tau, _ = flow_training_pair(
            model, y, valid, tokens, mask, language, dropout, generator)
        loss = velocity_loss(predicted, velocity, valid)
        patch = self.hp["patch"]
        lengths = torch.tensor([len(i["indices"]) for i in cpu.items], device=self.device)
        frames = torch.arange(z.shape[1] * patch, device=self.device) < lengths[:, None]
        y_hat = path + (1 - tau)[:, None, None, None] * predicted
        rep, parts = tracks.teacher_regularizer(self.pose_teacher, self.pose_stats, y_hat, z,
                                                self.codec, tau, frames, valid)
        weight = self.pose_lambda * tracks.ramp(self.step, self.pose_ramp)
        return loss + weight * rep, parts | {"teacher_weight": torch.tensor(weight)}


def calibrate_random(trainer, source, train, count, draws, seed):
    """R severity bank from equal core-mixture draws (no R in the calibration law) + examples."""
    if any(c.split != "train" for c in train):
        raise ValueError("Mask calibration requires training clips")
    patch = trainer.hp["patch"]
    reference = fam.equal_mixture(fam.CORE)
    bank = defaultdict(list)
    examples = []
    for c in cohort(train, count, seed, "mask-audit"):
        x, a, item = source.sample(c, "audit")
        energy_track = motion_tracks(trainer, x, a)
        for draw in range(draws):
            key = (seed, "audit", c.key, draw)
            rng = v2masks.rng_for(*key)
            crop = int(rng.choice(source.crops))
            offset = int(rng.integers(1 + max(0, len(source.indices(c)) - crop)))
            _, a_crop, item = source.sample(c, draw, crop=crop, offset=offset)
            observed = observed_patches(a_crop, patch)
            m = fam.sample_policy(observed, reference, key=key, fps=c.nominal_fps, patch=patch)
            target = m.hidden & observed
            bank[str(v2masks.length_bin(len(observed)))].append(
                [float(target.sum() / max(1, observed.sum())),
                 *[int(target[:, p].sum()) for p in PARTS]])
            _, energy, _ = metadata_window(energy_track, item, patch, None)
            examples.append({"id": c.key, "src": c.item["src"], "draw": draw, "key": key,
                             "crop_offset": offset, "observed": observed,
                             "fps": c.nominal_fps, "patch": patch, "energy": energy})
    return {"R": dict(bank)}, examples


class AffinityStudy(TrackRuns, Study):
    """v2 ``Study`` with the protocol-07 recipe, sampler, measurement and rung logic."""

    load_config = staticmethod(config)
    trainer_class = AffinityTrainer
    protocol = "07 affinity-guided multi-mask, equal mixtures without R5"

    def registry(self):
        return {n: resolve(n, self.cfg) for n in (*fam.registry(), *self.cfg["custom_policies"])}

    def __init__(self, args):  # noqa: PLR0915 - mirrors the v2 provenance contract
        self.cfg = cfg = self.load_config(args.config)
        self.output = args.output.resolve()
        self.soke_root = args.soke_root
        self.packed = args.packed
        self.assets = release_identity(self.soke_root)
        hp = yaml.safe_load((ROOT.parent / "config.yaml").read_text())["method"]
        hp = merge(hp, cfg["method"])
        hp["smplx_dir"] = str((args.soke_root / "deps/smpl_models").resolve())
        hp["soke_stats"] = str((args.soke_root / "deps/stats").resolve())
        hp["v2"] = {"study": cfg["study"], "part_matched_R": False}
        hp["affinity_v3"] = {"extension_options": cfg["extensions"]["options"]}
        hp["corpora"] = cfg["corpora"]
        hp["flow"]["heun_steps"] = cfg["full_heun_steps"]
        d = cfg["rungs"]["D"]
        hp["stages"]["c1"]["steps"] = d["ssl"]
        hp["stages"]["c2"]["steps"] = d["codec"]
        hp["stages"]["c4"]["steps"] = d["flow"]
        hp["stages"]["length"]["steps"] = cfg["length_updates"]
        hp["stages"]["c3"]["steps"] = max(1, cfg["refine_updates"])
        if args.device:
            hp["device"] = args.device
        if hp["device"] == "auto":
            hp["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        if hp["fps"] != 25 or hp["min_frames"] != CROP["lo"] or hp["max_frames"] != CROP["hi"]:
            raise ValueError("Native PHOENIX timebase and SOKE benchmark bounds are fixed")
        for opt in hp["stages"].values():
            opt["warmup"] = min(opt["warmup"], opt["steps"])
        hp["v2"]["data_scope"] = list(cfg["corpora"])
        hp["v2"]["inference_fps_by_language"] = {"de_DGS": 25., "en_ASL": 24.}
        if "csl" in cfg["corpora"]:
            hp["v2"]["inference_fps_by_language"]["zh_CSL"] = args.csl_fps
        code = {str(p.relative_to(ROOT.parent)): sha256(p)
                for p in sorted(ROOT.parent.rglob("*.py")) if "docs" not in p.parts}
        self.provenance = freeze(self.output / "recipe.json", {
            "study": cfg, "hparams": hp, "soke": self.assets, "source_files": code,
            "selection_score": GEO, "probe_score": PROBE_WEIGHTS,
            "protocol": self.protocol,
            "margin_q": transfer.MARGIN})
        self.data, exclusions = index_splits(cfg["corpora"], args.packed,
                                             args.soke_root / "deps/stats", args.csl_fps)
        train, val = self.data["train"], self.data["val"]
        n_train, n_val = (sum(c.item["src"] == "phoenix" for c in rows) for rows in (train, val))
        if "phoenix" in cfg["corpora"] and (n_train, n_val) != (7092, 519):
            raise ValueError(f"Expected the full PHOENIX train/dev cohort, got {(n_train, n_val)}")
        self.val_all = val
        self.bt_specs = cfg.get("internal_bt")
        if self.bt_specs is not None:
            verify_specs(self.bt_specs, train)
        self.screen = cohort(val, cfg["screen_clips_per_corpus"], cfg["seed"], "evaluation")
        selected = {c.key for c in self.screen}
        self.confirm = [c for c in val if c.key not in selected]
        if not self.confirm:
            raise ValueError("The held-out confirmation cohort is empty")
        self.probe_train = cohort(train, cfg["probe_train_per_corpus"], cfg["seed"], "probe-train")
        self.check_dev = cohort(self.screen, cfg["checkpoint_eval_clips_per_corpus"],
                                cfg["seed"], "downstream-checkpoints")
        fixture = [c for split in ("train", "val")
                   for c in cohort(self.data[split], 3, cfg["seed"], "native-loader-parity")]
        parity = upstream_parity(fixture, args.soke_root, args.raw_root)
        self.manifest = freeze(self.output / "manifest.json", {
            "train": [c.manifest() for c in train], "val": [c.manifest() for c in val],
            "exclusions": exclusions, "dev_screen": [c.key for c in self.screen],
            "dev_confirm": [c.key for c in self.confirm],
            "dev_counts": {"screen": len(self.screen), "confirm": len(self.confirm)},
            "checkpoints_dev": [c.key for c in self.check_dev],
            "probe_train": [c.key for c in self.probe_train],
            "upstream_native_fixture_parity": parity,
            "cadence": {"phoenix": "RWTH native 25 fps", "csl_fps_verified_input": args.csl_fps,
                        "how2sign": "pinned SOKE frame selections + source timestamps"},
            "candidate_weights": self.registry(),
        })
        self.hp = hp
        self.cache = OrderedDict()
        self.shared = self.output / "shared"
        self.shared.mkdir(exist_ok=True)
        self.identity = {"recipe": self.provenance, "manifest": self.manifest}
        self.trainer = None
        self.ssl_source = self.clean_source = self.dev_ssl = self.dev_clean = None
        self.scorer = None
        self.clock = self.output / "gpu_hours.jsonl"
        self.reference_probes = {}  # J-only probe per SSL step (representation guard reference)

    # ------------------------------------------------------------------ bookkeeping
    def charge(self, label, seconds, **extra):
        with self.clock.open("a") as stream:
            stream.write(json.dumps({"label": label, "seconds": seconds,
                                     "device": str(self.hp["device"])} | extra) + "\n")

    def gpu_hours(self):
        if not self.clock.exists():
            return 0.
        return sum(r["seconds"] for r in read_jsonl(self.clock)) / 3600

    def weights(self, name):
        return resolve(name, self.cfg)

    # ------------------------------------------------------------------ A0
    def prepare(self, seed):
        cfg = self.cfg
        self.trainer = t = self.trainer_class(self.hp, self.output, seed)
        self.reference_probes = {}
        train, dev = self.data["train"], self.data["val"]
        self.ssl_source = Source(train, t.hand_mean, t.hp, crops=t.hp["crop_lengths"],
                                 cache=self.cache)
        self.dev_ssl = Source(dev, t.hand_mean, t.hp, crops=t.hp["crop_lengths"], cache=self.cache)
        self.clean_source = Source(train, t.hand_mean, t.hp, paired=True, cache=self.cache)
        self.dev_clean = Source(dev, t.hand_mean, t.hp, paired=True, cache=self.cache)
        stats = self.shared / "pose_stats.pt"
        if stats.exists():
            state = torch.load(stats, weights_only=True, map_location="cpu")
            if state["identity"] != self.identity:
                raise ValueError("Pose normalizer belongs to a different study")
            t.pose_stats.load_state_dict(state["model"])
        else:
            t.pose_stats_for(self.ssl_source, train)
            atomic_torch_save({"identity": self.identity, "model": t.pose_stats.state_dict()},
                              stats)
        parity = self.shared / "parity.json"
        if not parity.exists():
            write_json(parity, verify(t, self.ssl_source, train, dev, self.soke_root))
        t.r_bank = self.mask_bank()
        t.audit = {"banks": t.r_bank, "thresholds": {}}
        if self.legacy_needed():
            t.legacy_audit = self.legacy_calibration()
        if cfg["extensions"]["enabled"]:
            t.sidecars = self.sidecars()

    def legacy_needed(self):
        names = [*self.cfg["search"].get("legacy", []), *self.cfg["custom_policies"]]
        if self.cfg["search"]["optional_c0"]:
            names.append("C0")
        return any(set(self.weights(n)) & LEGACY for n in names)

    def legacy_calibration(self):
        t, cfg = self.trainer, self.cfg
        source = cfg["legacy_boundaries"]["source"]
        if source == "fast":
            t.boundaries = boundaries.load(cfg["legacy_boundaries"]["path"])
        elif source != "heuristic":
            raise ValueError(f"Unknown legacy boundary source {source}")
        path = self.shared / ("legacy_v2_audit.json" if source == "heuristic"
                              else "legacy_fast_audit.json")
        if path.exists():
            state = read_json(path)
            if state["identity"] != self.identity:
                raise ValueError("Legacy calibration belongs to a different study")
            if source == "fast" and state["boundary_sha256"] != t.boundaries["sha256"]:
                raise ValueError("Boundary file changed after calibration")
            return state
        original, t.seed = t.seed, cfg["seed"]
        if source == "fast":
            write_json(self.shared / "fast_boundary_audit.json", boundaries.coverage(
                t.boundaries, {"train": self.data["train"], "dev": self.val_all}))
            state = boundaries.calibrate(t, self.ssl_source, self.data["train"],
                                         cfg["audit_train_per_corpus"], cfg["audit_draws"],
                                         t.boundaries)
        else:
            state = v2_calibrate(t, self.ssl_source, self.data["train"],
                                 cfg["audit_train_per_corpus"], cfg["audit_draws"])
        t.seed = original
        state = state | {"identity": self.identity}
        write_json(path, state)
        return state

    def mask_bank(self):
        path = self.shared / "mask_audit.json"
        if path.exists():
            state = read_json(path)
            if state["identity"] != self.identity:
                raise ValueError("Mask bank belongs to a different study")
            return state["banks"]
        cfg, t = self.cfg, self.trainer
        started = time.monotonic()
        bank, examples = calibrate_random(t, self.ssl_source, self.data["train"],
                                          cfg["audit_train_per_corpus"], cfg["audit_draws"],
                                          cfg["seed"])
        families = [*fam.CORE, fam.BASELINE]

        def sample(ex, family, key):
            return fam.sample_family(ex["observed"], family, key=key, fps=ex["fps"],
                                     patch=ex["patch"], bank=bank, part_matched=family == "R")

        records, summary = mask_audit.audit(examples, families, sample)
        write_parquet(self.shared / "mask_audit.parquet", records)
        write_json(path, {"identity": self.identity, "banks": bank, "summary": summary,
                          "random_severity_source": "equal J/H/C_h/W/T mixture draws (REF5 law),"
                                                    " R absent from the calibration law",
                          "random_audit_part_matched": True,
                          "train_ids": sorted({ex["id"] for ex in examples})})
        self.charge("A0/mask_audit", time.monotonic() - started)
        return bank

    def sidecars(self):
        """Train-calibrated saliency and KIN anchors for every clip (placement metadata only)."""
        path = self.shared / "sidecars.pt"
        if path.exists():
            state = torch.load(path, weights_only=False, map_location="cpu")
            if state["identity"] != self.identity:
                raise ValueError("Sidecars belong to a different study")
            return state["clips"]
        t, cfg = self.trainer, self.cfg
        geometry = t.geometry
        calib = cohort(self.data["train"], cfg["audit_train_per_corpus"], cfg["seed"], "sidecar")
        features, errors, distances = [], [], []
        for c in calib:
            x, a, _ = self.ssl_source.sample(c, "sidecar")
            x, a = x.to(t.device), a.to(t.device)
            features.append(side.motion_features(geometry, x, a, c.indices, c.source_fps))
            errors.append(side.initial_errors(geometry, x, a, c.indices, c.source_fps))
            distances.append(relations.relation_distances(geometry, side.tracks(geometry, x, a)[0], a))
        scales = side.saliency_scales(features)
        relation_scales = relations.distance_scales(distances)
        kin = side.kin_calibration(errors, cfg["extensions"]["kin_floor_quantile"])
        clips = {}
        for split in ("train", "val"):
            source = self.ssl_source if split == "train" else self.dev_ssl
            for c in self.data[split]:
                x, a, _ = source.sample(c, "sidecar")
                x, a = x.to(t.device), a.to(t.device)
                f = side.motion_features(geometry, x, a, c.indices, c.source_fps)
                anchors, modes = side.kin_anchors(geometry, x, a, c.indices, c.source_fps, kin)
                rel = relations.relation_distances(geometry, side.tracks(geometry, x, a)[0], a)
                clips[c.key] = {"saliency": side.saliency(f, scales).astype(np.float32),
                                "anchors": anchors, "modes": modes,
                                "relations": {k: v.astype(np.float32) for k, v in
                                              relations.normalized(rel, relation_scales).items()}}
        atomic_torch_save({"identity": self.identity, "scales": scales, "kin": kin,
                           "relation_scales": relation_scales, "clips": clips}, path)
        write_json(self.shared / "sidecar_calibration.json",
                   {"saliency_scales": scales, "kin": kin, "relation_scales": relation_scales,
                    "calibration_ids": [c.key for c in calib],
                    "note": "metadata used only for mask placement, never a model input"})
        return clips

    # ------------------------------------------------------------------ SSL
    def train_ssl(self, candidate, stop, *, probe_steps=None):
        t, cfg = self.trainer, self.cfg
        weights = self.weights(candidate)
        row, background, intervention = parse(candidate)
        t.extension_options.pop("rmatch_source", None)
        if row == "Rm":
            t.extension_options["rmatch_source"] = self.weights(background)
        t.intervention = (cfg["interventions"][intervention] if intervention else None)
        if set(weights) & NEEDS_SIDECAR and t.sidecars is None:
            raise ValueError(f"{candidate} needs sidecars: set extensions.enabled")
        stage = self.output / f"seed{t.seed}" / candidate / "ssl"
        model = initialize(t.seed, t.learner)
        budgets = {r["ssl"] for r in cfg["rungs"].values()} | {cfg["reference"]["cap"]}
        budgets |= {int(m * cfg["rungs"]["A"]["ssl"]) for m in cfg["tracks"]["exposure"]["multipliers"]}
        steps = set(cfg["ssl_snapshots"]) | budgets | set(cfg["reference"]["checkpoints"])
        started = time.monotonic()
        try:
            snapshot = t.optimize("SSL", model, self.ssl_source, stop, self.hp["stages"]["c1"], stage,
                                  self.identity | {"weights": weights, "intervention": t.intervention,
                                                   "sampler": {k: v for k, v in t.extension_options.items()}},
                                  seed_offset=0, weights=weights,
                                  snapshots=[s for s in steps if 1 <= s <= stop],
                                  checkpoint_every=cfg["ssl_checkpoint_every"])
        finally:
            t.intervention = None
        self.charge(f"ssl/{candidate}/{stop}", time.monotonic() - started, seed=t.seed)
        model.zero_grad(set_to_none=True)  # the last update leaves .grad; measurement forbids it
        probes = {}
        for step in sorted(probe_steps or {stop}):
            path = stage / f"step{step:06d}.pt"
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
            probes[step] = self.probe(model.teacher, stage / f"probe{step:06d}.json")
            fixed = stage / f"fixed_bank{step:06d}.json"
            if not fixed.exists():
                write_json(fixed, t.fixed_bank(model, self.dev_ssl, self.check_dev))
        return snapshot, probes, model

    # ------------------------------------------------------------------ reference + affinity
    def bank(self):
        path = self.shared / "affinity_bank.json"
        aff = self.cfg["affinity"]
        payload = measure.build_bank(
            self.data["train"], self.screen, batches=aff["paired_batches"],
            batch_size=aff["batch_size"], crops=tuple(self.hp["crop_lengths"]),
            seed=self.cfg["seed"], span=lambda c: len(self.ssl_source.indices(c)))
        freeze(path, payload)
        return payload

    def fit_proxies(self, model, directory, step, *, label=""):
        aff, t = self.cfg["affinity"], self.trainer
        encoder = model.online
        training = encoder.training
        geo = txt = None
        report = {}
        if aff["proxy_geo"]:
            scales_path = self.shared / "proxy_scales.json"
            if scales_path.exists():
                scales = read_json(scales_path)["scales"]
            else:
                scales = proxies.constant_scales(t, self.clean_source, self.probe_train)
                write_json(scales_path, {"scales": scales, "identity": self.identity})
            geo = proxies.fit_geo(t, encoder, self.clean_source, self.probe_train, self.screen,
                                  scales, ridge=self.cfg["ridge_lambda"])
            report["geo"] = {"valid": geo.valid, "reason": geo.reason, "dev": geo.dev,
                             "head_sha256": geo.sha256, "readout": "online encoder, train ridge"}
        if aff["proxy_txt"] != "off":
            head = aff["text_head"]
            txt = proxies.fit_text(t, encoder, self.clean_source, self.probe_train, self.screen,
                                   steps=head["steps"], batch=head["batch"], lr=head["lr"],
                                   seed=self.cfg["seed"])
            report["txt"] = {"valid": txt.valid, "reason": txt.reason, "report": txt.report,
                             "head_sha256": txt.sha256}
        encoder.train(training)
        write_json(directory / f"proxies{label}{step:06d}.json", report)
        return geo, txt

    def observe_step(self, model, step, checkpoint, bank, directory):
        """All observations (and exact pair TAG) of one reference checkpoint."""
        done = directory / f"measured{step:06d}.json"
        if done.exists():
            return (read_jsonl(directory / f"observations{step:06d}.jsonl"),
                    read_jsonl(directory / f"finite{step:06d}.jsonl"))
        aff, t = self.cfg["affinity"], self.trainer
        started = time.monotonic()
        geo, txt = self.fit_proxies(model, directory, step) if step in aff["proxy_steps"] else (None, None)
        meter = measure.Meter(t, model, fam.CORE, eta=aff["virtual_sgd_lr"], seed=self.cfg["seed"],
                              min_rows=aff["min_common_rows"],
                              sample_options={"bank": t.r_bank}, geo=geo, txt=txt)
        patch = self.hp["patch"]
        observations, finite, caches = [], [], {}
        ckpt_sha = sha256(checkpoint)
        keep = max(aff["finite_tag_batches"], aff["same_batch_batches"])
        with measure.frozen_measurement(model):
            by_corpus = defaultdict(int)
            for entry in bank["batches"]:
                local = by_corpus[entry["corpus"]]
                by_corpus[entry["corpus"]] += 1
                cpu_B = measure.bank_batch(self.ssl_source, entry, "B", patch)
                cpu_V = measure.bank_batch(self.dev_ssl, entry, "V", patch)
                full = None
                if geo is not None or txt is not None:
                    clips = [self.dev_clean.lookup[r["key"]] for r in entry["V"]]
                    full = proxies.clean_batch(self.dev_clean, clips, patch)
                for draw in range(aff["mask_draws"]):
                    meta = {"trajectory": "REF5", "step": step, "checkpoint_sha256": ckpt_sha,
                            "batch": entry["batch"], "draw": draw, "corpus": entry["corpus"],
                            "bank_sha256": bank["sha256"], "crop": entry["crop"],
                            "B_ids": [r["key"] for r in entry["B"]],
                            "V_ids": [r["key"] for r in entry["V"]]}
                    record, cache = meter.observe(meta, cpu_B, cpu_V, full)
                    observations.append(record)
                    if cache is not None and draw == 0 and local < keep:
                        caches[entry["batch"]] = (local, meta, cache)
            norms = [math.sqrt(v) for o in observations for i, v in enumerate(
                np.diag(np.asarray(jsonable(o["K"]), dtype=float))) if v is not None and v > 0]
            delta = aff["virtual_sgd_lr"] * float(np.median(norms)) if norms else None
            first = step == min(aff["finite_tag_steps"]) if aff["finite_tag_steps"] else False
            for _, (local, meta, cache) in sorted(caches.items()):
                if step in aff["finite_tag_steps"] and local < aff["finite_tag_batches"]:
                    finite.append(meter.finite_pairs(meta, cache, step_size=None,
                                                     track="heldout", mode="sgd"))
                    if aff["direction_only"] and delta:
                        finite.append(meter.finite_pairs(meta, cache, step_size=delta,
                                                         track="heldout", mode="direction"))
                    if first:
                        for scale in aff["eta_sensitivity"]:
                            finite.append(meter.finite_pairs(meta, cache, step_size=None,
                                                             track="heldout", mode="sgd",
                                                             scale=scale))
                if step in aff["same_batch_steps"] and local < aff["same_batch_batches"]:
                    finite.append(meter.finite_pairs(meta, cache, step_size=None,
                                                     track="same", mode="sgd"))
            regeneration = None
            if caches:
                _, meta, cache = caches[min(caches)]
                entry = bank["batches"][meta["batch"]]
                again, _ = meter.observe(meta, measure.bank_batch(self.ssl_source, entry, "B", patch),
                                         measure.bank_batch(self.dev_ssl, entry, "V", patch))
                first_obs = next(o for o in observations
                                 if o["batch"] == meta["batch"] and o["draw"] == 0)
                before = np.diag(np.asarray(jsonable(first_obs["K"]), dtype=float))
                after = np.diag(np.asarray(jsonable(again["K"]), dtype=float))
                regeneration = float(np.nanmax(np.abs(after - before) / np.maximum(before, 1e-30)))
                if not regeneration <= aff["regeneration_rtol"]:
                    raise RuntimeError(f"Gradient regeneration mismatch {regeneration:.3g}")
        write_jsonl(directory / f"observations{step:06d}.jsonl", observations)
        write_jsonl(directory / f"finite{step:06d}.jsonl", finite)
        seconds = time.monotonic() - started
        write_json(done, {"step": step, "observations": len(observations), "finite": len(finite),
                          "direction_step": delta, "regeneration_max_rel_diff": regeneration,
                          "seconds": seconds, "checkpoint_sha256": ckpt_sha})
        self.charge(f"affinity/REF5/{step}", seconds)
        return observations, finite

    def group_checks(self, model, step, checkpoint, bank, directory, shortlist, finite):
        """Direct ``A_{S->j}``, leave-one and proxy lookaheads for the shortlisted groups."""
        path = directory / f"groups{step:06d}.jsonl"
        if path.exists():
            return read_jsonl(path)
        aff, t = self.cfg["affinity"], self.trainer
        started = time.monotonic()
        geo, txt = self.fit_proxies(model, directory, step)
        meter = measure.Meter(t, model, fam.CORE, eta=aff["virtual_sgd_lr"], seed=self.cfg["seed"],
                              min_rows=aff["min_common_rows"], sample_options={"bank": t.r_bank},
                              geo=geo, txt=txt)
        patch = self.hp["patch"]
        exact = {}
        for r in finite:
            if r["kind"] == "pair" and r["track"] == "heldout" and r["mode"] == "sgd" \
                    and r.get("scale", 1.0) == 1.0 and r["step"] == step:
                A = relative_change(np.asarray(r["L_before"])[None, :], array(r["L_after"]))
                exact[r["batch"]] = {(a, b): float(A[i, j]) for i, a in enumerate(fam.CORE)
                                     for j, b in enumerate(fam.CORE) if i != j}
        rows = []
        with measure.frozen_measurement(model):
            by_corpus = defaultdict(int)
            for entry in bank["batches"]:
                local = by_corpus[entry["corpus"]]
                by_corpus[entry["corpus"]] += 1
                if local >= aff["finite_tag_batches"]:
                    continue
                cpu_B = measure.bank_batch(self.ssl_source, entry, "B", patch)
                cpu_V = measure.bank_batch(self.dev_ssl, entry, "V", patch)
                clips = [self.dev_clean.lookup[r["key"]] for r in entry["V"]]
                full = proxies.clean_batch(self.dev_clean, clips, patch)
                meta = {"trajectory": "REF5", "step": step, "checkpoint_sha256": sha256(checkpoint),
                        "batch": entry["batch"], "draw": 0, "corpus": entry["corpus"]}
                _, cache = meter.observe(meta, cpu_B, cpu_V)
                if cache is None:
                    continue
                for group in shortlist:
                    weights = fam.equal_mixture(fam.families_of(group))
                    records, g_S = meter.finite_group(meta, cache, weights, group,
                                                      pairwise=exact.get(entry["batch"]))
                    rows.extend(records)
                    rows.extend(meter.finite_proxy(meta, g_S, group, full))
        write_jsonl(path, rows)
        self.charge(f"affinity/groups/{step}", time.monotonic() - started)
        return rows

    def reference(self):
        """REF5 trajectory, health, affinity bank and the locked priority table (A1a)."""
        seed_path = self.output / f"seed{self.trainer.seed}"
        lock_path = seed_path / "group_priority.json"
        if lock_path.exists():
            return read_json(lock_path)["content"]
        cfg, aff = self.cfg, self.cfg["affinity"]
        ref = cfg["reference"]
        _, probes, model = self.train_ssl("REF5", ref["cap"], probe_steps=ref["checkpoints"])
        directory = seed_path / "REF5" / "affinity"
        directory.mkdir(parents=True, exist_ok=True)
        bank = self.bank()
        observations, finite = [], []
        stage = seed_path / "REF5" / "ssl"
        health = []
        random_model = initialize(self.trainer.seed, self.trainer.encoder).to(self.trainer.device)
        random = self.probe(random_model.eval(), seed_path / "random_probe.json")
        del random_model
        for step in ref["checkpoints"]:
            point = stage / f"step{step:06d}.pt"
            model.load_state_dict(torch.load(point, map_location="cpu", weights_only=True)["model"])
            o, f = self.observe_step(model, step, point, bank, directory)
            observations += o
            finite += f
            fixed = read_json(stage / f"fixed_bank{step:06d}.json")
            health.append({"step": step, "fixed_bank": fixed,
                           "probe_metrics": probes[step]["metrics"],
                           "probe_vs_random": weighted_log(probes[step]["metrics"],
                                                           random["metrics"], PROBE_WEIGHTS),
                           "guards": representation_guards(probes[step], probes[step], random)})
        write_json(directory / "health.json", {"checkpoints": health,
                                               "note": "reference epoch not chosen by raw loss"})
        steps = ref["checkpoints"]
        pairs, norms = analysis.pair_table(observations, list(fam.CORE), steps=steps)
        groups = analysis.group_table(observations, list(fam.CORE), steps=steps)
        tables = analysis.finite_tables(finite, observations, list(fam.CORE), steps=steps)
        agreement = tables.get("heldout/sgd/1.0", {}).get("sign_agreement_with_first_order")
        unstable = agreement is not None and np.isfinite(agreement) and \
            agreement < aff["sign_agreement_floor"]
        basis = "time-averaged held-out first-order (TAG/ETAP order)"
        if unstable:
            # Exact TAG disagrees with the linear proxy too often: rank on exact pairwise TAG.
            A = tables["heldout/sgd/1.0"]["A"]
            exact = analysis.exact_group_incoming(A, list(fam.CORE),
                                                  [fam.families_of(g["group"]) for g in groups])
            for g in groups:
                g["mean_incoming_first_order"] = g["mean_incoming"]
                g["worst_incoming_first_order"] = g["worst_incoming"]
                g["mean_incoming"] = exact[g["group"]]["mean_incoming"]
                g["worst_incoming"] = exact[g["group"]]["worst_incoming"]
            basis = "exact held-out TAG pairs (first-order sign agreement below floor)"
        weights = aff["priority_weights"]
        table = ranking.with_sensitivity(groups, weights=tuple(weights["sensitivity"]),
                                         tag_weight=weights["tag"], mix_weight=weights["mix"])
        choice = ranking.choose_pairs(table)
        quad = max((r for r in table if r["size"] == 4 and r["P_priority"] is not None),
                   key=lambda r: (r["P_priority"], ranking._neg_id(r["group"])), default=None)
        shortlist = [g for g in (choice.get("P-best"), choice.get("P-discord"),
                                 *[fam.candidate_id(t) for t in ranking.PROTECTED_TRIPLES],
                                 quad["group"] if quad else None) if g]
        direct = []
        for step in aff["finite_tag_steps"]:
            point = stage / f"step{step:06d}.pt"
            model.load_state_dict(torch.load(point, map_location="cpu", weights_only=True)["model"])
            direct += self.group_checks(model, step, point, bank, directory, shortlist, finite)
        rows = analysis.long_rows(observations, finite + direct, list(fam.CORE))
        write_parquet(seed_path / "affinity_observations.parquet", rows)
        write_json(directory / "pairs.json", {"pairs": pairs, "weighted_norms": norms})
        write_json(directory / "finite_tables.json", tables)
        if len({o.get("corpus") for o in observations}) > 1:  # multilingual bank (07 §10)
            write_json(directory / "priority_by_corpus.json",
                       ranking.by_corpus(observations, list(fam.CORE), steps=steps))
        payload = {"basis": basis, "sign_agreement_heldout": agreement, "unstable": bool(unstable),
                   "checkpoints": steps, "bank_sha256": bank["sha256"], "rows": table,
                   "decisions": choice, "shortlist": shortlist,
                   "direct_group_checks": analysis.group_direct(direct),
                   "weights": weights, "reference_probe_health": [
                       {k: h[k] for k in ("step", "probe_vs_random", "guards")} for h in health]}
        write_csv(seed_path / "group_priority.csv", [r | {
            "decision": ("P-best" if r["group"] == choice.get("P-best") else
                         "P-discord" if r["group"] == choice.get("P-discord") else
                         "protected" if r["group"] in ranking.protected_groups() else "")}
            for r in table])
        return ranking.lock(lock_path, payload)["content"]

    # ------------------------------------------------------------------ downstream pilot
    def stage_model(self, stage, model, directory, budget, identity, *, select, seed_offset,
                    opts, interval, patience, validate, latents=None):
        """Fixed final step for screening (``select=False``) or dev early stopping."""
        t = self.trainer
        started = time.monotonic()
        if select:
            path = self.optimized_checkpoints(stage, model, directory, opts,
                                              v2_grid(budget, interval), identity, patience,
                                              seed_offset=seed_offset, checkpoint_every=interval,
                                              callback=validate, latents=latents)
        else:
            path = t.optimize(stage, model, self.clean_source, budget, opts, directory, identity,
                              seed_offset=seed_offset, snapshots=v2_grid(budget, interval),
                              checkpoint_every=interval, callback=validate, latents=latents)
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
            model.eval()
        self.charge(f"{stage}/{directory}", time.monotonic() - started, seed=t.seed)
        return model, path

    def pilot(self, name, rung, teacher_path, length_path, *, clips, limits=None, label=None,
              codec=None, codec_path=None, export_native=None, diagnostic_clips=None,
              save_model=True, full_dev_clips=None, charge_overhead_only=False):
        """Codec + latent flow + generation for one teacher (fresh downstream per teacher).

        ``codec``/``codec_path`` skip the codec stage (Method A MAE codec, Method B pose codec).
        """
        t, cfg = self.trainer, self.cfg
        limits = limits or self.limits(rung)
        select = cfg["rungs"][rung]["select_downstream"]
        tag = f"codec{limits['codec']}_flow{limits['flow']}"
        path = self.output / f"seed{t.seed}" / name / (label or rung) / tag
        report = path / "result.json"
        if report.exists():
            return read_json(report)
        started = time.monotonic()
        before_stages = self.gpu_hours() if charge_overhead_only else 0.
        base = self.identity | {"teacher_sha256": sha256(teacher_path),
                                "duration_sha256": sha256(length_path)}
        space = path.parent / "spaces" / base["teacher_sha256"][:20]
        baseline = {"corpus_metrics": {c.item["src"]: dict.fromkeys(GEO, 1)
                                       for c in self.check_dev}}
        codec_dir = space / ("codec" if select else f"codec_fixed{limits['codec']}")

        def codec_dev(m, step):
            r = self.evaluator().oracle(m, self.check_dev, details=False)
            value = macro_geo(r, baseline)
            write_json(codec_dir / f"dev{step:06d}.json", r | {"step": step, "score": value})
            return {"score": value}

        if codec is None:
            codec = initialize(t.seed + 300, lambda: t.make_codec(self.teacher(teacher_path)))
            codec, codec_path = self.stage_model(
                "CODEC", codec, codec_dir, limits["codec"],
                base | {"candidate": name}, select=select, seed_offset=300,
                opts=self.hp["stages"]["c2"], interval=cfg["codec_eval_every"],
                patience=cfg["codec_patience"], validate=codec_dev)
        t.codec = codec
        codec_id = base | {"codec_sha256": sha256(codec_path)}
        flow_space = space / ("latent_" + codec_id["codec_sha256"][:20])
        flow_space.mkdir(parents=True, exist_ok=True)
        latent = t.latent_cache(codec, self.clean_source, self.data["train"], self.val_all,
                               flow_space / "latent_cache.pt", codec_id)
        spectrum = flow_space / "spectrum.json"
        if not spectrum.exists():
            write_json(spectrum, latent_report(codec, latent, self.probe_train, self.val_all))
        flow_dir = flow_space / ("flow" if select else f"flow_fixed{limits['flow']}")

        def flow_dev(m, step):
            r = self.evaluator().generated(self.check_dev, cfg["checkpoint_heun_steps"],
                                           details=False)
            value = macro_geo(r, baseline)
            mse = self.flow_mse(m, latent)
            write_json(flow_dir / f"dev{step:06d}.json", r | {"step": step, "score": value,
                                                               "fixed_noise_mse": mse})
            return {"score": value, "fixed_noise_mse": mse}

        flow = initialize(t.seed + 400, t.make_flow)
        t.flow = flow
        _, flow_path = self.stage_model(
            "FLOW", flow, flow_dir, limits["flow"], codec_id, select=select,
            seed_offset=400, opts=self.hp["stages"]["c4"], interval=cfg["flow_eval_every"],
            patience=cfg["flow_patience"], validate=flow_dev, latents=latent)
        latent = None  # release the cache before evaluation
        evaluator = self.evaluator()
        steps = cfg["full_heun_steps"]
        path.mkdir(parents=True, exist_ok=True)
        export_native = rung == "D" if export_native is None else export_native
        native = path / "predictions_native.npz" if export_native else None
        result = evaluator.generated(clips, steps, semantic=True, prediction_file=native)
        if native is not None and (rung == "D" or select):
            write_paper_bundle(path, native, result, clips, self.packed)
        full_dev = None
        if full_dev_clips is not None:
            full_dir = path / "full_dev"
            full_dir.mkdir(exist_ok=True)
            archive = full_dir / "predictions_native.npz"
            full_dev = evaluator.generated(full_dev_clips, steps, semantic=True,
                                           prediction_file=archive)
            write_paper_bundle(full_dir, archive, full_dev, full_dev_clips, self.packed)
            write_json(full_dir / "metrics.json", full_dev)
            full_dev = {"metrics": str(full_dir / "metrics.json"),
                        "predictions": str(archive), "sha256": sha256(archive)}
        oracle = evaluator.oracle(codec, self.screen)
        diagnostics = self.screen if diagnostic_clips is None else diagnostic_clips
        aligned = evaluator.generated(diagnostics, steps, length_mode="oracle")
        shuffled = evaluator.generated(diagnostics, steps, length_mode="oracle",
                                       shuffle_seed=cfg["seed"])
        changed = {k for k, donor in shuffled["caption_donor"].items() if donor != k}
        gap = paired_delta({k: shuffled["per_clip"][k] for k in changed},
                           {k: aligned["per_clip"][k] for k in changed}, {HAND: 1},
                           seed=cfg["seed"], draws=cfg["bootstrap_draws"], score="raw")
        gap["changed_caption_fraction"] = shuffled["changed_caption_fraction"]
        t.identity = codec_id | {"flow_sha256": sha256(flow_path)}
        model_path = path / "model.pt" if save_model else None
        if model_path is not None:
            save_inference(t, model_path)
        seconds = time.monotonic() - started
        payload = {"predicted": result, "oracle": oracle, "oracle_length": aligned,
                   "shuffled": shuffled, "shuffle_gap": gap,
                   "checkpoint": str(model_path) if model_path is not None else None,
                   "downstream": {"codec": limits["codec"], "flow": limits["flow"],
                                  "selection": "dev early stopping" if select else "fixed final step",
                                  "heun_steps": steps},
                   "checkpoints": {k: {"path": str(p), "sha256": sha256(p)} for k, p in (
                       ("teacher", teacher_path), ("codec", codec_path), ("flow", flow_path),
                       ("length", length_path), ("model", model_path)) if p is not None},
                   "predictions": {"path": str(native), "sha256": sha256(native)} if native else None,
                   "full_dev": full_dev,
                   "result_path": str(report),
                   "wall_seconds": seconds, "latent_spectrum": str(spectrum),
                   "geometry_provisional": self.bt_specs is None}
        write_json(report, payload)
        charge = max(0., seconds - 3600 * (self.gpu_hours() - before_stages)) \
            if charge_overhead_only else seconds
        self.charge(f"pilot/{name}/{rung}", charge, seed=t.seed,
                    includes_stage_training=not charge_overhead_only)
        return payload

    def limits(self, rung):
        """Rung budgets after any uniform pilot extension decided at A1 (§6.1)."""
        limits = dict(self.cfg["rungs"][rung])
        path = self.output / f"seed{self.trainer.seed}" / "pilot_extension.json"
        if rung in ("A", "B") and path.exists():
            ext = read_json(path)
            limits["codec"] = max(limits["codec"], ext["codec"])
            limits["flow"] = max(limits["flow"], ext["flow"])
        return limits

    def reference_probe(self, step, fallback):
        """Return J-only's probe at ``step``, loading from disk after a resume or in tracks."""
        if step not in self.reference_probes:
            path = (self.output / f"seed{self.trainer.seed}" / "J-only" / "ssl"
                    / f"probe{step:06d}.json")
            if path.exists():
                self.reference_probes[step] = read_json(path)
        return self.reference_probes.get(step, fallback)

    # ------------------------------------------------------------------ candidate evaluation
    def evaluate(self, name, rung, length_path, random, *, clips, teacher_step=None, limits=None,
                 label=None):
        """SSL to the rung budget, probes, Full-H (A), pilot generation; one result row."""
        t, cfg = self.trainer, self.cfg
        limits = limits or self.limits(rung)
        steps = {limits["ssl"]} | ({4000} if rung == "A" and limits["ssl"] > 4000 else set())
        if rung == "D":
            steps |= {cfg["rungs"]["C"]["ssl"]}
        _, probes, _ = self.train_ssl(name, limits["ssl"], probe_steps=steps)
        stage = self.output / f"seed{t.seed}" / name / "ssl"
        step = teacher_step or limits["ssl"]
        teacher = stage / f"step{step:06d}.pt"
        probe = probes[step]
        row = {"candidate": name, "rung": label or rung, "seed": t.seed, "teacher_step": step,
               "teacher_sha256": sha256(teacher), "weights": self.weights(name),
               "probe": probe["metrics"], "probe_steps": {s: p["metrics"] for s, p in probes.items()},
               "issues": representation_guards(
                   probe, self.reference_probe(step, probe), random)}
        row["representation_issues"] = list(row["issues"])
        if name == "J-only":
            self.reference_probes[step] = probe
        if rung == "A":
            full = self.full_h(name, teacher, limits["full"], label or rung)
            row["full_h_oracle"] = full["metrics"]
        if row["issues"]:
            return row, None
        result = self.pilot(name, rung, teacher, length_path, clips=clips, limits=limits,
                            label=label)
        row |= {"predicted": result["predicted"]["metrics"], "oracle": result["oracle"]["metrics"],
                "oracle_length": result["oracle_length"]["metrics"],
                "shuffle_gap": result["shuffle_gap"], "checkpoint": result["checkpoint"],
                "downstream": result["downstream"], "wall_seconds": result["wall_seconds"]}
        return row, result

    def judge(self, rows, results, reference="J-only"):
        """E_geo vs J at the same rung, paired CI, guards; transfer rows for core groups."""
        cfg = self.cfg
        if reference not in results:
            raise ValueError("J-only must have a finite generation result at every rung")
        ref = results[reference]["predicted"]
        probe_ref = rows[reference]["probe"]
        scored = {}
        for name, row in rows.items():
            row["probe_score"] = weighted_log(row["probe"], probe_ref, PROBE_WEIGHTS)
            if name not in results:
                row["score"] = None
                continue
            pred = results[name]["predicted"]
            # Re-entrant: issues are rebuilt from the representation guards on every judgement.
            row["issues"] = (list(row.get("representation_issues", row["issues"]))
                             + generation_guards(pred, ref, results[name]["shuffle_gap"]))
            if self.bt_specs is not None:
                bt = compare(pred["internal_bt"], ref["internal_bt"], cfg["bootstrap_draws"],
                             cfg["seed"])
                row["internal_bt_delta"] = bt
                row["semantic_status"] = "internal_bt"
                for corpus, delta in bt.items():
                    if delta["delta_bleu4"] < -1:
                        row["issues"].append(f"{corpus} internal BLEU below J minus one")
            else:
                row["semantic_status"] = "unknown"
            ci = paired_delta(pred["per_clip"], ref["per_clip"], GEO, seed=cfg["seed"],
                              draws=cfg["bootstrap_draws"])
            row |= {"score": macro_geo(pred, ref), "paired_ci95": ci["ci95"],
                    "relative_improvement_pct": float(100 * (1 - np.exp(macro_geo(pred, ref))))}
            scored[name] = {"per_clip": pred["per_clip"], "score": row["score"],
                            "issues": row["issues"], "semantic_status": row["semantic_status"]}
        singles = [n for n in scored if n.endswith("-only") and n != "R-only"]
        groups = []
        for name in scored:
            try:
                size = len(fam.families_of(name))
            except ValueError:
                continue  # legacy/extension rows are not core subsets
            if name.endswith("-only") or name == "REF5" or size < 2:
                continue
            groups.append(transfer.group_contrasts(name, scored, seed=cfg["seed"],
                                                   draws=cfg["bootstrap_draws"],
                                                   margin=transfer.MARGIN, singles=singles))
        return scored, groups

    # ------------------------------------------------------------------ rungs
    def screening(self, priority, length_path, random):
        """A1-A4 at 8k: singles, pairs, triples, adaptive triple, quad, optional C0."""
        cfg = self.cfg
        seed_path = self.output / f"seed{self.trainer.seed}"
        report = seed_path / "rung_A.json"
        if report.exists():
            return read_json(report)
        rows, results, plan = {}, {}, []

        def run(names, phase):
            for name in names:
                if name in rows:
                    continue
                plan.append({"phase": phase, "candidate": name})
                rows[name], result = self.evaluate(name, "A", length_path, random, clips=self.screen)
                if result is not None:
                    results[name] = result

        singles = [single(f) for f in cfg["search"]["singles"]]
        run(["J-only", *[n for n in singles if n != "J-only"]], "A1")
        self.extend_pilots(rows, results)
        if self.limits("A") != cfg["rungs"]["A"]:
            rows, results, plan = {}, {}, []
            run(["J-only", *[n for n in singles if n != "J-only"]], "A1-extended")
        decisions = priority["decisions"]
        pairs = [fam.candidate_id(p) for p in ranking.PROTECTED_PAIRS]
        pairs += [g for g in (decisions.get("P-best"), decisions.get("P-discord")) if g]
        run(pairs, "A2")
        triples = [fam.candidate_id(t) for t in ranking.PROTECTED_TRIPLES]
        run(triples, "A3")
        scored, groups = self.judge(rows, results)
        notes = {}
        if cfg["search"]["adaptive_triple"]:
            trained = [n for n in scored if len(n.split("-")) == 2 and not n.endswith("-only")]
            # Only a pair with a non-negative contrast vs its best constituent is a parent.
            useful = [g["candidate"] for g in groups if g["size"] == 2 and
                      (g.get("delta_best") or -1) > -transfer.MARGIN]
            choice = ranking.adaptive_triple(priority["rows"], [n for n in trained if n in useful])
            notes["adaptive_triple"] = choice
            if choice:
                run([choice["group"]], "A3-adaptive")
                scored, groups = self.judge(rows, results)
        quad = None
        if cfg["search"]["max_adaptive_quad"]:
            triples_seen = [g for g in groups if g["size"] == 3 and g.get("marginal")]
            improving = [g for g in triples_seen if any(
                m["MC"] > transfer.MARGIN and m["ci95"][0] > 0 for m in g["marginal"].values())]
            if improving:
                best = max(improving, key=lambda g: (g["q"], g["candidate"]))
                quad = ranking.adaptive_quad(priority["rows"], best["candidate"], list(scored))
            notes["quad"] = quad or "no triple shows a positive parent contrast; no quad"
            if quad:
                run([quad["group"]], "A4")
        if cfg["search"]["optional_c0"]:
            run(["C0"], "A4-C0")
        for name in cfg["search"].get("legacy", []):
            run([name], "A4-legacy")
        scored, groups = self.judge(rows, results)
        result = self.summarize("A", rows, groups, priority, plan, notes)
        write_json(report, result)
        return result

    def extend_pilots(self, rows, results):
        """If the codec or flow pilot is inadequate for every single, extend all pilots (§6.1)."""
        cfg = self.cfg
        path = self.output / f"seed{self.trainer.seed}" / "pilot_extension.json"
        if path.exists() or not results:
            return
        ext = cfg["pilot_extension"]
        limits = cfg["rungs"]["A"]
        codec_bad = all(
            weighted_log(rows[n]["oracle"], rows[n]["full_h_oracle"], {HAND: 1.}) >
            math.log1p(ext["codec_oracle_tolerance"]) for n in results)
        flow_bad = all(results[n]["shuffle_gap"]["ci95"][0] <= 0 or
                       results[n]["predicted"].get("speed_ratio", 1.) <
                       ext["static_speed_ratio"] for n in results)
        codec = ext["codec"] if codec_bad else limits["codec"]
        flow = limits["flow"]
        if flow_bad:
            flow = ext["flow"][0]
        if (codec, flow) != (limits["codec"], limits["flow"]):
            write_json(path, {"codec": codec, "flow": flow, "codec_inadequate_all": codec_bad,
                              "flow_inadequate_all": flow_bad,
                              "rule": "uniform extension for every candidate; no rejection for an"
                                      " undertrained pilot"})

    def summarize(self, rung, rows, groups, priority, plan, notes=None):
        seed_path = self.output / f"seed{self.trainer.seed}"
        validity = transfer.signal_validity(priority["rows"], groups)
        regret = transfer.regret_and_recall(priority["rows"], groups)
        probe = {n: r["probe_score"] for n, r in rows.items() if r.get("score") is not None}
        actual = {n: r["score"] for n, r in rows.items() if r.get("score") is not None}
        hours = self.gpu_hours()
        summary_rows = []
        by_name = {g["candidate"]: g for g in groups}
        for name, row in rows.items():
            g = by_name.get(name, {})
            summary_rows.append({
                "candidate": name, "rung": rung, "seed": row["seed"], "e_geo": row.get("score"),
                "q": None if row.get("score") is None else -row["score"],
                "metrics": row.get("predicted"), "probe_score": row.get("probe_score"),
                "delta_i": {k: v["delta_q"] for k, v in g.get("delta_i", {}).items()},
                "delta_best": g.get("delta_best"), "delta_best_ci95": g.get("delta_best_ci95"),
                "delta_global": g.get("delta_global"), "transfer_vs_best": g.get("transfer_vs_best"),
                "marginal": g.get("marginal"), "semantic_status": row.get("semantic_status"),
                "issues": row["issues"], "cumulative_gpu_hours": hours})
        write_csv(seed_path / f"transfer_summary_{rung}.csv", summary_rows)
        write_csv(seed_path / f"signal_validity_{rung}.csv", validity)
        write_csv(seed_path / f"representation_metrics_{rung}.csv", [
            {"candidate": n, "rung": rung, "teacher_step": r["teacher_step"],
             "teacher_sha256": r["teacher_sha256"], "probe": r["probe"],
             "full_h_oracle": r.get("full_h_oracle"), "compact_oracle": r.get("oracle")}
            for n, r in rows.items()])
        per_clip = []
        for n, r in rows.items():
            if r.get("checkpoint") is None:
                continue
            result = read_json(Path(r["checkpoint"]).parent / "result.json")
            for key, metrics in result["predicted"]["per_clip"].items():
                per_clip.append({"candidate": n, "rung": rung, "seed": r["seed"], "id": key}
                                | metrics)
        if per_clip:
            write_parquet(seed_path / f"generation_per_clip_{rung}.parquet", per_clip)
        return {"rung": rung, "seed": self.trainer.seed, "plan": plan, "candidates": rows,
                "groups": groups, "signal_validity_rows": len(validity), "regret": regret,
                "proxy_to_generation": rank_transfer(probe, actual),
                "priority_to_generation": rank_transfer(
                    {r["group"]: -r["P_priority"] for r in priority["rows"]
                     if r["P_priority"] is not None}, actual),
                "notes": notes or {}, "gpu_hours": hours}

    def promote(self, previous, cap, rung):
        """Promotion within ``cap`` arms *including* required controls (07 §6.1, §6.3).

        J-only is always kept.  Feasible arms enter by E_geo; a group enters only together with
        its best constituent and measured parents (otherwise its transfer claim would be
        unmatched).  One slot is reserved for a rescue counterexample: the feasible arm whose
        locked within-size priority disagrees most with its observed within-size outcome.  When
        the early ranking transferred poorly (Spearman < .5) the cap widens by one.
        """
        rows, groups = previous["candidates"], {g["candidate"]: g for g in previous["groups"]}
        scored = {n for n, r in rows.items() if r.get("score") is not None}
        feasible = sorted((n for n in scored if not rows[n]["issues"]),
                          key=lambda n: (rows[n]["score"], n))
        spearman = previous["priority_to_generation"].get("spearman")
        widened = spearman is not None and spearman < .5
        cap = cap + int(widened)
        # Reserve one slot for the rescue arm when any discordant arm exists at all.
        budget = cap - int(self.rescue(rows, feasible) is not None)
        chosen, reasons = ["J-only"], {"J-only": "reference denominator"}
        for name in feasible:
            if name in chosen:
                continue
            controls = [c for c in self.controls(name, groups.get(name) or {}, scored)
                        if c not in chosen]
            if len(chosen) + 1 + len(controls) > budget:
                reasons[name] = "not promoted: arm plus its required controls exceed the cap"
                continue
            chosen.append(name)
            reasons[name] = "ranked by E_geo among feasible arms"
            for c in controls:
                chosen.append(c)
                reasons[c] = f"required control for {name}"
        rescue = self.rescue(rows, feasible, exclude=chosen)
        if rescue is not None:
            chosen.append(rescue)
            missing = [c for c in self.controls(rescue, groups.get(rescue) or {}, scored)
                       if c not in chosen]
            reasons[rescue] = ("rescue counterexample (locked priority vs outcome discordance)"
                               + (f"; controls {missing} not promoted, no transfer claim"
                                  if missing else ""))
        reasons["_cap"] = {"cap": cap, "widened_for_weak_transfer": widened,
                           "priority_spearman": spearman}
        return chosen, reasons

    def controls(self, name, group, available):
        """Best constituent and measured parents.  After rung A not every single of a group is
        re-measured, so the best constituent fixed at rung A (all singles measured) is kept."""
        best = group.get("best_constituent") or self.anchor_constituent(name)
        names = (best, *[m["parent"] for m in (group.get("marginal") or {}).values()])
        return list(dict.fromkeys(c for c in names if c and c in available))

    def anchor_constituent(self, name):
        path = self.output / f"seed{self.cfg['seed']}" / "rung_A.json"
        if not path.exists():
            return None
        return next((g.get("best_constituent") for g in read_json(path)["groups"]
                     if g["candidate"] == name), None)

    def rescue(self, rows, feasible, exclude=()):
        """Feasible arm (not already chosen) with the largest |priority - outcome| rank gap."""
        priority = {r["group"]: r for r in self.locked_priority()["rows"]}
        gaps = {}
        for size in {priority[n]["size"] for n in feasible if n in priority}:
            members = [n for n in feasible if n in priority and priority[n]["size"] == size
                       and priority[n]["P_priority"] is not None]
            if len(members) < 2:
                continue
            outcome = ranking.midrank({n: -rows[n]["score"] for n in members})
            for n in members:
                if n not in exclude:
                    gaps[n] = abs(priority[n]["P_priority"] - outcome[n])
        if not gaps:
            return None
        return max(gaps, key=lambda n: (gaps[n], ranking._neg_id(n)))

    def locked_priority(self):
        path = self.output / f"seed{self.cfg['seed']}" / "group_priority.json"
        return read_json(path)["content"]

    def later_rung(self, rung, active, length_path, random, priority, *, seed):
        seed_path = self.output / f"seed{seed}"
        report = seed_path / f"rung_{rung}.json"
        if report.exists():
            result = read_json(report)
            if result["active"] != active:
                raise ValueError(f"Persisted rung {rung} has a different cohort")
            return result
        clips = self.confirm if rung == "D" else self.screen
        rows, results = {}, {}
        for name in active:
            teacher_step = None
            if rung == "D":
                teacher_step = self.final_teacher(name, random)
            rows[name], result = self.evaluate(name, rung, length_path, random, clips=clips,
                                               teacher_step=teacher_step)
            if result is not None:
                results[name] = result
        _, groups = self.judge(rows, results)
        result = self.summarize(rung, rows, groups, priority, [{"phase": rung, "candidate": n}
                                                               for n in active])
        result["active"] = active
        write_json(report, result)
        return result

    def final_teacher(self, name, random):
        """D teacher: 80k unless its probe is >2% worse than 40k or fails a guard (v2 rule)."""
        cfg = self.cfg
        last, earlier = cfg["rungs"]["D"]["ssl"], cfg["rungs"]["C"]["ssl"]
        _, probes, _ = self.train_ssl(name, last, probe_steps={earlier, last})
        _, ref, _ = self.train_ssl("J-only", last, probe_steps={earlier, last})
        score = {s: (bool(representation_guards(probes[s], ref[s], random)),
                     weighted_log(probes[s]["metrics"], ref[s]["metrics"], PROBE_WEIGHTS))
                 for s in (earlier, last)}
        if not score[last][0] and score[last][1] <= score[earlier][1] + math.log(1.02):
            return last
        return min(score, key=lambda s: (score[s], -s))

    # ------------------------------------------------------------------ driver
    def execute(self, until):
        cfg = self.cfg
        seed = cfg["seed"]
        self.prepare(seed)
        print("A0 audit ready", flush=True)
        if until == "audit":
            return {"phase": "audit", "audit": str(self.shared / "mask_audit.json")}
        priority = self.reference()
        print("REF5 affinity ranking locked", flush=True)
        if until == "reference":
            return {"phase": "reference", "priority": priority["decisions"]}
        seed_path = self.output / f"seed{seed}"
        random_model = initialize(seed, self.trainer.encoder).to(self.trainer.device).eval()
        random = self.probe(random_model, seed_path / "random_probe.json")
        del random_model
        length = self.duration()
        result = self.screening(priority, length, random)
        if until == "A":
            return result
        for rung in "BC":
            active, reasons = self.promote(result, cfg["rungs"][rung]["max_promote"], rung)
            write_json(seed_path / f"promotion_{rung}.json", {"active": active, "reasons": reasons})
            print(f"Rung {rung}; active={','.join(active)}", flush=True)
            result = self.later_rung(rung, active, length, random, priority, seed=seed)
            if rung == until:
                return result
        active, reasons = self.promote(result, cfg["rungs"]["D"]["max_promote"], "D")
        write_json(seed_path / "promotion_D.json", {"active": active, "reasons": reasons})
        repeats = [self.later_rung("D", active, length, random, priority, seed=seed)]
        for extra in cfg["confirm_seeds"]:
            self.scorer = None
            self.prepare(extra)
            extra_path = self.output / f"seed{extra}"
            extra_path.mkdir(parents=True, exist_ok=True)
            rand = initialize(extra, self.trainer.encoder).to(self.trainer.device).eval()
            extra_random = self.probe(rand, extra_path / "random_probe.json")
            del rand
            repeats.append(self.later_rung("D", active, self.duration(), extra_random, priority,
                                           seed=extra))
        return self.lock(repeats, active)

    def lock(self, repeats, active):
        """Dev-only final lock; within 2% of the best prefer fewer families (07 §7.2)."""
        rows = {}
        for name in active:
            records = [r["candidates"][name] for r in repeats]
            scores = [r.get("score") for r in records]
            finite = [s for s in scores if s is not None]
            rows[name] = {"mean_e_geo": float(np.mean(finite)) if len(finite) == len(scores) else None,
                          "std_e_geo": float(np.std(finite, ddof=1)) if len(finite) > 1 else None,
                          "seeds": {str(r["seed"]): rec for r, rec in zip(repeats, records,
                                                                         strict=True)},
                          "eligible": all(not rec["issues"] for rec in records)
                          and len(finite) == len(scores)}
        alternatives = [n for n in active if n != "J-only" and rows[n]["eligible"]
                        and rows[n]["mean_e_geo"] < -transfer.MARGIN
                        and all(r["paired_ci95"][1] < 0 for r in rows[n]["seeds"].values())]

        def size(name):
            try:
                return len(fam.families_of(name))
            except ValueError:
                return len(self.weights(name))

        winner = None
        if alternatives:
            best = min(rows[n]["mean_e_geo"] for n in alternatives)
            near = [n for n in alternatives if rows[n]["mean_e_geo"] - best <= math.log(1.02)]
            winner = min(near, key=lambda n: (size(n), rows[n]["mean_e_geo"], n))
        locked = {"identity": self.identity, "seed_count": len(repeats),
                  "status": "finalist geometry" + (" with internal BT" if self.bt_specs else " only")
                  if winner else "no demonstrated winner; best observed single kept",
                  "winner": winner, "reference": "J-only", "candidates": rows,
                  "selection_inputs": "development only (dev_confirm at D)",
                  "selection_rule": "E_geo < -log(.98) vs J with every seed CI < 0; within 2% of"
                                    " the best prefer fewer families",
                  "soke_bt_bleu4": None, "prior_test_access": "legacy seed17 already observed",
                  "gpu_hours": self.gpu_hours()}
        allowed = ("J-only", winner) if winner else ("J-only",)
        locked["permitted_test_checkpoints"] = {
            str(run["seed"]): {a: {"path": run["candidates"][a]["checkpoint"],
                                   "sha256": sha256(Path(run["candidates"][a]["checkpoint"]))}
                               for a in allowed if run["candidates"][a].get("checkpoint")}
            for run in repeats}
        freeze(self.output / "final_lock.json", locked)
        return locked


def v2_grid(budget, interval):
    if min(budget, interval) < 1:
        raise ValueError("Positive stage budget and interval required")
    return sorted({*range(interval, budget + 1, interval), budget})


def extension_policies(background_name, cfg):
    """Matched extension rows (Ext-M0/M1, KIN, X08, Cs) on a chosen core background (§8)."""
    return extensions.replacement_policies(resolve(background_name, cfg))


__all__ = ["AffinityStudy", "AffinityTrainer", "config", "resolve", "extension_policies",
           "calibrate_random"]
