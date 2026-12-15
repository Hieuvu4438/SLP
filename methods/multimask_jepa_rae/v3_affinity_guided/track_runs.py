"""Conditional tracks run after the core rungs (protocol 07 §5.3, §6.3, §7.3, §8, §10).

Every track is evaluated at the rung-A fidelity (8k SSL, codec 4k, flow 8k, dev_screen,
Heun25, predicted duration) against arms already measured at that fidelity, so contrasts are
matched.  Each writes ``seedS/tracks/<name>.json``; nothing here touches the test split.

``extension``     §8 matched replacement rows on the best core background (+ X08 cells).
``legacy``        §8.4 exact v2 C0-C3 rows and the awareness interaction ``Q0-Q2-Q3+Q1``.
``rmatch``        §5.3 Rmatch(S): same realized per-part counts, no structure.
``exposure``      §5.3 group at 2x updates (per-family exposure of singles; not compute-fair).
``intervention``  §7.3 PCGrad and fixed loss reweighting vs plain training of the same group.
``cka``           §6.3 linear CKA of each group's teacher vs its constituents' teachers.
``mae``           §10.2 Method A: MAE codec + latent flow; MAE gradient bank with clean branch.
``pose``          §10.1 Method B: raw-pose FM with/without frozen teacher regularizer.
"""

import time
from contextlib import contextmanager
from pathlib import Path

import torch

from ..encoder import patch_views
from ..soke_eval import sha256, write_json
from ..v2_controlled_native25.optimize import initialize
from ..v2_controlled_native25.study import read_json
from . import analysis, measure, ranking, tracks, transfer
from .affinity import jsonable
from . import families as fam

TRACKS = ("extension", "legacy", "rmatch", "exposure", "intervention", "cka", "mae", "pose")


class TrackRuns:
    """Mixin for ``AffinityStudy``; expects the core rung A report to exist."""

    # ------------------------------------------------------------------ shared helpers
    def track_dir(self):
        path = self.output / f"seed{self.trainer.seed}" / "tracks"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def rung_a(self):
        path = self.output / f"seed{self.trainer.seed}" / "rung_A.json"
        if not path.exists():
            raise FileNotFoundError("Tracks need the completed rung A screening")
        report = read_json(path)
        rows = report["candidates"]
        results = {n: read_json(Path(r["checkpoint"]).parent / "result.json")
                   for n, r in rows.items() if r.get("checkpoint")}
        return report, rows, results

    def core_ranked(self, rows):
        """Feasible core arms at rung A by E_geo (R-only and legacy rows excluded)."""
        core = []
        for name, row in rows.items():
            try:
                fam.families_of(name)
            except ValueError:
                continue
            if name != "R-only" and row.get("score") is not None and not row["issues"]:
                core.append(name)
        return sorted(core, key=lambda n: (rows[n]["score"], n))

    def background(self, rows):
        chosen = self.cfg["tracks"]["background"]
        if chosen != "auto":
            return chosen
        ranked = self.core_ranked(rows)
        if not ranked:
            raise ValueError("No feasible core background at rung A")
        return ranked[0]

    def groups(self, rows):
        chosen = self.cfg["tracks"]["groups"]
        if chosen != "auto":
            return list(chosen)
        ranked = [n for n in self.core_ranked(rows) if len(fam.families_of(n)) > 1]
        return ranked[:self.cfg["tracks"]["max_groups"]]

    def run_arms(self, names, label, *, limits=None):
        """Evaluate arms at rung-A fidelity and re-judge them with the rung-A pool.

        Track arm rows persist in ``tracks/arms.json`` (keyed by arm and fidelity label), so a
        re-run reuses them; the core ``rung_A.json`` is never rewritten.
        """
        _, rows, results = self.rung_a()
        random = read_json(self.output / f"seed{self.trainer.seed}" / "random_probe.json")
        cache_path = self.track_dir() / "arms.json"
        cache = read_json(cache_path) if cache_path.exists() else {}
        length = None
        for name in names:
            key = name if limits is None else f"{name}@{label}"
            if key in rows:
                continue
            if key not in cache:
                length = length or self.duration()
                row, _ = self.evaluate(name, "A", length, random, clips=self.screen,
                                       limits=limits, label=label)
                cache[key] = row
                write_json(cache_path, cache)
            rows[key] = dict(cache[key])
            if rows[key].get("checkpoint"):
                results[key] = read_json(Path(rows[key]["checkpoint"]).parent / "result.json")
        scored, groups = self.judge(rows, results)
        return rows, results, scored, groups

    def contrast(self, scored, a, b):
        if a not in scored or b not in scored:
            return {"status": "unavailable", "missing": [n for n in (a, b) if n not in scored]}
        d = transfer.contrast(scored[a], scored[b], seed=self.cfg["seed"],
                              draws=self.cfg["bootstrap_draws"])
        return d | {"candidate": a, "reference": b,
                    "class": transfer.classify(d["delta_q"], d["ci95"],
                                               guards_ok=not scored[a]["issues"])}

    def save(self, name, payload):
        payload = payload | {"gpu_hours": self.gpu_hours(), "fidelity": self.cfg["rungs"]["A"]}
        write_json(self.track_dir() / f"{name}.json", payload)
        return payload

    def track(self, name):
        if name == "all":
            return {n: self.track(n) for n in TRACKS}
        return getattr(self, f"track_{name}")()

    # ------------------------------------------------------------------ §8 extensions
    def track_extension(self):
        _, rows, _ = self.rung_a()
        bg = self.background(rows)
        opts = self.cfg["tracks"]["extension"]
        available = set(self.weights_table(bg))
        names = [f"{r}@{bg}" for r in opts["rows"] if r in available]
        if opts["factorial"]:
            names += [f"Ext-X08-{c}@{bg}" for c in ("00", "10", "01", "11")
                      if f"Ext-X08-{c}" in available]
        rows, results, scored, _ = self.run_arms(names, "A")
        contrasts = {n: {"vs_parent": self.contrast(scored, n, bg),
                         "vs_J": self.contrast(scored, n, "J-only")} for n in names}
        pairs = {"M1_vs_M0": ("Ext-M1", "Ext-M0"), "K1_vs_K0": ("Ext-K1", "Ext-K0"),
                 "KA_vs_K0A": ("Ext-KA-only", "Ext-K0A-only"),
                 "KB_vs_K0B": ("Ext-KB-only", "Ext-K0B-only"),
                 "Gnear_vs_G0": ("Ext-Gnear", "Ext-G0")}
        matched = {k: self.contrast(scored, f"{a}@{bg}", f"{b}@{bg}") for k, (a, b) in pairs.items()
                   if f"{a}@{bg}" in names and f"{b}@{bg}" in names}
        out = {"background": bg, "arms": names, "contrasts": contrasts, "matched": matched}
        if opts["factorial"]:
            out["x08_interaction"] = transfer.factorial(
                {n: {"per_clip": results[n]["predicted"]["per_clip"]} for n in results},
                {c: f"Ext-X08-{c}@{bg}" for c in ("00", "10", "01", "11")},
                seed=self.cfg["seed"], draws=self.cfg["bootstrap_draws"])
        return self.save("extension", out)

    def weights_table(self, background):
        from .extensions import replacement_policies
        return replacement_policies(self.weights(background))

    def track_legacy(self):
        """Exact v2 C0-C3 and their interaction I; events from FAST boundaries when configured,
        else the v2 motion-event heuristic (labelled, not lexical)."""
        names = ["C0", "C1", "C2", "C3"]
        if self.trainer.legacy_audit is None:
            self.trainer.legacy_audit = self.legacy_calibration()
        _, results, scored, _ = self.run_arms(names, "A")
        cells = {"11": "C0", "10": "C2", "01": "C3", "00": "C1"}
        inter = transfer.factorial({n: {"per_clip": results[n]["predicted"]["per_clip"]}
                                    for n in results}, cells, seed=self.cfg["seed"],
                                   draws=self.cfg["bootstrap_draws"])
        return self.save("legacy", {"arms": names, "interaction_C0_C2_C3_C1": inter,
                                    "vs_J": {n: self.contrast(scored, n, "J-only") for n in names},
                                    "segmentation": self.trainer.legacy_audit.get(
                                        "segmentation", "motion_event_heuristic"),
                                    "boundary_sha256": self.trainer.legacy_audit.get(
                                        "boundary_sha256")})

    # ------------------------------------------------------------------ §5.3 controls
    def track_rmatch(self):
        _, rows, _ = self.rung_a()
        groups = self.groups(rows)
        names = [f"Rm@{g}" for g in groups]
        _, _, scored, _ = self.run_arms(names, "A")
        return self.save("rmatch", {"groups": groups, "structure_vs_ratio": {
            g: self.contrast(scored, g, f"Rm@{g}") for g in groups}})

    def track_exposure(self):
        _, rows, _ = self.rung_a()
        groups = self.groups(rows)
        out = {}
        for m in self.cfg["tracks"]["exposure"]["multipliers"]:
            limits = dict(self.limits("A"))
            limits["ssl"] = int(m * limits["ssl"])
            label = f"A-exposure{m:g}x"
            _, _, scored, _ = self.run_arms(groups, label, limits=limits)
            for g in groups:
                singles = [fam.candidate_id((f,)) for f in fam.families_of(g)]
                out[f"{g}@{label}"] = {
                    "vs_same_budget_group": self.contrast(scored, f"{g}@{label}", g),
                    "vs_singles": {s: self.contrast(scored, f"{g}@{label}", s) for s in singles},
                    "note": "per-family exposure matched to singles; not compute-fair"}
        return self.save("exposure", {"groups": groups, "rows": out})

    def track_intervention(self):
        _, rows, _ = self.rung_a()
        groups = self.groups(rows)
        priority = {r["group"]: r for r in self.locked_priority()["rows"]}
        kinds = self.cfg["tracks"]["intervention"]["kinds"]
        names = [f"{g}+{k}" for g in groups for k in kinds]
        _, _, scored, _ = self.run_arms(names, "A")
        out = {}
        for g in groups:
            row = priority.get(g, {})
            out[g] = {"GCR_mean": row.get("GCR_mean"), "GCS_mean": row.get("GCS_mean"),
                      **{k: self.contrast(scored, f"{g}+{k}", g) for k in kinds}}
        return self.save("intervention", {"groups": groups, "rows": out, "note": (
            "recovery under PCGrad/reweighting supports but does not establish interference")})

    # ------------------------------------------------------------------ §6.3 CKA
    @torch.no_grad()
    def teacher_features(self, path, clips):
        teacher = self.teacher(path)
        rows = {i: [] for i in range(3)}
        for cpu in self.dev_clean.sequential(clips):
            batch = cpu.to(self.trainer.device)
            x = self.trainer.normalized(batch)
            h = teacher(x, batch.available, batch.available, batch.valid).float()
            observed = patch_views(batch.available, teacher.patch).any(-1)
            for i, part in enumerate((slice(0, 10), slice(10, 25), slice(25, 40))):
                rows[i].append(h[:, :, part][observed[:, :, part]].cpu())
        return {i: torch.cat(v) for i, v in rows.items()}

    def track_cka(self):
        _, rows, _ = self.rung_a()
        stage = self.cfg["rungs"]["A"]["ssl"]
        cache, out = {}, {}

        def features(name):
            if name not in cache:
                path = self.output / f"seed{self.trainer.seed}" / name / "ssl" / f"step{stage:06d}.pt"
                cache[name] = self.teacher_features(path, self.check_dev)
            return cache[name]

        for name in rows:
            try:
                family = fam.families_of(name)
            except ValueError:
                continue
            if len(family) < 2:
                continue
            for f in family:
                single = fam.candidate_id((f,))
                if single in rows:
                    a, b = features(name), features(single)
                    out[f"{name}|{single}"] = {part: tracks.cka(a[i], b[i]) for i, part in
                                               enumerate(("body", "left", "right"))}
        return self.save("cka", {"pairs": out, "clips": [c.key for c in self.check_dev],
                                 "note": "same clean clips/positions; high CKA is not proof of"
                                         " redundancy"})

    # ------------------------------------------------------------------ §10.2 Method A
    def mae_candidates(self, rows):
        chosen = self.cfg["tracks"]["mae"]["candidates"]
        if chosen != "auto":
            return list(chosen)
        groups = [n for n in self.core_ranked(rows) if len(fam.families_of(n)) > 1][:2]
        return ["clean-only", "R-only", "J-only", *groups]

    def train_mae(self, name, stop, snapshots=()):
        t, opts = self.trainer, self.cfg["tracks"]["mae"]
        weights = {"J": 100.0} if name == "clean-only" else self.weights(name)
        t.mae_clean = 1.0 if name == "clean-only" else opts["clean_probability"]
        stage = self.output / f"seed{t.seed}" / "mae" / name / "mae"
        model = initialize(t.seed, lambda: tracks.MAECodec(
            t.encoder(), t.geometry.distances, **self.hp["codec"]).to(t.device))
        started = time.monotonic()
        path = t.optimize("MAE", model, self.ssl_source, stop, self.hp["stages"]["c1"], stage,
                          self.identity | {"weights": weights, "clean": t.mae_clean,
                                           "method": "A"},
                          seed_offset=0, weights=weights, snapshots=snapshots,
                          checkpoint_every=self.cfg["ssl_checkpoint_every"])
        self.charge(f"mae/{name}/{stop}", time.monotonic() - started, seed=t.seed)
        t.mae_clean = .2
        model.zero_grad(set_to_none=True)
        return model, path

    def track_mae(self):
        _, rows, _ = self.rung_a()
        opts, t = self.cfg["tracks"]["mae"], self.trainer
        length = self.duration()
        mae_rows, results = {}, {}
        for name in self.mae_candidates(rows):
            model, path = self.train_mae(name, opts["ssl"])
            model.eval().requires_grad_(False)
            limits = dict(self.limits("A"))
            result = self.pilot(f"MAE-{name}", "A", path, length, clips=self.screen,
                                limits=limits, label="A-mae", codec=model, codec_path=path)
            mae_rows[name] = {"candidate": name, "seed": t.seed, "checkpoint": str(path),
                              "mae_sha256": sha256(path), "issues": []}
            results[name] = result
        scored = self.judge_plain(mae_rows, results)
        affinity = self.mae_affinity() if opts["affinity"] else None
        return self.save("mae", {"arms": list(mae_rows), "scores": {
            n: {"e_geo_vs_mae_J": r.get("score"), "issues": r["issues"]}
            for n, r in mae_rows.items()},
            "contrasts": {n: self.contrast(scored, n, "J-only") for n in scored if n != "J-only"},
            "clean_only_control": self.contrast(scored, "J-only", "clean-only"),
            "affinity": affinity,
            "note": "MAE ranking is independent of JEPA; no transplanted affinities"})

    def judge_plain(self, rows, results, reference="J-only"):
        """E_geo vs the same-track J and generation guards (no representation probe)."""
        from ..v2_controlled_native25.select import generation_guards, macro_geo, paired_delta
        from ..v2_controlled_native25.evaluate import GEO
        ref = results[reference]["predicted"]
        scored = {}
        for name, row in rows.items():
            pred = results[name]["predicted"]
            row["issues"] = generation_guards(pred, ref, results[name]["shuffle_gap"])
            row["score"] = macro_geo(pred, ref)
            row["paired_ci95"] = paired_delta(pred["per_clip"], ref["per_clip"], GEO,
                                              seed=self.cfg["seed"],
                                              draws=self.cfg["bootstrap_draws"])["ci95"]
            scored[name] = {"per_clip": pred["per_clip"], "score": row["score"],
                            "issues": row["issues"]}
        return scored

    def mae_affinity(self):
        """MAE gradient bank on an MAE REF5 (+20% clean) trajectory at the reference checkpoints."""
        path = self.track_dir() / "mae_affinity.json"
        if path.exists():
            return read_json(path)
        ref, aff, t = self.cfg["reference"], self.cfg["affinity"], self.trainer
        model, _ = self.train_mae("REF5", ref["cap"], snapshots=ref["checkpoints"])
        bank = self.bank()
        stage = self.output / f"seed{t.seed}" / "mae" / "REF5" / "mae"
        families = (fam.CLEAN, *fam.CORE)
        observations = []
        for step in ref["checkpoints"]:
            model.load_state_dict(torch.load(stage / f"step{step:06d}.pt", map_location="cpu",
                                             weights_only=True)["model"])
            meter = measure.MAEMeter(t, model, fam.CORE, eta=aff["virtual_sgd_lr"],
                                     seed=self.cfg["seed"], min_rows=aff["min_common_rows"],
                                     sample_options={"bank": t.r_bank})
            with measure.frozen_measurement(model):
                for entry in bank["batches"]:
                    cpu_B = measure.bank_batch(self.ssl_source, entry, "B", self.hp["patch"])
                    cpu_V = measure.bank_batch(self.dev_ssl, entry, "V", self.hp["patch"])
                    for draw in range(aff["mask_draws"]):
                        record, _ = meter.observe({"trajectory": "MAE-REF5", "step": step,
                                                   "batch": entry["batch"], "draw": draw,
                                                   "corpus": entry["corpus"]}, cpu_B, cpu_V)
                        observations.append(record)
        clean = self.cfg["tracks"]["mae"]["clean_probability"]
        groups, weights = [], {}
        for subset in fam.core_subsets((2, 3, 4)):
            g = (fam.CLEAN, *subset)
            groups.append(g)
            weights[g] = {fam.CLEAN: 100 * clean,
                          **{f: 100 * (1 - clean) / len(subset) for f in subset}}
        table = analysis.group_table(observations, list(families), steps=ref["checkpoints"],
                                     groups=groups, weights=weights)
        priority = ranking.priority_table(table, proxies=())
        payload = {"observations": len(observations), "rows": priority,
                   "expected_gradient": "g_total = .2 g_clean + .8 sum p_i g_i"}
        write_json(path, jsonable(payload))
        return payload

    # ------------------------------------------------------------------ §10.1 Method B
    @contextmanager
    def pose_space(self):
        t = self.trainer
        old_dim, old_codec = self.hp["codec"]["latent_dim"], t.codec
        dim = tracks.HAND_DIM * self.hp["patch"]
        self.hp["codec"]["latent_dim"] = t.hp["codec"]["latent_dim"] = dim
        try:
            yield tracks.PoseCodec(self.hp["patch"]).to(t.device)
        finally:
            self.hp["codec"]["latent_dim"] = t.hp["codec"]["latent_dim"] = old_dim
            t.codec, t.pose_teacher = old_codec, None

    def pose_teachers(self, rows):
        chosen = self.cfg["tracks"]["pose"]["teachers"]
        if chosen != "auto":
            return list(chosen)
        groups = [n for n in self.core_ranked(rows) if len(fam.families_of(n)) > 1][:1]
        return ["none", "random", "J-only", *groups]

    def track_pose(self):
        _, rows, _ = self.rung_a()
        opts, t = self.cfg["tracks"]["pose"], self.trainer
        length = self.duration()
        stage = self.cfg["rungs"]["A"]["ssl"]
        results, arm_rows = {}, {}
        descriptor = self.track_dir() / "pose_codec.json"
        write_json(descriptor, {"codec": "pose-space packing", "patch": self.hp["patch"],
                                "dim": tracks.HAND_DIM * self.hp["patch"]})
        for name in self.pose_teachers(rows):
            with self.pose_space() as codec:
                if name == "none":
                    teacher_path = descriptor
                elif name == "random":
                    teacher_path = self.track_dir() / "random_teacher.pt"
                    if not teacher_path.exists():
                        encoder = initialize(t.seed + 700, t.encoder)
                        torch.save({"model": encoder.state_dict()}, teacher_path)
                    encoder = t.encoder()
                    encoder.load_state_dict(torch.load(teacher_path, weights_only=True)["model"])
                    t.pose_teacher = encoder.to(t.device).eval().requires_grad_(False)
                else:
                    teacher_path = (self.output / f"seed{t.seed}" / name / "ssl" /
                                    f"step{stage:06d}.pt")
                    t.pose_teacher = self.teacher(teacher_path).requires_grad_(False)
                t.pose_lambda, t.pose_ramp = opts["lambda"], opts["ramp_updates"]
                limits = dict(self.limits("A")) | {"flow": opts["flow"]}
                results[name] = self.pilot(f"POSE-{name}", "A", teacher_path, length,
                                           clips=self.screen, limits=limits, label="A-pose",
                                           codec=codec, codec_path=descriptor)
            arm_rows[name] = {"candidate": name, "issues": []}
        reference = "none"
        scored = self.judge_plain(arm_rows, results, reference=reference)
        return self.save("pose", {
            "arms": list(arm_rows), "reference": "raw pose FM without teacher",
            "contrasts": {n: self.contrast(scored, n, reference) for n in scored if n != reference},
            "selected_vs_J_teacher": {n: self.contrast(scored, n, "J-only")
                                      for n in scored if n not in ("none", "random", "J-only")},
            "lambda": opts["lambda"], "gate_tau": .5, "ramp_updates": opts["ramp_updates"]})


def summarize_tracks(directory):
    """Collect every finished track JSON (for reporting)."""
    return {p.stem: read_json(p) for p in sorted(Path(directory).glob("*.json"))
            if p.stem in TRACKS}


__all__ = ["TrackRuns", "TRACKS", "summarize_tracks"]
