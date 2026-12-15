"""Executable protocol 08 on the existing native SOKE Method C implementation."""

import math
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from ..soke_eval import sha256, write_json
from ..v2_controlled_native25.audit import observed_patches
from ..v2_controlled_native25.data import cohort
from ..v2_controlled_native25.evaluate import GEO, HAND
from ..v2_controlled_native25.optimize import initialize
from ..v2_controlled_native25.probe import PROBE_WEIGHTS
from ..v2_controlled_native25.select import macro_geo, representation_guards, weighted_log
from ..v2_controlled_native25.study import freeze, read_json
from . import exhaustive_schedule as schedule
from . import exhaustive_signals as signals
from ..v3_affinity_guided import mask_audit, ranking, transfer
from .exhaustive_registry import ExhaustiveTrainer, registry
from ..v3_affinity_guided.study import AffinityStudy, config, write_csv, write_jsonl, write_parquet


def exhaustive_config(path):
    cfg = config(path, overrides=yaml.safe_load((Path(__file__).with_name("exhaustive.yaml")).read_text()))
    if cfg["affinity"]["proxy_txt"] is False:
        cfg["affinity"]["proxy_txt"] = "off"
    options = cfg["exhaustive"]
    rungs = [cfg["rungs"][r] for r in schedule.LADDER.values()]
    for key in ("ssl", "codec", "flow"):
        values = [r[key] for r in rungs]
        if min(values) < 1 or values != sorted(values):
            raise ValueError(f"Budgets must be positive and nondecreasing for {key}")
    if any(a["ssl"] >= b["ssl"] for a, b in zip(rungs, rungs[1:])):
        raise ValueError("Use distinct SSL checkpoints for the five rungs")
    if cfg["reference"]["cap"] != rungs[0]["ssl"] or cfg["refine_updates"]:
        raise ValueError("REF5 must end at L1 and C3 must be off")
    if cfg["custom_policies"] or cfg["legacy_boundaries"]["source"] != "heuristic":
        raise ValueError("Use the fixed protocol 08 registry and labelled heuristic v2 boundaries")
    if not cfg["extensions"]["enabled"]:
        raise ValueError("Registered KIN, MAM and GRM policies require sidecars")
    if not 1 <= options["supplemental_batches"] <= cfg["affinity"]["paired_batches"]:
        raise ValueError("Supplemental measurements must use a subset of the affinity bank")
    return cfg


class ExhaustiveStudy(AffinityStudy):
    protocol = "08 exhaustive low-fidelity native SOKE search; equal core mixtures"
    load_config = staticmethod(exhaustive_config)
    trainer_class = ExhaustiveTrainer

    def registry(self):
        self.policies = registry(self.cfg["exhaustive"]["extended8"])
        return {name: row["requested_weights_pct"] for name, row in self.policies.items()}

    def weights(self, name):
        row = self.policies[name]
        if row["eligibility"] != "eligible":
            raise ValueError(f"{name}: {row['reason']}")
        return row["sampling_law"]

    def legacy_needed(self):
        return True

    @property
    def options(self):
        return self.cfg["exhaustive"]

    @property
    def seed_path(self):
        return self.output / f"seed{self.trainer.seed}"

    @property
    def core(self):
        return {n: self.weights(n) for n, row in self.policies.items() if row["scope"] == "core"}

    def disk_check(self):
        free = shutil.disk_usage(self.output).free / 2**30
        if free < self.options["min_free_gib"]:
            raise OSError(f"{free:.1f} GiB free on {self.output}. Minimum is "
                          f"{self.options['min_free_gib']} GiB before a new work unit")

    def audit_policies(self):
        out = self.shared / "policy_mask_audit.json"
        if out.exists():
            return read_json(out)
        t, source = self.trainer, self.ssl_source
        started = time.monotonic()
        patch = self.hp["patch"]
        clips = cohort(self.data["train"], self.options["audit_clips_per_corpus"],
                       self.cfg["seed"], "v4-mask-audit")
        audit = {}
        examples = []
        for clip in clips:
            for repeat in range(self.options["audit_draws"]):
                _, avail, item = source.sample(clip, ("v4-policy-audit", repeat))
                examples.append((observed_patches(avail, patch), item, repeat))
        for name, row in self.policies.items():
            if row["eligibility"] != "eligible":
                continue
            requested, effective, issue, stats = Counter(), Counter(), Counter(), defaultdict(list)
            for observed, item, repeat in examples:
                key = (self.cfg["seed"], "v4-policy-audit", repeat, item["v2_key"],
                       item["crop_offset"])
                mask = t.draw_policy(observed, self.weights(name), key, item, source)
                rec, target = mask_audit.record(mask, observed, fps=item["nominal_fps"], patch=patch)
                requested[rec["requested"]] += 1
                effective[rec["effective"]] += 1
                if not target.any() or rec["ratio"] > .8:
                    issue["invalid mask"] += 1
                for metric in ("fallback", "ratio", "target_slots", "max_span_seconds"):
                    stats[metric].append(rec[metric])
                for part in mask_audit.PART_NAMES:
                    stats[f"{part}_slots"].append(rec[f"{part}_slots"])
            audit[name] = {"n": len(examples), "requested": dict(requested),
                           "effective": dict(effective), "issues": dict(issue),
                           **{f"mean_{k}": float(np.mean(v)) for k, v in stats.items()}}
            if issue:
                raise ValueError(f"{name} failed the no-train target/context audit: {dict(issue)}")
        self.charge("A0/policy_masks", time.monotonic() - started, seed=t.seed)
        write_json(out, {"train_ids": [c.key for c in clips], "policies": audit})
        return read_json(out)

    def reference(self):
        path = self.seed_path / "group_priority.json"
        if path.exists():
            return read_json(path)["content"]
        self.disk_check()
        ref = self.cfg["reference"]
        aff = self.cfg["affinity"]
        _, _, model = self.train_ssl("REF5", ref["cap"], probe_steps=ref["checkpoints"])
        directory = self.seed_path / "REF5" / "affinity_v4"
        directory.mkdir(parents=True, exist_ok=True)
        bank = self.bank()
        rows = []
        cap_proxies = None
        for step in ref["checkpoints"]:
            point = directory.parent / "ssl" / f"step{step:06d}.pt"
            model.load_state_dict(torch.load(point, weights_only=True, map_location="cpu")["model"])
            proxies_pair = None
            if step == ref["cap"] and not (directory / f"core-{step:06d}.jsonl").exists():
                cap_proxies = proxies_pair = self.fit_proxies(model, directory, step)
            rows.extend(signals.measure_checkpoint(
                self, model, step, point, directory, "REF5", "core", self.core, bank,
                batches=aff["paired_batches"], exact_batches=aff["finite_tag_batches"],
                proxies_pair=proxies_pair))
        table = signals.priority(rows, self.core)
        core_summary = signal_counts(rows)
        expected_exact = (len(ref["checkpoints"]) * aff["finite_tag_batches"] * 6
                          * len(self.cfg["corpora"]))
        if any(core_summary.get(n, {}).get("exact", 0) != expected_exact or
               not core_summary.get(n, {}).get("first_order") for n in self.core):
            raise RuntimeError("Incomplete L0 on core policies; inspect the measured signal tables")
        incoming = signals.leave_one_out(rows, self.core)
        supplement = {n: self.weights(n) for n, r in self.policies.items()
                      if r["scope"] in {"legacy", "extension", "primitive"}
                      and r["eligibility"] == "eligible"}
        if supplement:
            rows.extend(signals.measure_checkpoint(
                self, model, ref["cap"], point, directory, "REF5", "named", supplement, bank,
                batches=self.options["supplemental_batches"], exact_batches=1,
                proxies_pair=cap_proxies))
        if self.options["extended8"]:
            _, _, extended_model = self.train_ssl("REF8", ref["cap"])
            groups = {n: self.weights(n) for n, r in self.policies.items()
                      if r["scope"] in {"extended8", "reference"}}
            groups.update({n: w for n, w in self.core.items() if n not in {"R-only", "REF5"}})
            extended_point = self.seed_path / "REF8" / "ssl" / f"step{ref['cap']:06d}.pt"
            rows.extend(signals.measure_checkpoint(
                self, extended_model, ref["cap"], extended_point, directory, "REF8", "extended8",
                groups, bank, batches=self.options["supplemental_batches"], exact_batches=1))
        write_parquet(self.output / "affinity.parquet", rows + incoming)
        write_csv(self.output / "group_priority.csv", table)
        payload = {"rows": table, "counts": signal_counts(rows), "basis": "queue priority only",
                   "bank_sha256": bank["sha256"], "checkpoints": ref["checkpoints"]}
        return ranking.lock(path, payload)["content"]

    def arm(self, name, rung, limits, length_path, random):
        """One independent trajectory and a fresh downstream fit under the rung budgets."""
        self.disk_check()
        t, cfg = self.trainer, self.cfg
        internal = schedule.LADDER[rung]
        tag = f"ssl{limits['ssl']}_codec{limits['codec']}_flow{limits['flow']}"
        path = self.seed_path / name / rung / tag / "arm.json"
        if path.exists():
            record = read_json(path)
            prediction = record["predictions"]
            if sha256(Path(prediction["path"])) != prediction["sha256"]:
                raise ValueError(f"Prediction archive changed for {name} at {rung}")
            self.compact(name, rung)
            return record
        path.parent.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        print(f"{rung} seed{t.seed} {name} {tag}", flush=True)
        step = limits["ssl"]
        # Save and inspect the prefix regardless of its pretext loss.
        probe_steps = set(cfg["reference"]["checkpoints"]) | {step} if rung == "L1" else {step}
        snapshot, probes, _ = self.train_ssl(name, step, probe_steps=probe_steps)
        probe = probes[step]
        rep = representation_guards(probe, self.reference_probe(step, probe), random)
        if name == "J-only":
            self.reference_probes[step] = probe
        full_started = time.monotonic()
        full = self.full_h(name, snapshot, limits["full"], rung)
        self.charge(f"full-H/{name}/{rung}", time.monotonic() - full_started, seed=t.seed)
        clips = self.confirm if rung == "L5" else self.screen
        diagnostic = cohort(self.screen, self.options["diagnostic_clips_per_corpus"],
                            cfg["seed"], "v4-caption-duration-sensitivity")
        result = self.pilot(name, internal, snapshot, length_path, clips=clips, limits=limits,
                            label=rung, export_native=True, diagnostic_clips=diagnostic,
                            full_dev_clips=self.val_all if rung == "L5" else None,
                            charge_overhead_only=True,
                            save_model=rung == "L5" or self.options["retain_intermediate_weights"])
        if set(result["predicted"]["per_clip"]) != {c.key for c in clips}:
            raise ValueError(f"{name} has incomplete predicted-duration coverage at {rung}")
        record = {"candidate": name, "rung": rung, "seed": t.seed, "teacher_step": step,
                  "teacher_sha256": sha256(snapshot), "weights": self.weights(name),
                  "probe": probe["metrics"], "probe_steps": {s: p["metrics"] for s, p in probes.items()},
                  "representation_issues": rep, "absolute_representation_guard": rep,
                  "issues": rep, "full_h_oracle": full["metrics"], "oracle": result["oracle"]["metrics"],
                  "predicted": result["predicted"]["metrics"],
                  "oracle_length": result["oracle_length"]["metrics"],
                  "shuffle_gap": result["shuffle_gap"], "checkpoint": result["checkpoint"],
                  "downstream": result["downstream"], "predictions": result["predictions"],
                  "full_dev": result["full_dev"],
                  "result": result["result_path"], "status": f"{rung}_GENERATED",
                  "seconds": time.monotonic() - start}
        write_json(path, record)
        self.compact(name, rung)
        return record

    def compact(self, name, rung):
        if self.options["retain_intermediate_weights"]:
            return
        # Remove only weights and caches from completed downstream work units. SSL resume
        # state, metrics, prediction archives and the teacher/codec/flow hashes stay.
        run = self.seed_path / name / rung
        results = list(run.glob("codec*_flow*/result.json"))
        if not results or len(list(run.glob("*/arm.json"))) != len(results):
            return
        keep = {v["path"] for path in results for v in read_json(path)["checkpoints"].values()} \
            if rung == "L5" else set()
        for directory in (run / "spaces", run / "full"):
            for path in directory.rglob("*.pt"):
                if str(path) not in keep:
                    path.unlink(missing_ok=True)

    def run_arms(self, names, rung, limits, length, random, *, retry_failed=False):
        rows, results = {}, {}
        for name in names:
            failure = self.seed_path / name / rung / (
                f"failed-{limits['ssl']}-{limits['codec']}-{limits['flow']}.json")
            if failure.exists() and not retry_failed:
                rows[name] = read_json(failure)
                continue
            started = time.monotonic()
            before = self.gpu_hours()
            try:
                record = self.arm(name, rung, limits, length, random)
            except FloatingPointError as exc:
                failure.parent.mkdir(parents=True, exist_ok=True)
                record = {"candidate": name, "rung": rung, "seed": self.trainer.seed,
                          "status": "FAILED", "score": None, "failure": str(exc),
                          "issues": [str(exc)]}
                write_json(failure, record)
                elapsed = max(0., time.monotonic() - started - 3600 * (self.gpu_hours() - before))
                self.charge(f"failed/{name}/{rung}", elapsed, seed=self.trainer.seed)
            else:
                failure.unlink(missing_ok=True)
                results[name] = read_json(Path(record["result"]))
            rows[name] = record
        return rows, results

    def anchor_queue(self, priority):
        groups = sorted((r for r in priority["rows"] if r["size"] == 3),
                        key=lambda r: (r["P_priority"] is None, -(r["P_priority"] or 0), r["group"]))
        return ["J-only", "T-only", "REF5", *(r["group"] for r in
                (groups[0], groups[len(groups) // 2], groups[-1]))]

    def calibration(self, priority, length, random, *, retry_failed):
        path = self.seed_path / "calibration.json"
        if path.exists():
            return read_json(path)
        limits = dict(self.cfg["rungs"]["A"])
        ext = self.cfg["pilot_extension"]
        anchors = self.anchor_queue(priority)
        rows, results = self.run_arms(anchors, "L1", limits, length, random,
                                      retry_failed=retry_failed)
        if set(results) != set(anchors):
            raise RuntimeError("Anchor calibration incomplete; see the L1 failure reports")
        # Only a shared inadequacy changes budgets. Anchor identities count toward the sweep.
        codec_bad = all(weighted_log(rows[n]["oracle"], rows[n]["full_h_oracle"], {HAND: 1.})
                        > math.log1p(ext["codec_oracle_tolerance"]) for n in anchors)
        static = all(r["predicted"]["speed_ratio"] < ext["static_speed_ratio"]
                     for r in results.values())
        caption = any(r["shuffle_gap"]["ci95"][0] > 0 for r in results.values())
        if codec_bad:
            limits["codec"] = max(ext["codec"], limits["codec"])
        if static or not caption:
            limits["flow"] = max(ext["flow"][0], limits["flow"])
        payload = {"anchors": anchors, "limits": limits, "compact_inadequate_all": codec_bad,
                   "static_all": static, "any_paired_caption_advantage": caption,
                   "original": rows}
        if limits != self.cfg["rungs"]["A"]:
            rows, results = self.run_arms(anchors, "L1", limits, length, random,
                                          retry_failed=retry_failed)
            if set(results) != set(anchors):
                raise RuntimeError("Uniform pilot extension incomplete; see arm failure reports")
            payload["extended"] = rows
        if all(r["predicted"]["speed_ratio"] < ext["static_speed_ratio"] for r in results.values()):
            write_json(path.with_name("calibration_blocked.json"), payload)
            raise RuntimeError("Shared pilot produces near-static motion after the uniform extension")
        freeze(path, payload)
        return read_json(path)

    def rung_limits(self, rung, calibration):
        defaults = self.cfg["rungs"][schedule.LADDER[rung]]
        return defaults | {k: max(defaults[k], calibration["limits"][k])
                           for k in ("codec", "flow")}

    def rung_report(self, rung, promotion, limits, length, random, priority, *, retry_failed):
        path = self.seed_path / f"rung_{rung}.json"
        if path.exists():
            old = read_json(path)
            if old["promotion"] != promotion or old["limits"] != limits:
                raise ValueError(f"Persisted {rung} cohort or limits changed")
            if all(r.get("score") is not None for r in old["candidates"].values()) or not retry_failed:
                return old
        active = promotion["active"]
        rows, results = self.run_arms(active, rung, limits, length, random,
                                      retry_failed=retry_failed)
        generated = {n: r for n, r in rows.items() if n in results}
        if "J-only" not in generated:
            raise RuntimeError(f"{rung} requires a valid matched J-only result; see arm failures")
        scored, _ = self.judge(generated, results)
        for n, row in generated.items():
            # Speed and acceleration are diagnostics at short fidelities. Their values are
            # retained in per-clip records and the result JSON.
            row["dynamics_flags"] = [s for s in row["issues"] if s.startswith(
                ("speed_ratio", "accel_ratio"))]
            row["issues"] = [s for s in row["issues"] if s not in row["dynamics_flags"]]
            scored[n]["issues"] = row["issues"]
            predicted = results[n]["predicted"]
            ones = {"corpus_metrics": {c: dict.fromkeys(GEO, 1) for c in predicted["corpus_metrics"]}}
            row["raw_weighted_log"] = macro_geo(predicted, ones)
            row["q"] = -row["score"]
        edges, interactions, groups = schedule.compare(
            scored, active, seed=self.trainer.seed, draws=self.cfg["bootstrap_draws"],
            margin=self.options["practical_log_delta"])
        for filename, records in (
                ("generation", list(rows.values())), ("transfer_edges", edges),
                ("interactions", interactions),
                ("signal_validation", transfer.signal_validity(priority["rows"], groups) + [
                    {"scope": size, "signal": "P_priority", "outcome": "q"} | stats
                    for size, stats in transfer.regret_and_recall(priority["rows"], groups).items()])):
            write_csv(self.seed_path / rung / f"{filename}.csv", records)
        write_parquet(self.seed_path / rung / "per_clip.parquet", [
            {"candidate": n, "rung": rung, "seed": self.trainer.seed, "id": key} | per
            for n, result in scored.items() for key, per in result["per_clip"].items()])
        report = {"rung": rung, "seed": self.trainer.seed, "promotion": promotion, "limits": limits,
                  "active": active, "candidates": rows, "groups": groups,
                  "immediate_edges_measured": sum(r["same_rung"] and r["type"] == "parent"
                                                  for r in edges),
                  "dev_manifest_sha256": self.manifest,
                  "gpu_hours": self.gpu_hours(), "soke_bt_bleu4": None}
        write_json(path, report)
        return report

    def coverage(self, priority=None, reports=()):
        priority_path = self.seed_path / "group_priority.json"
        if priority is None:
            priority = read_json(priority_path)["content"] if priority_path.exists() else {}
        if not reports:
            reports = [read_json(path) for rung in schedule.LADDER
                       if (path := self.seed_path / f"rung_{rung}.json").exists()]
        audit_file = self.shared / "policy_mask_audit.json"
        audit = read_json(audit_file)["policies"] if audit_file.exists() else {}
        rows = []
        for name, row in self.policies.items():
            seen = [report["candidates"][name] for report in reports
                    if name in report["candidates"]]
            fork = self.seed_path / "forks" / name / "fork.json"
            row = dict(row) | priority.get("counts", {}).get(name, {})
            row |= {"mask_audit": audit.get(name), "fork_status": "PROBE_COMPLETE" if fork.exists()
                    else ("BLOCKED" if row["eligibility"] == "BLOCKED" else "not run"),
                    "independent_rungs": {r["rung"]: r["status"] for r in seen},
                    "reason_last_not_promoted": next((excluded[name] for report in reversed(reports)
                        if name in (excluded := report["promotion"].get("excluded", {}))), None)}
            rows.append(row)
        write_csv(self.output / "coverage.csv", rows)

    def forks(self, *, random):
        if not self.options["broad_forks"]:
            return
        t = self.trainer
        cap = self.cfg["reference"]["cap"]
        for name, policy in self.policies.items():
            if policy["eligibility"] != "eligible" or policy["scope"] == "core" and name != "REF5":
                continue
            self.disk_check()
            directory = self.seed_path / "forks" / name
            report = directory / "fork.json"
            if report.exists():
                continue
            source = "REF8" if policy["scope"] in {"extended8", "reference"} else "REF5"
            reference = self.seed_path / source / "ssl" / f"step{cap:06d}.pt"
            if not reference.exists():
                raise FileNotFoundError(reference)
            state = torch.load(reference, map_location="cpu", weights_only=True)
            model = initialize(t.seed, t.learner)
            model.load_state_dict(state["model"])
            updates = self.options["fork_updates"]
            opts = self.hp["stages"]["c1"] | {"warmup": min(200, updates), "steps": updates}
            started = time.monotonic()
            path = t.optimize("SSL", model, self.ssl_source, updates, opts, directory,
                              self.identity | {"fork_parent_sha256": sha256(reference),
                                               "weights": self.weights(name)},
                              seed_offset=500, weights=self.weights(name),
                              checkpoint_every=min(updates, self.cfg["ssl_checkpoint_every"]))
            probe = self.probe(model.teacher, directory / "probe.json")
            self.charge(f"fork/{name}", time.monotonic() - started, seed=t.seed)
            write_json(report, {"candidate": name, "checkpoint": str(path), "sha256": sha256(path),
                                "parent": source, "parent_sha256": sha256(reference),
                                "updates": updates, "representation_probe": probe["metrics"],
                                "probe_vs_random": weighted_log(probe["metrics"], random["metrics"],
                                                                PROBE_WEIGHTS),
                                "evidence": "warm-start probes; no generation"})
            if not self.options["retain_intermediate_weights"]:
                (directory / "latest.pt").unlink(missing_ok=True)

    def execute(self, until, *, retry_failed=False):
        self.disk_check()
        freeze(self.output / "candidate_registry.json", self.policies)
        seed = self.cfg["seed"]
        self.prepare(seed)
        self.audit_policies()
        self.coverage()
        print("V4 native A0 and policy audit complete", flush=True)
        if until == "audit":
            return {"phase": until, "coverage": str(self.output / "coverage.csv")}
        priority = self.reference()
        self.coverage(priority)
        if until == "reference":
            return {"phase": until, "signals": str(self.output / "affinity.parquet")}
        random = self.random_probe()
        if until == "forks":
            self.forks(random=random)
            self.coverage(priority)
            return {"phase": until, "enabled": self.options["broad_forks"]}
        started = time.monotonic()
        length = self.duration()
        self.charge("shared/duration", time.monotonic() - started, seed=seed)
        calibration = self.calibration(priority, length, random, retry_failed=retry_failed)
        if until == "calibration":
            return {"phase": until, "limits": calibration["limits"]}
        first = self.core
        anchors = calibration["anchors"]
        ordered = ["J-only", *[n for n in anchors if n != "J-only"]]
        # Interleave cardinalities and alternating high/low signal priority.
        buckets = defaultdict(list)
        for row in sorted(priority["rows"],
                          key=lambda r: (r["P_priority"] is None, -(r["P_priority"] or 0.0), r["group"])):
            if row["group"] not in ordered:
                buckets[row["size"]].append(row["group"])
        while any(buckets.values()):
            for bucket in buckets.values():
                if bucket:
                    ordered.append(bucket.pop(0))
                if bucket:
                    ordered.append(bucket.pop())
        if set(first) != set(ordered) or len(ordered) != 32:
            raise AssertionError("L1 must schedule the full 32-arm registry")
        promotion = {"active": ordered, "reasons": {n: {"reason": "mandatory L1"} for n in ordered}}
        reports, decisions, stability = [], [], None
        for rung, internal in schedule.LADDER.items():
            if rung != "L1":
                last = reports[-1]
                per_clip = {n: read_json(Path(r["result"]))["predicted"] for n, r in
                            last["candidates"].items() if r.get("score") is not None}
                promotion = schedule.promote(
                    last, reports[0], rung, self.cfg["rungs"][internal]["max_promote"],
                    priority, self.options, stability, per_clip=per_clip, bootstrap_seed=seed,
                    draws=self.cfg["bootstrap_draws"])
            freeze(self.seed_path / f"promotion_{rung}.json", promotion)
            decisions += [{"rung": rung, "candidate": n, "promoted": True} | reason
                          for n, reason in promotion["reasons"].items()]
            decisions += [{"rung": rung, "candidate": n, "promoted": False, "reason": reason}
                          for n, reason in promotion.get("excluded", {}).items()]
            write_jsonl(self.output / "promotion.jsonl", decisions)
            limits = self.rung_limits(rung, calibration)
            report = self.rung_report(rung, promotion, limits, length, random, priority,
                                      retry_failed=retry_failed)
            reports.append(report)
            self.coverage(priority, reports)
            if rung == "L1" and report["immediate_edges_measured"] != 75:
                raise RuntimeError("L1 is incomplete. Resolve and retry failed arms before promotion.")
            if rung in {"L2", "L3", "L4"}:
                stability = schedule.stability(reports[-2], report, self.options["practical_log_delta"])
                write_json(self.seed_path / f"rank_stability_{rung}.json", stability)
            if rung == until and rung != "L5":
                return {"phase": until, "report": str(self.seed_path / f"rung_{rung}.json")}
        self.forks(random=random)
        self.coverage(priority, reports)
        repeats = [reports[-1]]
        for extra in self.cfg["confirm_seeds"]:
            self.scorer = None
            self.prepare(extra)
            started = time.monotonic()
            length = self.duration()
            self.charge("shared/duration", time.monotonic() - started, seed=extra)
            repeats.append(self.rung_report("L5", promotion, limits, length, self.random_probe(),
                                            priority, retry_failed=retry_failed))
        if any(any(r.get("score") is None for r in report["candidates"].values()) for report in repeats):
            raise RuntimeError("Resolve missing final comparisons before locking")
        return self.lock(repeats, promotion["active"])

    def random_probe(self):
        seed = self.trainer.seed
        model = initialize(seed, self.trainer.encoder).to(self.trainer.device).eval()
        return self.probe(model, self.seed_path / "random_probe.json")

    def lock(self, repeats, active):
        """Lock the compared dev finalists, test permissions and seed-wise transfer estimates."""
        lock_path = self.output / "final_lock.json"
        if lock_path.exists():
            return read_json(lock_path)
        margin = self.options["practical_log_delta"]
        rows = {}
        singles = [n for n in active if n.endswith("-only")]
        for name in active:
            records = [r["candidates"][name] for r in repeats]
            values = [r["score"] for r in records]
            controls = ["J-only"] if name != "J-only" else []
            if name not in singles:
                # Pool of controls selected on dev_screen before final training.
                controls = singles
            paired = {}
            for seed, record, run in zip([r["seed"] for r in repeats], records, repeats, strict=True):
                pred = read_json(Path(record["result"]))["predicted"]
                paired[str(seed)] = {
                    n: transfer.contrast(pred, read_json(Path(run["candidates"][n]["result"]))["predicted"],
                                         seed=seed, draws=self.cfg["bootstrap_draws"])
                    for n in controls if n != name}
            rows[name] = {"mean_e_geo": float(np.mean(values)),
                          "std_e_geo": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                          "seeds": {str(r["seed"]): rec for r, rec in zip(repeats, records, strict=True)},
                          "eligible": all(not r["issues"] for r in records),
                          "paired_vs_matched_controls": paired}
        alternatives = [n for n in active if n != "J-only" and rows[n]["eligible"] and
                        all(d["ci95"][0] > margin
                            for per_seed in rows[n]["paired_vs_matched_controls"].values()
                            for d in per_seed.values())]
        winner = None
        if alternatives:
            best = min(rows[n]["mean_e_geo"] for n in alternatives)
            winner = min((n for n in alternatives if rows[n]["mean_e_geo"] <= best + margin),
                         key=lambda n: (len(self.weights(n)), rows[n]["mean_e_geo"], n))
        allowed = ["J-only", winner] if winner is not None else ["J-only"]
        payload = {"identity": self.identity, "reference": "J-only", "winner": winner,
                   "status": "matched dev improvement" if winner else "no resolved dev winner",
                   "claim_scope": "matched development contrasts at the observed fidelity and seeds",
                   "selection_inputs": "dev_screen for promotion; dev_confirm for final contrasts",
                   "selection_rule": "paired lower CI above margin across matched controls and seeds",
                   "practical_log_delta": margin, "seed_count": len(repeats), "candidates": rows,
                   "soke_bt_bleu4": None,
                   "geometry_provisional": self.bt_specs is None,
                   "gpu_hours": self.gpu_hours(), "permitted_test_checkpoints": {
                       str(r["seed"]): {n: {"path": r["candidates"][n]["checkpoint"],
                                            "sha256": sha256(Path(r["candidates"][n]["checkpoint"]))}
                                        for n in allowed} for r in repeats}}
        freeze(lock_path, payload)
        return payload


def signal_counts(rows):
    counts = defaultdict(Counter)
    for r in rows:
        if r["population"] != "fallback_included":
            continue
        for value, metric in (("A_exact", "exact"), ("A_first_order", "first_order")):
            if value in r and r["kind"] in ("group_exact", "group_first_order"):
                counts[r["group"]][metric + "_attempts"] += 1
                if r[value] is not None:
                    counts[r["group"]][metric] += 1
    return {n: dict(values) for n, values in counts.items()}
