"""Read-only, CPU-only audit of protocol 08 coverage artifacts."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from zipfile import BadZipFile, ZipFile


CORE = ("J", "H", "C_h", "W", "T")


def core_registry():
    groups = {
        f"{g[0]}-only" if len(g) == 1 else "-".join(g): g
        for size in range(1, len(CORE))
        for g in combinations(CORE, size)
    }
    return groups | {"REF5": CORE, "R-only": ("R",)}


def parent_edges():
    groups = core_registry()
    by_families = {g: name for name, g in groups.items()}
    return {
        (name, by_families[g[:i] + g[i + 1:]])
        for name, g in groups.items() if len(g) > 1
        for i in range(len(g))
    }


def difference(expected, observed, name):
    missing = expected - observed.keys()
    unexpected = observed.keys() - expected
    duplicates = sum(count - 1 for count in observed.values())
    return [f"{name}: {len(missing)} missing, {len(unexpected)} unexpected, "
            f"{duplicates} duplicate rows"] if missing or unexpected or duplicates else []


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def phase(errors, **facts):
    return {"status": "invalid" if errors else "verified", **facts, "issues": errors}


def audit_manifest(manifest):
    train, val = (manifest[split] for split in ("train", "val"))
    train_ids, val_ids = ({row["key"] for row in rows} for rows in (train, val))
    source_overlap = ({row["pose_sha256"] for row in train} &
                      {row["pose_sha256"] for row in val})
    screen, confirm = (manifest[f"dev_{split}"] for split in ("screen", "confirm"))
    errors = []
    if len(train_ids) != len(train) or len(val_ids) != len(val) or train_ids & val_ids:
        errors.append("train and dev clip IDs must be unique and disjoint")
    if source_overlap:
        errors.append(f"{len(source_overlap)} pose digests occur in both train and dev")
    if (set(screen) & set(confirm)
            or Counter(screen + confirm) != Counter(val_ids)
            or manifest["dev_counts"] != {"screen": len(screen), "confirm": len(confirm)}):
        errors.append("dev_screen and dev_confirm do not partition the frozen dev cohort")
    for split, rows in (("train", train), ("val", val)):
        if any(row["split"] != split for row in rows):
            errors.append(f"{split} contains clip rows declared for another split")
    phoenix = [r for r in train + val if r["key"].startswith("phoenix/")]
    if phoenix and (Counter(r["split"] for r in phoenix) != {"train": 7092, "val": 519}
                    or any(r["source_fps"] != 25 or r["effective_fps_nominal"] != 25
                           or r["source_indices"] != list(range(r["source_frames"])) for r in phoenix)):
        errors.append("PHOENIX differs from the complete native 25 fps cohort")
    return phase(errors, train=len(train_ids), dev_screen=len(screen), dev_confirm=len(confirm))


def audit_a0(root, registry, manifest, cfg):
    path = root / "shared/policy_mask_audit.json"
    if not path.exists():
        return {"status": "pending"}
    audit = read_json(path)
    eligible = {name for name, row in registry.items() if row["eligibility"] == "eligible"}
    errors = difference(eligible, Counter(audit["policies"].keys()), "audited policies")
    train = {row["key"] for row in manifest["train"]}
    ids = audit["train_ids"]
    draws = len(ids) * cfg["exhaustive"]["audit_draws"]
    if not ids or len(set(ids)) != len(ids) or set(ids) - train:
        errors.append("mask audit train IDs must be unique and contained in the train split")
    for name, row in audit["policies"].items():
        if (row["issues"] or row["n"] != draws or sum(row["requested"].values()) != draws
                or sum(row["effective"].values()) != draws):
            errors.append(f"invalid audit draws for {name}")
    return phase(errors, policies=len(audit["policies"]), train_ids=len(ids), draws_per_policy=draws)


def audit_l0(root, seed_path, cfg, registry):
    parquet = root / "affinity.parquet"
    if not parquet.exists() or not (seed_path / "group_priority.json").exists():
        return {"status": "pending"}
    import pyarrow.parquet as pq

    take = cfg["affinity"]["finite_tag_batches"]
    bank = read_json(root / "shared/affinity_bank.json")
    local = Counter()
    exact_batches = []
    for entry in bank["batches"]:
        corpus = entry["corpus"]
        if local[corpus] < take:
            exact_batches.append((corpus, entry["batch"]))
        local[corpus] += 1
    errors = []
    if local != Counter(dict.fromkeys(cfg["corpora"], cfg["affinity"]["paired_batches"])):
        errors.append("the locked bank differs from the configured corpus and batch counts")
    if len(exact_batches) != take * len(cfg["corpora"]):
        errors.append("the locked bank has too few exact batches")
    core = core_registry()
    expected = {
        (step, corpus, batch, group, target)
        for (step, (corpus, batch), group, target) in product(
            cfg["reference"]["checkpoints"], exact_batches, core, (*CORE, "R"))
    }
    rows = pq.read_table(parquet, columns=[
        "population", "kind", "trajectory", "step", "corpus", "batch", "draw", "group", "target",
        "A_exact", "A_first_order",
    ]).to_pylist()
    exact, first_order = Counter(), set()
    for row in rows:
        if row["population"] != "fallback_included":
            continue
        name = row["group"]
        value = row["A_exact"]
        if (row["kind"] == "group_exact" and row["draw"] == 0 and row["trajectory"] == "REF5"
                and name in core and value is not None and math.isfinite(value)):
            exact[row["step"], row["corpus"], row["batch"], name, row["target"]] += 1
        value = row["A_first_order"]
        if row["kind"] == "group_first_order" and value is not None and math.isfinite(value):
            first_order.add(name)
    errors.extend(difference(expected, exact, "finite REF5 core TAG"))
    eligible = {name for name, row in registry.items() if row["eligibility"] == "eligible"}
    if missing := sorted(eligible - first_order):
        errors.append(f"eligible policies without finite first-order evidence: {', '.join(missing)}")
    return phase(errors, exact_core_keys=len(exact), expected_exact_core_keys=len(expected),
                 first_order_policies=len(first_order & eligible))


def measured_parent_edges(path):
    with path.open(newline="") as stream:
        return Counter(
            (row["candidate"], row["comparator"]) for row in csv.DictReader(stream)
            if row["type"] == "parent" and row["same_rung"] == "True"
            and row["delta_q"] and math.isfinite(float(row["delta_q"]))
        )


def audit_motion(per_clip, archive, sha, clips, metrics, verify_artifacts):
    if set(per_clip) != clips or any(not math.isfinite(values[key])
                                    for values in per_clip.values() for key in metrics):
        raise ValueError("clip metrics differ from the locked cohort or are nonfinite")
    members = {clip.replace("/", "__") + ".npy" for clip in clips}
    with ZipFile(archive) as predictions:
        if difference(members, Counter(predictions.namelist()), "pose archive"):
            raise ValueError("pose archive IDs differ from the locked cohort")
    if verify_artifacts and digest(archive) != sha:
        raise ValueError("pose archive SHA-256 differs from the rung report")


def audit_arm(name, row, seed, limits, heun, clips, metrics, verify_artifacts):
    families = core_registry()[name]
    if row["weights"] != {f: 100 / len(families) for f in families}:
        raise ValueError("sampling weights differ from the core policy")
    if (row["teacher_step"] != limits["ssl"] or row["seed"] != seed
            or any(row["downstream"][key] != limits[key] for key in ("codec", "flow"))
            or row["downstream"]["heun_steps"] != heun):
        raise ValueError("uses a different budget, seed or sampler")
    predicted = read_json(Path(row["result"]))["predicted"]
    archive = row["predictions"]
    audit_motion(predicted["per_clip"], Path(archive["path"]), archive["sha256"], clips,
                 metrics, verify_artifacts)


def audit_l1(root, seed_path, cfg, manifest, metrics, *, verify_artifacts):
    path = seed_path / "rung_L1.json"
    if not path.exists():
        observed = {p.parents[2].name for p in seed_path.glob("*/L1/*/arm.json")}
        return {"status": "pending", "core_with_pilot_artifact": len(observed & core_registry().keys())}
    report = read_json(path)
    screen = set(manifest["dev_screen"])
    core = core_registry()
    errors = difference(set(core), Counter(report["active"]), "scheduled L1 cohort")
    errors.extend(difference(set(core), Counter(report["candidates"].keys()), "L1 report cohort"))
    limits = report["limits"]
    calibration = seed_path / "calibration.json"
    if (report["seed"] != cfg["seed"] or report["dev_manifest_sha256"] != digest(root / "manifest.json")
            or not calibration.is_file() or limits != read_json(calibration)["limits"]):
        errors.append("L1 differs from the locked seed, manifest, or calibration budget")
    valid = 0
    for name, row in report["candidates"].items():
        if row["status"] != "L1_GENERATED":
            errors.append(f"{name}: {row['status']}")
            continue
        try:
            audit_arm(name, row, cfg["seed"], limits, cfg["full_heun_steps"], screen,
                      metrics, verify_artifacts)
            valid += 1
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
            errors.append(f"{name}: {exc}")
    edges = measured_parent_edges(seed_path / "L1/transfer_edges.csv")
    wanted_edges = parent_edges()
    errors.extend(difference(wanted_edges, edges, "finite same-rung parent contrasts"))
    return phase(errors, verified_candidates=valid, expected_candidates=len(core),
                 verified_edges=len(edges.keys() & wanted_edges), expected_edges=len(wanted_edges))


def audit_final(root, seed_path, cfg, manifest, metrics, *, verify_artifacts):
    seeds = [cfg["seed"], *cfg["confirm_seeds"]]
    paths = {s: root / f"seed{s}" / "rung_L5.json" for s in seeds}
    present = [s for s, path in paths.items() if path.is_file()]
    lock_path = root / "final_lock.json"
    facts = {"reported_seeds": present, "expected_seeds": seeds}
    if not lock_path.is_file():
        return {"status": "pending", **facts}
    if present != seeds:
        return phase(["final lock exists before all confirmation seeds have reported"], **facts)

    lock = read_json(lock_path)
    primary = read_json(seed_path / "promotion_L5.json")
    active = set(primary["active"])
    identity = {key: digest(root / f"{key}.json") for key in ("manifest", "recipe")}
    errors = []
    if lock["identity"] != identity or lock["seed_count"] != len(seeds):
        errors.append("final lock identity or seed count differs from the frozen study")
    if not active <= core_registry().keys() or "J-only" not in active:
        errors.append("final promotion does not contain a valid core cohort with J-only")
    errors.extend(difference(active, Counter(lock["candidates"].keys()), "locked finalists"))
    allowed = {"J-only"}
    winner = lock["winner"]
    if winner is not None:
        allowed.add(winner)
        if winner == "J-only" or winner not in active:
            errors.append("the locked winner must be a promoted alternative to J-only")
    permissions = lock["permitted_test_checkpoints"]
    errors.extend(difference(set(map(str, seeds)), Counter(permissions.keys()), "test seed permissions"))
    margin = cfg["exhaustive"]["practical_log_delta"]
    if lock["practical_log_delta"] != margin:
        errors.append("final confidence threshold differs from the frozen recipe")
    singles = {name for name in active if name.endswith("-only")}
    for name, candidate in lock["candidates"].items():
        pairs = candidate["paired_vs_matched_controls"]
        expected_controls = ({"J-only"} if name in singles else singles) - {name}
        errors.extend(difference(set(map(str, seeds)), Counter(pairs.keys()), f"{name} paired seeds"))
        for seed, contrasts in pairs.items():
            errors.extend(difference(expected_controls, Counter(contrasts.keys()),
                                     f"seed {seed} {name} controls"))
            if name == winner and any(
                    not math.isfinite(row["ci95"][0]) or row["ci95"][0] <= margin
                    for row in contrasts.values()):
                errors.append(f"seed {seed}: winner does not clear the paired confidence threshold")
    calibration = read_json(seed_path / "calibration.json")["limits"]
    limits = cfg["rungs"]["D"].copy()
    for stage in ("codec", "flow"):
        limits[stage] = max(limits[stage], calibration[stage])
    confirm = set(manifest["dev_confirm"])
    full_dev = {row["key"] for row in manifest["val"]}
    valid = 0
    for seed, path in paths.items():
        report = read_json(path)
        if (report["promotion"] != primary or report["limits"] != limits
                or report["dev_manifest_sha256"] != identity["manifest"] or report["seed"] != seed):
            errors.append(f"seed {seed}: report differs from locked promotion, budget, or manifest")
        errors.extend(difference(active, Counter(report["active"]), f"seed {seed} active finalists"))
        errors.extend(difference(active, Counter(report["candidates"].keys()), f"seed {seed} result cohort"))
        entries = permissions.get(str(seed), {})
        errors.extend(difference(allowed, Counter(entries.keys()), f"seed {seed} test permissions"))
        for name, row in report["candidates"].items():
            try:
                if (row["status"] != "L5_GENERATED" or not math.isfinite(row["score"])
                        or lock["candidates"][name]["seeds"][str(seed)] != row):
                    raise ValueError("final lock must preserve a valid L5 generation row")
                if name == winner and row["issues"]:
                    raise ValueError("the locked winner has guardrail issues")
                audit_arm(name, row, seed, limits, cfg["full_heun_steps"], confirm, metrics,
                          verify_artifacts)
                full = row["full_dev"]
                audit_motion(read_json(Path(full["metrics"]))["per_clip"], Path(full["predictions"]),
                             full["sha256"], full_dev, metrics, verify_artifacts)
                checkpoint = Path(row["checkpoint"])
                if not checkpoint.is_file():
                    raise ValueError("inference checkpoint is absent")
                if name in entries and (Path(entries[name]["path"]) != checkpoint
                                        or verify_artifacts and digest(checkpoint) != entries[name]["sha256"]):
                    raise ValueError("test permission references a different checkpoint")
                valid += 1
            except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
                errors.append(f"seed {seed} {name}: {exc}")
    return phase(errors, **facts, winner=winner, verified_arms=valid,
                 expected_arms=len(seeds) * len(active))


def audit(root, *, verify_artifacts=False):
    recipe = read_json(root / "recipe.json")
    cfg = recipe["study"]
    manifest = read_json(root / "manifest.json")
    registry = read_json(root / "candidate_registry.json")
    core = core_registry()
    actual_core = {name for name, row in registry.items() if row["scope"] == "core"}
    errors = difference(set(core), Counter(actual_core), "core registry")
    for name in core.keys() & actual_core:
        weights = registry[name]["sampling_law"]
        if weights != {f: 100 / len(core[name]) for f in core[name]}:
            errors.append(f"{name} uses a different sampling law")
    seed_path = root / f"seed{cfg['seed']}"
    return {"study": str(root), "checks": {
        "registry": phase(errors, policies=len(registry), core=len(actual_core)),
        "manifest": audit_manifest(manifest),
        "A0": audit_a0(root, registry, manifest, cfg),
        "L0": audit_l0(root, seed_path, cfg, registry),
        "L1": audit_l1(root, seed_path, cfg, manifest, recipe["selection_score"],
                       verify_artifacts=verify_artifacts),
        "L5_lock": audit_final(root, seed_path, cfg, manifest, recipe["selection_score"],
                               verify_artifacts=verify_artifacts),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Directory containing manifest.json")
    parser.add_argument("--verify-artifacts", action="store_true",
                        help="Rehash prediction archives and locked test checkpoints")
    args = parser.parse_args()
    try:
        report = audit(args.study.resolve(), verify_artifacts=args.verify_artifacts)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, indent=2))
    return int(any(c["status"] == "invalid" for c in report["checks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
