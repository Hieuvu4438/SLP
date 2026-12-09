import csv
import json
from zipfile import ZipFile

from scripts.audit_affinity_v4 import audit_final, audit_l1, core_registry, digest, parent_edges


def write_json(path, data):
    path.write_text(json.dumps(data))


def write_edges(path, edges):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate", "comparator", "type", "same_rung", "delta_q"])
        writer.writerows([group, parent, "parent", True, 0.01] for group, parent in edges)


def write_motion(path, clips):
    with ZipFile(path, "w") as stream:
        for clip in clips:
            stream.writestr(clip.replace("/", "__") + ".npy", b"archive ID fixture")
    return {"per_clip": dict.fromkeys(clips, {"jpe": 1.})}


def test_l1_audit_rejects_missing_pairs_and_mismatched_clips_with_unchanged_totals(tmp_path):
    seed = tmp_path / "seed17"
    (seed / "L1").mkdir(parents=True)
    path = tmp_path / "manifest.json"
    manifest = {"dev_screen": ["phoenix/dev/clip_a", "phoenix/dev/clip_b"]}
    write_json(path, manifest)
    cfg = {"seed": 17, "full_heun_steps": 25}
    limits = {"ssl": 6000, "codec": 4000, "flow": 6000}
    write_json(seed / "calibration.json", {"limits": limits})
    records = {}
    for name, families in core_registry().items():
        res = seed / f"{name}.json"
        archive = seed / f"{name}.npz"
        write_json(res, {"predicted": write_motion(archive, manifest["dev_screen"])})
        records[name] = {"status": "L1_GENERATED", "teacher_step": limits["ssl"],
                         "seed": cfg["seed"], "downstream": limits | {"heun_steps": 25},
                         "weights": {f: 100 / len(families) for f in families},
                         "result": str(res),
                         "predictions": {"path": str(archive), "sha256": digest(archive)}}
    write_json(seed / "rung_L1.json", {
        "seed": cfg["seed"], "dev_manifest_sha256": digest(path), "limits": limits,
        "active": list(records), "candidates": records,
    })
    edges = sorted(parent_edges())
    table = seed / "L1/transfer_edges.csv"
    write_edges(table, edges)
    report = audit_l1(tmp_path, seed, cfg, manifest, ["jpe"], verify_artifacts=True)
    assert report["status"] == "verified"
    assert report["verified_candidates"] == 32
    assert report["verified_edges"] == 75

    write_json(seed / "J-only.json", {"predicted": {"per_clip": {
        "phoenix/dev/clip_a": {"jpe": 1.},
        "phoenix/dev/clip_c": {"jpe": 1.},
    }}})
    write_edges(table, edges[:-1] + edges[:1])
    report = audit_l1(tmp_path, seed, cfg, manifest, ["jpe"], verify_artifacts=True)
    assert report["status"] == "invalid"
    assert report["verified_candidates"] == 31
    assert report["verified_edges"] == 74
    assert "1 missing, 0 unexpected, 1 duplicate" in report["issues"][-1]


def test_final_lock_checks_holdout_clips_seeds_and_checkpoint_binding(tmp_path):
    seed_path = tmp_path / "seed17"
    seed_path.mkdir()
    cfg = {"seed": 17, "confirm_seeds": [29, 43], "full_heun_steps": 25,
           "rungs": {"D": {"ssl": 80000, "codec": 50000, "flow": 40000}},
           "exhaustive": {"practical_log_delta": .02}}
    confirm = ["phoenix/dev/confirm"]
    full = [*confirm, "phoenix/dev/screen"]
    manifest = {"dev_confirm": confirm, "val": [{"key": key} for key in full]}
    write_json(tmp_path / "manifest.json", manifest)
    write_json(tmp_path / "recipe.json", {"study": cfg})
    identity = {key: digest(tmp_path / f"{key}.json") for key in ("manifest", "recipe")}
    limits = cfg["rungs"]["D"]
    promotion = {"active": ["J-only"]}
    write_json(seed_path / "promotion_L5.json", promotion)
    write_json(seed_path / "calibration.json", {"limits": {"codec": 4000, "flow": 6000}})
    arms, permissions = {}, {}
    for seed in (17, 29, 43):
        directory = tmp_path / f"seed{seed}"
        directory.mkdir(exist_ok=True)
        checkpoint = directory / "model.pt"
        checkpoint.write_bytes(f"fixture {seed}".encode())
        val_archive, all_archive = directory / "confirm.npz", directory / "full.npz"
        result, full_metrics = directory / "result.json", directory / "full.json"
        write_json(result, {"predicted": write_motion(val_archive, confirm)})
        write_json(full_metrics, write_motion(all_archive, full))
        arm = {"status": "L5_GENERATED", "teacher_step": limits["ssl"], "seed": seed,
               "downstream": limits | {"heun_steps": 25}, "weights": {"J": 100.},
               "result": str(result), "score": 0., "issues": [],
               "predictions": {"path": str(val_archive), "sha256": digest(val_archive)},
               "full_dev": {"metrics": str(full_metrics), "predictions": str(all_archive),
                            "sha256": digest(all_archive)}, "checkpoint": str(checkpoint)}
        arms[str(seed)] = arm
        permissions[str(seed)] = {"J-only": {"path": str(checkpoint), "sha256": digest(checkpoint)}}
        write_json(directory / "rung_L5.json", {
            "seed": seed, "active": ["J-only"], "promotion": promotion, "limits": limits,
            "dev_manifest_sha256": identity["manifest"], "candidates": {"J-only": arm},
        })
    path = tmp_path / "final_lock.json"
    lock = {"identity": identity, "seed_count": len(arms), "winner": None,
            "practical_log_delta": .02, "permitted_test_checkpoints": permissions,
            "candidates": {"J-only": {"seeds": arms, "paired_vs_matched_controls": {
                seed: {} for seed in arms}}}}
    write_json(path, lock)
    report = audit_final(tmp_path, seed_path, cfg, manifest, ["jpe"], verify_artifacts=True)
    assert report["status"] == "verified"
    assert report["reported_seeds"] == [17, 29, 43]
    assert report["winner"] is None

    permissions["43"] = permissions["29"]
    write_json(path, lock)
    report = audit_final(tmp_path, seed_path, cfg, manifest, ["jpe"], verify_artifacts=True)
    assert report["status"] == "invalid"
    assert "seed 43 J-only: test permission references a different checkpoint" in report["issues"]

    (tmp_path / "seed43/rung_L5.json").unlink()
    report = audit_final(tmp_path, seed_path, cfg, manifest, ["jpe"], verify_artifacts=True)
    assert report["status"] == "invalid"
    assert report["reported_seeds"] == [17, 29]
