"""Read-only checks on saved validation runs against the frozen Residual references.

Run from the repo root. Reads saved scores and checks the validation artifacts on CPU.
Use the JSON lines to inspect provenance and duplicates before aggregating runs.
"""

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path
from zipfile import BadZipFile

import yaml

from panel import CORPORA, archive_info, pose, validation

REFERENCE = {
    "phoenix": "20261225-233035-348299",
    "csl": "20261226-004722-259527",
    "how2sign": "20261226-011535-528903",
}
REFERENCE_POSES = {
    "phoenix": "c6985978f78d9eb4811d42f814b7355fb93691d47ad03ea24075c6169e08909c",
    "csl": "bd1082ef5a44c1a2e9e17c9c34ceee563018d9d9293dbf125be550699177676a",
    "how2sign": "cfc03f8d052301cc6c9dbaf3c296c75bc734bb26417bad2fcf8330f288272748",
}
METRICS = ("soke_dtw_jpe_body", "soke_dtw_jpe_hand")


def inspect_run(directory, corpus, names, expected):
    meta = json.loads((directory / "meta.json").read_text())
    if meta.get("eval_split") != "val" or meta.get("data") != CORPORA[corpus]:
        raise ValueError("Wrong split or dataset in meta.json")
    if (directory / "INCOMPLETE.txt").exists():
        raise ValueError("Interrupted run")
    cfg = yaml.safe_load((directory / "config.yaml").read_text())
    if cfg.get("eval_split") != "val" or cfg.get("data") != expected:
        raise ValueError("Unexpected split or data settings in config.yaml")
    if meta["seed"] != cfg["seed"] or meta["method"] != cfg["method_name"]:
        raise ValueError("Run and config disagree on seed or method")
    scores = json.loads((directory / "metrics.json").read_text())
    for metric in METRICS:
        if metric not in cfg["eval"]["metrics"] or not math.isfinite(scores[metric]):
            raise ValueError(f"Missing or invalid {metric}")
    digest, lengths = hashlib.sha256(), []
    with ExitStack() as stack:
        archive, keys, info = archive_info(corpus, str(directory), names, stack)
        for key in keys:
            motion = pose(archive, key)
            if motion.dtype.kind != "f":
                raise ValueError(f"Expected floating point poses at {key}")
            digest.update(json.dumps([key, motion.shape, motion.dtype.str]).encode())
            digest.update(motion.tobytes(order="C"))
            lengths.append(len(motion))
    report = dict(
        run=str(directory), seed=meta["seed"], method=meta["method"],
        commit=meta.get("git", {}).get("commit"), dirty=meta.get("git", {}).get("dirty"),
        trained_argument=cfg["method"].get("trained"), ids=len(keys),
        archive_sha256=info["sha256"], pose_sha256=digest.hexdigest(),
        **{metric: scores[metric] for metric in METRICS},
    )
    return report, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=sorted(REFERENCE))
    parser.add_argument("runs", type=Path, nargs="*", help="Additional full validation runs")
    args = parser.parse_args()
    config = Path("configs/data") / (CORPORA[args.corpus] + ".yaml")
    expected = yaml.safe_load(config.read_text())["data"]
    names = [row["name"] for row in validation(args.corpus).inputs]
    base = Path("outputs/runs/report_residual_val/articulator_flow") / (
        "seed0_" + REFERENCE[args.corpus]
    )
    seen = {}
    for index, directory in enumerate([base, *args.runs]):
        try:
            report, lengths = inspect_run(directory, args.corpus, names, expected)
        except (BadZipFile, EOFError, OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"{directory} | {error}")
        if index == 0:
            if report["pose_sha256"] != REFERENCE_POSES[args.corpus]:
                parser.error("Frozen predictions or validation ID order changed. Review the reference.")
            base_lengths = lengths
        report["frames_vs_reference"] = sum(lengths) / sum(base_lengths)
        report["same_length_ids_vs_reference"] = sum(
            a == b for a, b in zip(lengths, base_lengths, strict=True)
        )
        fingerprint = report["pose_sha256"]
        if fingerprint in seen:
            report["identical_poses_to"] = seen[fingerprint]
        seen.setdefault(fingerprint, str(directory))
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
