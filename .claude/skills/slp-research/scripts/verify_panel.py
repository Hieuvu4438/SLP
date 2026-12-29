"""After blind review, match rendered clips, frame counts and native fps to a validation comparison."""
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from panel import sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder, comparison, plan=None):
    key = json.loads((folder / "key.json").read_text())
    corp = comparison["corpus"]
    fps = 24 if corp == "how2sign" else 25
    require(key["split"] == comparison["split"] == "val" and key["corpus"] == corp, "Wrong dataset or split")
    require(key["fps"] == fps, "Unexpected panel fps")
    rows = comparison["rows"]
    require(len(rows) == len(key["sources"]) == 2, "Compare exactly one control and one pilot")
    for source, row in zip(key["sources"], rows, strict=True):
        pred = Path(row["run"]) / "predictions.npz"
        require(source["sha256"] == row["archive_sha256"] == sha256(pred), "Wrong source poses")
    chosen = [clip["id"] for clip in key["clips"]]
    require(chosen and len(set(chosen)) == len(chosen), "Missing or repeated IDs")
    if plan is not None:
        require(chosen == plan["panel"] and key["seed"] == plan["plan"]["panel_seed"], "Panel changed")
        require(plan["control"]["pose_sha256"] == rows[0]["pose_sha256"], "Wrong frozen control")
    with (np.load(Path(rows[0]["run"]) / "predictions.npz", allow_pickle=False) as first,
          np.load(Path(rows[1]["run"]) / "predictions.npz", allow_pickle=False) as second):
        for item in key["clips"]:
            label = item["clip"]
            require(comparison["ids"][item["val_row"]] == item["id"], "ID order mismatch")
            require(sorted((item["A"], item["B"])) == [0, 1], "Invalid A/B order")
            name = item["id"].replace("/", "__")
            lengths = [len(archive[name]) for archive in (first, second)]
            expected = [lengths[item[x]] for x in ("A", "B")]
            if key["reference"]:
                expected.append(item["reference_frames"])
            require(item["frames"] == expected, f"Unexpected pose lengths at {label}")
            video = folder / "blind" / f"{label}.mp4"
            info = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=width,height,nb_read_frames,avg_frame_rate", "-of", "json", str(video)
            ]))["streams"][0]
            require(Fraction(info["avg_frame_rate"]) == fps and int(info["nb_read_frames"]) == max(expected),
                    f"Frame rate or duration mismatch at {label}")
            require(info["width"] == 720 * len(expected) and info["height"] == 900, f"Wrong layout at {label}")
    print(f"{len(chosen)} validation clips, {fps} fps. Source hashes, IDs, sizes and frame counts match.")
    print("This checks the render files only. Blind observations and scientific review remain separate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--plan", type=Path, help="Frozen reviews/<id>/plan.json for prospective panels")
    args = parser.parse_args()
    verify(args.folder, json.loads(args.comparison.read_text()), json.loads(args.plan.read_text()) if args.plan else None)
