"""Offline gallery with per-example traces, native loader frames, and step controls."""

import csv
import json
import subprocess
import zipfile
from prepare import ROOT, HERE, load
from gallery import choose

p = ROOT / "gallery"
manifest = json.loads((p / "manifest.json").read_text())
assert len(manifest) == 36
for ds in ("how2sign", "phoenix", "csl"):
    with (ROOT / f"{ds}.csv").open() as f:
        rows = list(csv.DictReader(f))
    gt, preds = load(ds, "gt"), load(ds, "pred")
    for k, i in enumerate(choose(ds, gt), 1):
        key = f"{ds}_{k:02}"
        v = manifest[key]
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_streams",
                    "-of",
                    "json",
                    str(p / (key + ".mp4")),
                ]
            )
        )["streams"][0]
        assert int(v["idx"]) == i and int(info["nb_read_frames"]) == max(
            len(gt[i]), len(preds[i])
        ) == max(v["gt"], v["pred"])
        v["metric"] = {
            s: round(float(rows[i][s]), 2)
            for s in [
                "body",
                "left",
                "right",
                "Lstep",
                "Rstep",
                "Lwrist_mae",
                "Rwrist_mae",
                "Lpalm_deg",
                "Rpalm_deg",
                "Ltipshape",
                "Rtipshape",
            ]
        }
        v["trace"] = [
            ((x[:, 5:7, 1] - x[:, :1, 1]) * 100).round(2).astype(float).tolist()
            for x in (gt[i], preds[i])
        ]
html = (
    (HERE / "viewer.html")
    .read_text()
    .replace("RECORDS", json.dumps(manifest, ensure_ascii=False).replace("</", "<\\/"))
)
(p / "index.html").write_text(html)
with zipfile.ZipFile(ROOT / "SignBinding36.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["index.html", "manifest.json"] + [
        k + ext for k in manifest for ext in [".jpg", ".mp4"]
    ]:
        z.write(p / f, f)
print("36 verified")
