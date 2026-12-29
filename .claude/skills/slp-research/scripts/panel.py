"""Sample matched validation clips independently of scores and render at native speed.

Use two run directories containing meta.json + predictions.npz, or caf:NAME for a positional
CAF validation cache. Only the latter lacks a verifiable name-to-row mapping. No test data.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path.cwd() / "src"))
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import yaml

CORPORA = {"phoenix": "phoenix_smplx", "csl": "csl_smplx", "how2sign": "how2sign_smplx_soke"}
CACHE = Path("outputs/caf_improve/pred")


def validation(corpus):
    from slp.data.sign_smplx import load_sign_smplx_split

    config = Path("configs/data") / (CORPORA[corpus] + ".yaml")
    val = load_sign_smplx_split(yaml.safe_load(config.read_text()), "val")
    names = [x["name"] for x in val.inputs]
    if len(set(names)) != len(names) or not names:
        raise ValueError("Missing or duplicate validation IDs")
    return val


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stem(corpus, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name):
        raise ValueError("Use a CAF validation artifact name without paths or file extensions")
    return CACHE / f"{corpus}_{name}"


def pose(archive, key):
    x = archive[str(key)]
    if x.ndim != 2 or x.shape[1] != 133 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError(f"Bad SMPL-X array at row {key}")
    return x


def pose_path(corpus, name):
    return Path(str(stem(corpus, name)) + ".npz")


def check_index(archive, count):
    if len(archive.files) != count or set(archive.files) != {str(i) for i in range(count)}:
        raise ValueError("Incomplete, duplicate or unexpected pose keys")


def archive_info(corpus, spec, names, stack):
    if spec.startswith("caf:"):
        path = pose_path(corpus, spec[4:])
        keys = list(map(str, range(len(names))))
        evidence = "CAF positional pilot"
    else:
        directory = Path(spec)
        meta = json.loads((directory / "meta.json").read_text())
        if meta.get("eval_split") != "val" or meta.get("data") != CORPORA[corpus]:
            raise ValueError("Expected a matching validation run")
        path = directory / "predictions.npz"
        keys = [n.replace("/", "__") for n in names]
        evidence = "val run, name keys"
    archive = stack.enter_context(np.load(path, allow_pickle=False))
    if spec.startswith("caf:"):
        check_index(archive, len(names))
    if (
        len(archive.files) != len(names)
        or len(set(keys)) != len(names)
        or set(archive.files) != set(keys)
    ):
        raise ValueError(
            "Expected complete and unambiguous prediction IDs. No fallback to GT or random motion."
        )
    return archive, keys, dict(path=str(path), source=evidence, sha256=sha256(path))


def select(lengths, seed, per_bin):
    """Random draws in each duration tertile, with balanced A/B order, fixed before viewing."""
    rng = np.random.default_rng(seed)
    if per_bin < 1 or per_bin * 3 > len(lengths):
        raise ValueError("Invalid number of clips per tertile")
    indices = np.lexsort((rng.random(len(lengths)), lengths))
    pairs = [
        (j, int(i))
        for j, block in enumerate(np.array_split(indices, 3))
        for i in rng.choice(block, per_bin, replace=False)
    ]
    rng.shuffle(pairs)
    flip = rng.integers(2)
    return [(j, i, int((k + flip) % 2)) for k, (j, i) in enumerate(pairs)]


def render(path, clips, fps, renderer):
    vis, model, faces, seg = renderer
    vertices = [vis._smplx_vertices(model, q) for q in clips]
    width = len(vertices) * 720
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x900",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in range(max(map(len, clips))):
            panels = []
            for lbl, v in zip(("A", "B", "Reference")[: len(clips)], vertices, strict=True):
                if frame < len(v):
                    panel = vis._render_panel(v[frame], faces, seg, (44, 174, 164))
                else:
                    panel = np.full((900, 720, 3), (20, 35, 54), dtype=np.uint8)
                    vis._put_text(panel, "END", 310, 440, 1.1)
                vis._put_text(panel, lbl, 23, 43, 1.05)
                vis._put_text(panel, f"{frame / fps:.2f} s   {fps} fps", 495, 41, 0.59)
                panels.append(panel)
            proc.stdin.write(np.concatenate(panels, axis=1).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"ffmpeg failed for {path}")
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    if int(probe) != max(map(len, clips)):
        raise RuntimeError("Wrong output duration")


def renderer_cpu():
    import torch

    from methods.chereme_anchor_flow import render_vis as vis

    torch.set_num_threads(1)
    model = vis.SMPLXJoints(device="cpu")
    seg = json.loads(
        Path("third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json").read_text()
    )
    return vis, model, np.asarray(model.layer.faces, dtype=np.int32), seg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=CORPORA)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--name", required=True, help="New output folder under outputs/slp_review/")
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--per-bin", type=int, default=1)
    p.add_argument(
        "--reference", action="store_true", help="Show GT as a third column for diagnostics"
    )
    p.add_argument(
        "--render", action="store_true", help="Default is a manifest and blank review form only"
    )
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        p.error("Use a fresh simple name")
    folder = Path("outputs/slp_review") / args.name
    if folder.exists():
        p.error(f"Output already exists: {folder}")
    val = validation(args.corpus)
    ids = [x["name"] for x in val.inputs]
    lengths = [len(val.targets[i]) for i in range(len(ids))]
    choices = select(lengths, args.seed, args.per_bin)
    fps = 24 if args.corpus == "how2sign" else 25
    with ExitStack() as stack:
        files = [archive_info(args.corpus, s, ids, stack) for s in (args.first, args.second)]
        if files[0][2]["sha256"] == files[1][2]["sha256"]:
            p.error("Identical archives")
        key, to_draw = [], []
        for k, (tertile, i, flip) in enumerate(choices, 1):
            clips = [pose(files[j][0], files[j][1][i]) for j in (flip, 1 - flip)]
            if args.reference:
                clips.append(np.asarray(val.targets[i], dtype=np.float32))
            label = f"clip_{k:03d}"
            key.append(
                dict(
                    clip=label,
                    val_row=i,
                    id=ids[i],
                    duration_tertile=tertile + 1,
                    A=flip,
                    B=1 - flip,
                    frames=list(map(len, clips)),
                    reference_frames=lengths[i],
                )
            )
            to_draw.append((label, clips))
        (folder / "blind").mkdir(parents=True, exist_ok=False)
        manifest = dict(
            corpus=args.corpus,
            split="val",
            fps=fps,
            seed=args.seed,
            reference=args.reference,
            sources=[q[2] for q in files],
            clips=key,
        )
        (folder / "key.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        with (folder / "blind" / "review.csv").open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "clip",
                    "A_or_B",
                    "handshape",
                    "palm_orientation",
                    "placement",
                    "two_hand_coordination",
                    "rhythm",
                    "nonmanual",
                    "content_if_qualified",
                    "time_s",
                    "notes",
                ]
            )
            for label, _ in to_draw:
                for side in ("A", "B"):
                    writer.writerow([label, side] + [""] * 9)
        if args.render:
            renderer = renderer_cpu()
            for label, clips in to_draw:
                render(folder / "blind" / (label + ".mp4"), clips, fps, renderer)
        print(
            f"{folder}: {len(key)} cases, {len(key) if args.render else 0} videos. Keep key.json separate."
        )


if __name__ == "__main__":
    main()
