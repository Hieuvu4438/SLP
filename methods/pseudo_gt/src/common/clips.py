"""Which videos belong to a corpus, and how their frames map to the released fits."""

import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if p.name == 'src' and (p / '_paths.py').exists()))); import _paths  # noqa: E402,F401
import csv
import gzip
import os
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PACK = ROOT / "data/processed/madis"
OUT = ROOT / "outputs/pseudo_gt"
SHARED = Path("/home/shared_data/sign_language")


def corpus(name, split):
    """all clips, or only those listed in the file named by the environment variable NAMES"""
    rows, only = every(name, split), os.environ.get("NAMES")
    only = only and set(Path(only).read_text().split())
    return [r for r in rows if r["name"] in only] if only else rows


def every(name, split):
    """list of dicts: name, video, fit (released pose file), text, signer (CSL: number, How2Sign: source video)"""
    if split == "test":
        raise PermissionError("the test split is opened only when the user asks")
    if name == "csl":
        rows = pickle.load(gzip.open(PACK / f"CSL-Daily/csl_clean.{split}", "rb"))
        return [dict(name=r["name"], video=SHARED / f"CSLDaily/videos/videos/{r['name']}.mp4", fit=PACK / f"CSL-Daily/poses_video_level/{r['name']}.pkl",
                     text=r["text"], signer=str(r["signer"]), gloss=r["gloss"]) for r in rows]
    if name in ("how2sign_side", "how2sign_pair"):  # the second camera of the same recordings, and the front clips that have one on disk
        folder = OUT / "h2s_side" / {"val": "clips", "train": "clips_train"}[split]
        both = [(c, folder / f"{c['name'].replace('rgb_front', 'rgb_side')}.mp4") for c in every("how2sign", split)]
        return [dict(c, video=v if name == "how2sign_side" else c["video"]) for c, v in both if v.exists()]
    if name == "how2sign":
        folder = {"train": "train", "val": "eval"}[split]
        rows = csv.DictReader(open(PACK / f"How2Sign/{split}/re_aligned/how2sign_realigned_{split}_preprocessed_fps.csv", newline=""))
        return [dict(name=r["SENTENCE_NAME"], video=SHARED / f"How2Sign/{folder}/raw_videos/{r['SENTENCE_NAME']}.mp4",
                     fit=PACK / f"How2Sign/poses_video_level/{split}/poses/{r['SENTENCE_NAME']}.pkl", text=r["SENTENCE"], signer=r["VIDEO_NAME"]) for r in rows]
    if name == "sgnify":
        base = Path("/home/haipd/DexAvatar/data")
        return [dict(name=p.name, video=p, fit=base / "smplx_gt" / p.name, text=p.name, signer="0") for p in sorted((base / "frames").iterdir())
                if p.is_dir() and p.name != "frames_old_15fps"]
    raise KeyError(name)


def how2sign_signer(name):
    """the number before "-rgb_front" is the person (checked by eye on seven clips of each); signers 5 and 8 make 86 % of the training split"""
    return int(name.split("-rgb_")[0].rsplit("-", 1)[1])


def frames(path, step=1):
    """BGR frames of a video file or of a folder of images"""
    import cv2

    path = Path(path)
    if path.is_dir():
        return [cv2.imread(str(f)) for f in sorted(path.iterdir()) if f.suffix in (".png", ".jpg")][::step]
    v, out, k = cv2.VideoCapture(str(path)), [], 0
    while v.grab():
        if k % step == 0:
            ok, f = v.retrieve()
            if not ok:
                break
            out.append(f)
        k += 1
    return out
