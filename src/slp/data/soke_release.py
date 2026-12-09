"""SOKE release cohorts in annotation order (shared by methods that write paper bundles).

Same rules as the SOKE loaders pinned by ``multimask_jepa_rae/v2``: PHOENIX-2014T from the
official gzip-pickled annotations, CSL-Daily from ``csl_clean.<split>``, How2Sign from the
re-aligned CSV without SOKE's bad IDs and clips of 30 s or longer.
"""

from __future__ import annotations

import csv
import gzip
import pickle
from pathlib import Path

from slp.data.sign_smplx import SOKE_BAD_HOW2SIGN_IDS

SPLITS = ("train", "val", "test")
SPLIT_SIZES = {"phoenix": (7092, 519, 642), "csl": (18399, 1077, 1176),
               "how2sign": (30684, 1717, 2308)}


def phoenix_annotation_path(root: Path, split: str) -> Path:
    return Path(root) / f"phoenix14t.{'dev' if split == 'val' else split}"


def released_annotations(root, corpus: str, split: str):
    """Return the SOKE cohort rows in annotation order and the exact annotation path."""
    root = Path(root)
    if corpus not in SPLIT_SIZES:
        raise ValueError(f"Unknown SOKE corpus {corpus!r}")
    size = SPLIT_SIZES[corpus][SPLITS.index(split)]
    if corpus == "phoenix":
        annotation = phoenix_annotation_path(root, split)
        with gzip.open(annotation, "rb") as stream:
            rows = pickle.load(stream)
    elif corpus == "csl":
        annotation = root / f"csl_clean.{split}"
        with gzip.open(annotation, "rb") as stream:
            rows = pickle.load(stream)
    elif corpus == "how2sign":
        annotation = root / split / "re_aligned" / f"how2sign_realigned_{split}_preprocessed_fps.csv"
        with annotation.open(newline="") as stream:
            rows = [{"name": r["SENTENCE_NAME"], "text": r["SENTENCE"]}
                    for r in csv.DictReader(stream)
                    if r["SENTENCE_NAME"] not in SOKE_BAD_HOW2SIGN_IDS
                    and float(r["END_REALIGNED"]) - float(r["START_REALIGNED"]) < 30]
    else:
        raise AssertionError(corpus)
    if len(rows) != size or len({r["name"] for r in rows}) != size:
        raise ValueError(f"Expected {size} unique SOKE release IDs for {corpus}/{split}")
    return rows, annotation
