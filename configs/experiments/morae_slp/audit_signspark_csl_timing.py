"""Audit CSL-Daily's released SignSparK sign spans against the SOKE pose manifest."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


class DataOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected object {module}.{name} in sign-span annotations")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--root", type=Path, default=Path("data/processed/madis/CSL-Daily"))
    args = p.parse_args()
    with args.annotations.open("rb") as handle:
        intervals = DataOnly(handle).load()
    by_clip = defaultdict(list)
    for row in intervals:
        by_clip[row["video_file"]].append((row["start"], row["end"], row["label"]))
    with gzip.open(args.root / f"csl_clean.{args.split}", "rb") as handle:
        rows = pickle.load(handle)
    counts = Counter()
    lengths = Counter()
    gaps = []
    for row in rows:
        name = row["name"]
        path = args.root / "poses_video_level" / f"{name}.pkl"
        if not path.exists():
            continue
        counts["pose_manifest"] += 1
        spans = sorted(by_clip.get(name, []))
        if not spans:
            continue
        counts["external_id_match"] += 1
        with path.open("rb") as handle:
            size = len(pickle.load(handle)["smplx_root_pose"])
        counts["packed_length_matches_soke_metadata"] += size == row["num_frames"]
        if not all(0 <= lo < hi <= size for lo, hi, _ in spans):
            continue
        counts["all_spans_fit_packed_length"] += 1
        if [label for _, _, label in spans] != row["gloss"].split():
            continue
        counts["all_glosses_match_in_order"] += 1
        local_gaps = [spans[i + 1][0] - span[1] for i, span in enumerate(spans[:-1])]
        counts["all_glosses_match_span_order_without_overlap"] += min(local_gaps, default=0) >= 0
        lengths.update(hi - lo for lo, hi, _ in spans)
        gaps.extend(local_gaps)
    source_lengths = Counter(r["end"] - r["start"] for r in intervals)
    result = {"split": args.split, "counts": counts, "external_spans": len(intervals),
              "external_ids": len(by_clip), "external_top_span_lengths": source_lengths.most_common(12),
              "matched_top_span_lengths": lengths.most_common(12),
              "matched_gap_quantiles": np.percentile(gaps, [0, 25, 50, 75, 100]).tolist() if gaps else []}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
