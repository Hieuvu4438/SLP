"""Count independent clip pairs with matched local context and RWTH time anchors."""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import defaultdict
from pathlib import Path

from configs.experiments.morae_slp.audit_rwth_gloss_alignment import alignments, gloss_segments


def pair_counts(occurrences, radius, same_signer):
    by_context = defaultdict(list)
    for name, signer, transcript, i in occurrences:
        if i < radius or i + radius >= len(transcript):
            continue
        context = (transcript[i-radius:i], transcript[i+1:i+1+radius])
        key = context, signer if same_signer else None
        by_context[key].append((name, transcript[i], i))
    used, types, count = set(), set(), 0
    # Take the smaller context pools first to retain rare lexical substitutions.
    for _, rows in sorted(by_context.items(), key=lambda kv: (len(kv[1]), str(kv[0]))):
        for i, (name, word, _) in enumerate(rows):
            if name in used:
                continue
            partner = next((row for row in rows[i+1:]
                            if row[0] != name and row[0] not in used and row[1] != word), None)
            if partner is not None:
                used.update((name, partner[0]))
                types.add(tuple(sorted((word, partner[1]))))
                count += 1
    return {"disjoint_clip_pairs": count, "substitution_types": len(types)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/processed/madis/Phoenix_2014T"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/soke/Phoenix_2014T"))
    args = parser.parse_args()
    result = {}
    for split in ("train", "dev"):
        labels, frames = alignments(args.archive, split)
        with gzip.open(args.root / f"phoenix14t.{split}", "rb") as handle:
            rows = pickle.load(handle)
        occurrences = []
        counts = defaultdict(int)
        for row in rows:
            counts["manifest_clips"] += 1
            name = row["name"]
            external = sorted(frames.get(name, []))
            if not external or any(k != j for j, (k, _) in enumerate(external, 1)):
                continue
            counts["archive_clips"] += 1
            codes = [code for _, code in external]
            local = row.get("alignments", {}).get("pami0", "")
            counts["local_pami0_agrees"] += list(map(int, local.split())) == codes
            selected = sorted((args.raw_root / name).glob("images*.pkl"))
            if not selected or not row.get("signer"):
                continue
            spans = gloss_segments(external, labels)
            transcript = tuple(row["gloss"].split())
            if tuple(x[0] for x in spans) != transcript:
                continue
            counts["transcript_agrees"] += 1
            indices = [int(p.stem.removeprefix("images")) - 1 for p in selected]
            for index, (_, lo, hi) in enumerate(spans):
                if sum(lo <= k < hi for k in indices) >= 3:
                    occurrences.append((name, row["signer"], transcript, index))
        result[split] = {"counts": counts, "usable_occurrences": len(occurrences),
                         "cohorts": {f"radius{r}_{signer}": pair_counts(occurrences, r, keep)
                                     for r in (1, 2)
                                     for signer, keep in (("same_signer", True),
                                                          ("all_signers", False))}}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
