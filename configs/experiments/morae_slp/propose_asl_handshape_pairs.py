"""Shortlist ASL-LEX handshape contrasts for phonological and motion verification."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

MATCH = (
    "Movement.2.0", "RepeatedMovement.2.0", "MajorLocation.2.0", "MinorLocation.2.0",
    "SecondMinorLocation.2.0", "Contact.2.0", "UlnarRotation.2.0",
)


def shortlist(source: Path) -> tuple[list[dict], dict]:
    with source.open(encoding="latin-1", newline="") as handle:
        lexicon = list(csv.DictReader(handle))
    freq = Counter(row["EntryID"] for row in lexicon)
    cohorts = defaultdict(list)
    for row in lexicon:
        if (row["SignType.2.0"], row["NumberOfMorphemes.2.0"],
                row["FingerspelledLoanSign.2.0"]) != ("OneHanded", "1", "0"):
            continue
        if not row["EntryID"] or freq[row["EntryID"]] != 1 or not row["LemmaID"]:
            continue
        if row["Handshape.2.0"] in ("", "NA"):
            continue
        signature = tuple(row[column] for column in MATCH)
        if any(x in ("", "NA") for x in signature):
            continue
        cohorts[signature].append(row)

    pairs = []
    for signature, rows in cohorts.items():
        for a, b in combinations(sorted(rows, key=lambda r: r["EntryID"]), 2):
            if a["Handshape.2.0"] == b["Handshape.2.0"] or a["LemmaID"] == b["LemmaID"]:
                continue
            pairs.append({
                "entry_a": a["EntryID"],
                "entry_b": b["EntryID"],
                "handshape_a": a["Handshape.2.0"],
                "handshape_b": b["Handshape.2.0"],
                **dict(zip(MATCH, signature, strict=True)),
            })
    pairs.sort(key=lambda row: (row["entry_a"], row["entry_b"]))
    return pairs, {
        "source": "https://osf.io/download/9nygd",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input_rows": len(lexicon),
        "eligible_entries": sum(map(len, cohorts.values())),
        "pairs": len(pairs),
        "unique_entries_in_pairs": len({row[key] for row in pairs for key in ("entry_a", "entry_b")}),
        "matched_annotations": list(MATCH),
        "status": "lexical shortlist only; motion, gloss identity and signer checks pending",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs, report = shortlist(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "entry_a", "entry_b", "handshape_a", "handshape_b", *MATCH,
        ])
        writer.writeheader()
        writer.writerows(pairs)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
