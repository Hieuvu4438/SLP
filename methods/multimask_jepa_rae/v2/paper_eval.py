"""Corpus-specific Tables 1 geometry and an ID-locked SOKE BLEU input bundle."""

from pathlib import Path

from ..soke_eval import sha256, write_json
from .data import NAMES, PIN, released_annotations

PAPER = "https://arxiv.org/html/2411.17799v3#S4.SS1"
GEOMETRY = {
    "dtw_jpe_body": "soke_dtw_jpe_body",
    "dtw_jpe_hand": "soke_dtw_jpe_hand",
    "dtw_pa_jpe_body_fit_full": "soke_dtw_pa_jpe_body",
    "dtw_pa_jpe_body_fit_upper": "soke_dtw_pa_jpe_body_ua",
    "dtw_pa_jpe_hand": "soke_dtw_pa_jpe_hand",
}


def write_paper_bundle(directory, archive, report, clips, packed):
    """Preserve annotation provenance and normalized predictions for future B-T scoring."""
    split = clips[0].split
    if any(c.split != split for c in clips):
        raise ValueError("Cannot mix development and test predictions")
    bundle = {"paper": PAPER, "soke_commit": PIN, "split": split,
              "predictions_file": Path(archive).name,
              "predictions_sha256": sha256(archive), "corpora": {}}
    for corpus, scores in report["corpus_metrics"].items():
        cohort, path = released_annotations(packed / NAMES[corpus], corpus, split)
        clip_ids = {c.item["name"] for c in clips if c.item["src"] == corpus}
        items = [r for r in cohort if r["name"] in clip_ids]
        if len(items) != len(clip_ids) or (split == "test" and len(items) != len(cohort)):
            raise ValueError(f"Incomplete or foreign SOKE IDs for {corpus}/{split}")
        keys = [(corpus + "/" + row["name"]).replace("/", "__") for row in items]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Encoded archive IDs collide for {corpus}/{split}")
        bundle["corpora"][corpus] = {
            "annotation_sha256": sha256(path), "official_clips": len(cohort),
            "ids": keys, "source_ids": [r["name"] for r in items],
            "geometry": {table_key: scores[metric] for table_key, metric in GEOMETRY.items()},
            "dtw_pa_body_table1_status": "alignment-fit convention not verified",
            "soke_bt_bleu4": None, "bt_status": "exact paper back-translator not verified",
        }
    bundle["geometry_protocol"] = {
        "reference": "SOKE release fit; original jaw/expression; 40–400 frames; unit 4",
        "prediction": "manual-only; neutral jaw/expression; predicted duration",
        "aggregation": "summed DTW cost per clip; mean clips; mean of independent hands",
    }
    write_json(directory / "soke_table1.json", bundle)
    return bundle


def score_back_translation(evaluation, hypotheses, packed, soke_root, corpus, *, level=None):
    """Score supplied pose-to-text output with release BLEU while retaining scorer provenance."""
    import json

    import numpy as np

    from ..soke_eval import load_release_file, test_audit
    from .data import release_identity

    bundle = json.loads((evaluation / "soke_table1.json").read_text())
    identity = release_identity(soke_root)
    if bundle["soke_commit"] != identity["revision"]:
        raise ValueError("Use the geometry bundle's SOKE revision")
    track = bundle["corpora"][corpus]
    source_rows, annotation = released_annotations(packed / NAMES[corpus], corpus, bundle["split"])
    if track["annotation_sha256"] != sha256(annotation):
        raise ValueError("The SOKE reference annotations changed after generation")
    archive = evaluation / bundle["predictions_file"]
    payload = json.loads(hypotheses.read_text())
    actual = sha256(archive)
    if actual != bundle["predictions_sha256"] or actual != payload["predictions_sha256"]:
        raise ValueError("Hypotheses must correspond to this exact normalized prediction archive")
    digest, scorer, decode = payload["scorer_checkpoint_sha256"], payload["scorer"], payload["decode"]
    if (not isinstance(digest, str) or len(digest) != 64 or
            any(v not in "0123456789abcdef" for v in digest)
            or not isinstance(scorer, str) or not scorer.strip()
            or not isinstance(decode, dict) or not decode):
        raise ValueError("Supply the back-translator identity, SHA-256 and decode settings")
    keys = track["ids"]
    by_id = payload["hypotheses"]
    if (not isinstance(by_id, dict) or set(by_id) != set(keys)
            or any(not isinstance(v, str) for v in by_id.values())):
        raise ValueError("Supply exactly one string per corpus clip in the bundle")
    with np.load(archive, allow_pickle=False) as data:
        expected = {key for row in bundle["corpora"].values() for key in row["ids"]}
        if set(data.files) != expected:
            raise ValueError("The archive does not have exact coverage of the bundle IDs")
    refs = {row["name"]: row["text"] for row in source_rows}
    if keys != [(corpus + "/" + name).replace("/", "__") for name in track["source_ids"]]:
        raise ValueError("Encoded prediction IDs do not agree with original SOKE IDs")
    level = level or ("char" if corpus == "csl" else "word")
    if level not in {"word", "char"}:
        raise ValueError("SOKE BLEU level must be word or char")
    # Exact preprocessing branches from the release's metrics/utils.py::bleu.
    hyp_text = [by_id[k] for k in keys]
    ref_text = [refs[n] for n in track["source_ids"]]
    if level == "char":
        hyp_text = [" ".join(x) for x in hyp_text]
        ref_text = [" ".join(x) for x in ref_text]
    bleu = load_release_file(soke_root / "mGPT/metrics/sacrebleu.py")
    result = {
        "corpus": corpus, "split": bundle["split"], "clips": len(keys),
        "bleu4": float(bleu.raw_corpus_bleu(hyp_text, [ref_text]).scores[3]),
        "implementation": "SOKE raw_corpus_bleu", "bleu_level": level, "scorer": scorer,
        "scorer_checkpoint_sha256": digest, "decode": decode,
        "reference_annotation_sha256": sha256(annotation), "predictions_sha256": actual,
        "hypotheses_sha256": sha256(hypotheses),
        "paper_scorer_status": "scorer provenance supplied; paper checkpoint equivalence unverified",
    }
    path = evaluation / f"back_translation_{corpus}.json"
    write_json(path, result)
    if bundle["split"] == "test":
        test_audit("test_back_translation_completed", result | {"report": str(path.resolve())})
    return result
