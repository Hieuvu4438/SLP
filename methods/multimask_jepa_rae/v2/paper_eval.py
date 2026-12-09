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
    "dtw_pa_jpe_avg_full": "soke_dtw_pa_jpe_avg_full",
    "dtw_pa_jpe_avg_upper": "soke_dtw_pa_jpe_avg_ua",
    "dtw_jpe_all": "soke_dtw_jpe_all",
    "dtw_pa_jpe_all": "soke_dtw_pa_jpe_all",
}


def _extract_geometry(scores):
    return {table_key: scores[metric] for table_key, metric in GEOMETRY.items() if metric in scores}


def write_paper_bundle(directory, archive, report, clips, packed, *, madis_reference=None):
    """Preserve annotation provenance, multi-paper benchmark metrics and BLEU/SiCLIP hooks."""
    split = clips[0].split
    if any(c.split != split for c in clips):
        raise ValueError("Cannot mix development and test predictions")
    bundle = {"paper": PAPER, "soke_commit": PIN, "split": split,
              "predictions_file": Path(archive).name,
              "predictions_sha256": sha256(archive), "corpora": {}}
    neutral_by_corpus = report.get("neutral_reference_corpus_metrics", {})
    for corpus, scores in report["corpus_metrics"].items():
        cohort, path = released_annotations(packed / NAMES[corpus], corpus, split)
        clip_ids = {c.item["name"] for c in clips if c.item["src"] == corpus}
        items = [r for r in cohort if r["name"] in clip_ids]
        if len(items) != len(clip_ids) or (split == "test" and len(items) != len(cohort)):
            raise ValueError(f"Incomplete or foreign SOKE IDs for {corpus}/{split}")
        keys = [(corpus + "/" + row["name"]).replace("/", "__") for row in items]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Encoded archive IDs collide for {corpus}/{split}")
        geom = _extract_geometry(scores)
        neutral_geom = _extract_geometry(neutral_by_corpus[corpus]) if corpus in neutral_by_corpus else None
        madis_geom = (_extract_geometry(madis_reference)
                      if corpus == "how2sign" and madis_reference is not None else geom)
        bundle["corpora"][corpus] = {
            "annotation_sha256": sha256(path), "official_clips": len(cohort),
            "ids": keys, "source_ids": [r["name"] for r in items],
            "geometry": geom,
            "neutral_reference_geometry": neutral_geom,
            "madis_reference_geometry": madis_geom if corpus == "how2sign" else None,
            "benchmarks": {
                "SOKE": {
                    "dtw_jpe_body": geom["dtw_jpe_body"],
                    "dtw_jpe_hand": geom["dtw_jpe_hand"],
                    "dtw_pa_jpe_body_fit_full": geom["dtw_pa_jpe_body_fit_full"],
                    "dtw_pa_jpe_body_fit_upper": geom["dtw_pa_jpe_body_fit_upper"],
                    "dtw_pa_jpe_hand": geom["dtw_pa_jpe_hand"],
                    "dtw_pa_jpe_avg_full": geom.get("dtw_pa_jpe_avg_full"),
                    "dtw_pa_jpe_avg_upper": geom.get("dtw_pa_jpe_avg_upper"),
                    "bt_bleu4": None,
                },
                "SignNMFlow": {
                    "dtw_jpe_body": geom["dtw_jpe_body"],
                    "dtw_jpe_hand": geom["dtw_jpe_hand"],
                    "dtw_pa_jpe_body_fit_full": geom["dtw_pa_jpe_body_fit_full"],
                    "dtw_pa_jpe_body_fit_upper": geom["dtw_pa_jpe_body_fit_upper"],
                    "dtw_pa_jpe_hand": geom["dtw_pa_jpe_hand"],
                    "bt_bleu4": None,
                },
                "MaDiS": {
                    "dtw_jpe_body": madis_geom["dtw_jpe_body"],
                    "dtw_jpe_hand": madis_geom["dtw_jpe_hand"],
                    "reference_rule": "madis_linspace_24fps" if corpus == "how2sign" else "native_same_as_soke",
                    "siclip_r1": None, "siclip_r5": None, "siclip_r10": None,
                    "sibleu4": "N/A (continuous generator)",
                },
                "SEEL": {
                    "dtw_jpe_body": geom["dtw_jpe_body"],
                    "dtw_jpe_hand": geom["dtw_jpe_hand"],
                    "dtw_jpe_all": geom.get("dtw_jpe_all"),
                    "siclip_r1": None,
                },
            },
            "dtw_pa_body_table1_status": "alignment-fit convention not verified",
            "soke_bt_bleu4": None, "bt_status": "exact paper back-translator not verified",
        }
    bundle["geometry_protocol"] = {
        "reference": "SOKE release fit; original jaw/expression; 40–400 frames; unit 4",
        "prediction": "manual-only; neutral jaw/expression; predicted duration",
        "aggregation": "summed DTW cost per clip; mean clips; mean of independent hands",
        "seel_all_joints": "144 SMPL-X joints root-aligned at pelvis (DTW-JPE All)",
        "soke_table2_avg": "(12 * DTW-PA-JPE Body + 42 * DTW-PA-JPE Hand) / 54",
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
