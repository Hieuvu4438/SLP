"""Calibrate published SignSparK-BT on native and SOKE pose domains."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from methods.articulator_spectral_flow.representation import PoseCodec, load_hand_offset
from slp.config import compose, load_yaml
from slp.data.sign_smplx import load_sign_smplx_split, load_stats
from slp.evaluation.smplx_fk import smplx_dir
from slp.paths import PROJECT_ROOT

from .compare_dev import index_unique, read_archive

DATASETS = {"csl_smplx": "CSL-Daily", "how2sign_smplx_soke": "How2Sign",
            "phoenix_smplx": "PHOENIX-2014T"}
MODEL_REVISION = "0ced459f6c24d453893809eeca87e9ec80b70198"
NATIVE_REVISION = "9fe7e04ef59204c787cd6094c747f889efff6ba0"
CODE_REVISION = "8dd7cdf533cd0ee5021c2c350ab4a54e6d2f4cf4"


def features_for_signspark(codec, motion):
    """Decode physical SMPL-X rotations and write the first two rows per joint."""
    sample = torch.as_tensor(np.ascontiguousarray(motion), dtype=torch.float32)
    rotations = codec.rotations(codec.encode(sample))[..., :40, :, :]
    # The official scorer expects original left-hand convention. The flip in the
    # upstream generation code applies to right-hand-conjugated sample dumps only.
    return rotations[..., :2, :].flatten(-3).contiguous()


def short_id(name):
    return Path(name.replace("__", "/")).name.removesuffix(".mp4")


def native_reference(path, ref_ids, size, read_features, read_metadata):
    import lmdb

    if not (path / "data.mdb").exists():
        raise FileNotFoundError(f"missing released SignSparK reference LMDB: {path}")
    env = lmdb.open(str(path), readonly=True, lock=False, readahead=False)
    by_short = {}
    try:
        with env.begin() as txn:
            for key, _ in txn.cursor():
                if key == b"__meta__":
                    continue
                match = short_id(key.decode())
                if match in by_short:
                    raise ValueError(f"duplicate native clip ID {match}")
                by_short[match] = key
            matched = [(key, by_short[short_id(key)]) for key in ref_ids if short_id(key) in by_short]
            # Keep matched calibration as large as requested. If ID conventions
            # differ, run native sanity in isolation using a deterministic sample.
            cohort = matched if matched else [(None, key) for key in by_short.values()]
            if size and size < len(cohort):
                rng = np.random.default_rng(618)
                cohort = [cohort[int(i)] for i in sorted(rng.choice(len(cohort), size, replace=False))]
            poses, refs, ids = [], [], []
            for key, native_key in cohort:
                data = txn.get(native_key)
                text, _, _ = read_metadata(data)
                poses.append(torch.from_numpy(read_features(data).astype(np.float32)))
                refs.append(str(text))
                ids.append(key)
    finally:
        env.close()
    if not poses:
        raise ValueError("native dev reference LMDB has no clips")
    return {"ids": ids, "poses": poses, "texts": refs,
            "matched_total": len(matched), "native_total": len(by_short)}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for content in iter(lambda: file.read(1024**2), b""):
            h.update(content)
    return h.hexdigest()


def paired_bleu_bootstrap(references, hypotheses, *, version, repetitions):
    from signspark_bt.external_metrics.sacrebleu import compute_bleu, raw_corpus_bleu

    def metric_text(text):
        return " ".join(text.replace(" ", "")) if "csldaily" in version.lower() else text

    refs = [metric_text(text) for text in references]
    group_index = {}
    groups = [group_index.setdefault(" ".join(ref.split()), len(group_index)) for ref in refs]
    n_groups = len(group_index)
    rng = np.random.default_rng(11)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1. / n_groups), size=repetitions)

    def bleu4(counts):
        return compute_bleu(counts[:4], counts[4:8], *counts[8:],
                            smooth_method="floor", use_effective_order=True).scores[3]

    points, samples = {}, {}
    for label, rows in hypotheses.items():
        counts = np.zeros((n_groups, 10), dtype=np.int64)
        for group, ref, hyp in zip(groups, refs, rows, strict=True):
            stats = raw_corpus_bleu([metric_text(hyp)], [[ref]])
            counts[group] += [*stats.counts, *stats.totals, stats.sys_len, stats.ref_len]
        points[label] = bleu4(counts.sum(axis=0).tolist())
        samples[label] = np.array([bleu4(row) for row in (weights @ counts).tolist()])
    baseline = next(iter(hypotheses))
    return {
        "baseline": baseline, "unit": "reference_caption", "clusters": n_groups, "repetitions": repetitions,
        "deltas": {label: {"delta": points[label] - points[baseline],
                           "ci95": np.quantile(boot - samples[baseline], [.025, .975]).tolist()}
                   for label, boot in samples.items() if label != baseline},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=DATASETS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data/pretrained/signspark_bt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--native-limit", type=int, default=256)
    parser.add_argument("--bleu-bootstrap", type=int, default=0,
                        help="paired corpus BLEU-4 bootstrap repetitions grouped by reference caption")
    parser.add_argument("--allow-subset", action="store_true",
                        help="allow shared subsets of SOKE dev when running a pilot")
    parser.add_argument("archives", nargs="+", help="label=predictions.npz")
    args = parser.parse_args()
    if args.batch_size < 1 or min(args.native_limit, args.bleu_bootstrap) < 0:
        parser.error("batch-size must be positive and native-limit and bleu-bootstrap non-negative")
    pairs = [item.split("=", 1) for item in args.archives]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error("archives require label=predictions.npz")
    paths = {name: Path(path) for name, path in pairs}
    if len(paths) != len(pairs):
        parser.error("archive labels must be unique")

    sys.path.insert(0, str(PROJECT_ROOT / "third_party/SignSparK_BT"))
    from signspark_bt import back_translate, make_back_translation_model
    from signspark_bt.data.lmdb_dataset import (
        build_tokenizer,
        normalize_text,
        read_features,
        read_metadata,
    )
    from signspark_bt.metrics import score_translations

    torch.set_num_threads(1)
    cfg = compose("articulator_spectral_flow", args.data, [])
    data = load_sign_smplx_split(cfg, "val")
    codec = PoseCodec(*load_stats(cfg["data"]["stats"]), load_hand_offset(smplx_dir()))
    ids = index_unique([row["name"] for row in data.inputs])
    archives = {label: read_archive(path, ids.keys(), args.allow_subset)
                for label, path in paths.items()}
    cohort = next(iter(archives.values())).keys()
    if any(archive.keys() != cohort for archive in archives.values()):
        raise ValueError("SignSparK-BT requires identical dev ID sets across all variants")
    keys = [key for key in ids if key in cohort]
    texts = {key: data.inputs[ids[key]]["text"] for key in keys}
    fits = {key: features_for_signspark(codec, data.targets[ids[key]]) for key in keys}
    name = DATASETS[args.data]
    model_dir = args.root / "models" / name
    native_dir = args.root / "reference" / "dev" / f"{name}_reopt_dev.lmdb"
    native = native_reference(native_dir, keys, args.native_limit, read_features, read_metadata)
    data_cfg = load_yaml(model_dir / "config.yaml")["data"]
    model = make_back_translation_model(model_dir, use_cuda=True)
    version = data_cfg.get("version", "")
    level = data_cfg.get("level", "word")
    # The official CSL metric removes whitespace and segments into characters.
    # Segmenting its references into words first would have no effect on that metric.
    tokenize = list if "csldaily" in version.lower() else build_tokenizer(
        level=level, tokenizer=data_cfg.get("tokenizer", "whitespace"),
    )

    def normalize_references(references):
        return [" ".join(normalize_text(text, tokenize, data_cfg.get("txt_lowercase", True),
                                        data_cfg.get("normalize_punctuation", True)))
                for text in references]

    paired_hypotheses = {}

    def score(poses, refs, *, label=None):
        hypotheses = back_translate(model, list(poses), batch_size=args.batch_size)
        if label is not None and args.bleu_bootstrap:
            paired_hypotheses[label] = hypotheses
        return {**score_translations(refs, hypotheses, dataset_version=version, level=level),
                "n": len(refs)}

    result = {
        "dataset": args.data, "split": "val", "checkpoint": str(model_dir),
        "checkpoint_sha256": sha256(model_dir / "best.ckpt"),
        "code_revision": CODE_REVISION, "native_revision": NATIVE_REVISION,
        "model_revision": MODEL_REVISION, "soke_dev_n": len(keys), "official_dev_n": len(ids),
        "clip_ids_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
        "native_dev_n": native["native_total"], "native_match_n": native["matched_total"],
        "native_calibration": score(native["poses"], normalize_references(native["texts"])),
    }
    matched = [key for key in native["ids"] if key is not None]
    if matched:
        result["matched_calibration"] = {
            "soke_fit_native_refs": score([fits[key] for key in matched], normalize_references(native["texts"])),
            "native_fit_soke_refs": score(native["poses"], normalize_references([texts[key] for key in matched])),
        }
    references = normalize_references(texts.values())
    result["soke_controls"] = {
        "fit": score(fits.values(), references),
        "static": score([seq[:1].expand_as(seq) for seq in fits.values()], references),
        "reversed": score([seq.flip(0) for seq in fits.values()], references),
    }
    result["predictions"] = {}
    for label, archive in archives.items():
        result["predictions"][label] = score(
            [features_for_signspark(codec, archive[key]) for key in keys], references, label=label,
        )
    if args.bleu_bootstrap:
        result["bleu4_paired_delta"] = paired_bleu_bootstrap(
            references, paired_hypotheses, version=version, repetitions=args.bleu_bootstrap)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
