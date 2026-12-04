"""Compare matched validation predictions with the repository back-translator."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts import train_backtranslator as bt
from slp.data.sign_smplx import load_sign_smplx_split


def caption_pairs(rows: list[dict], motion: list[np.ndarray]) -> list[tuple[int, int]]:
    remaining = set(range(len(rows)))
    tokens = [set((r.get("gloss") or "").split()) or set(re.findall(r"\w+", r["text"].casefold()))
              for r in rows]
    pairs = []
    for i in range(len(rows)):
        if i not in remaining:
            continue
        remaining.remove(i)
        options = [
            j for j in remaining
            if rows[i]["text"] != rows[j]["text"] and tokens[i] != tokens[j]
            and abs(np.log(len(motion[i]) / len(motion[j]))) < np.log(1.25)
        ]
        if options:
            j = min(options, key=lambda j: (-len(tokens[i] & tokens[j]) /
                    max(1, len(tokens[i] | tokens[j])),
                    abs(len(motion[i]) - len(motion[j])), j))
            remaining.remove(j)
            pairs.append((i, j))
    return pairs


@torch.no_grad()
def assignment(model, motions, references, pairs):
    true, wrong = [], []
    for i, j in pairs:
        true.extend([(i, references[i], motions[i]), (j, references[j], motions[j])])
        wrong.extend([(i, references[j], motions[i]), (j, references[i], motions[j])])
    gaps = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for a, b in zip(bt.batches(true, 32, False), bt.batches(wrong, 32, False), strict=True):
            _, texts, x, mask = a
            x, mask = x.cuda(), mask.cuda()
            proper = bt.seq_logprob(model, x, mask, texts)
            swapped = bt.seq_logprob(model, x, mask, b[1])
            gaps.extend(np.array(proper) - np.array(swapped))
    values = np.array(gaps).reshape(-1, 2).mean(axis=1)
    return {
        "pair_count": len(values), "mean_gap": float(values.mean()),
        "correct_fraction": float((values > 0).mean()), "gaps": values.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variants", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--caption-assignment", action="store_true")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--data", choices=("csl_smplx", "phoenix_smplx", "how2sign_smplx_soke"),
                        default="csl_smplx")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.enable_cudnn_sdp(False)
    languages = {"csl_smplx": "zh_CN", "phoenix_smplx": "de_DE", "how2sign_smplx_soke": "en_XX"}
    language = languages[args.data]
    bt.BLEU_TOK = "zh" if language == "zh_CN" else "13a"
    validation = load_sign_smplx_split(yaml.safe_load(
        Path(f"configs/data/{args.data}.yaml").read_text(),
    ), args.split)
    to_index = {row["name"]: i for i, row in enumerate(validation.inputs)}
    with np.load(args.baseline, allow_pickle=False) as f:
        names = f.files
    index = [to_index[name] for name in names]
    references = [validation.inputs[i]["text"] for i in index]
    ground_truth = [validation.targets[i] for i in index]
    pairs = []
    if args.caption_assignment:
        pairs = caption_pairs([validation.inputs[i] for i in index], ground_truth)
        if not pairs:
            raise ValueError("No duration-matched caption pairs are available")
    model = bt.MBartBT(lang=language)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.cuda().eval()
    variants = {
        "ground_truth": ground_truth,
        "static_zero_pose": [np.zeros_like(x) for x in ground_truth],
    }
    paths = [args.baseline, *args.variants]
    folders = Counter(path.parent.name for path in paths)
    tags = [path.parent.name if folders[path.parent.name] == 1 else path.stem for path in paths]
    if len(set(tags)) != len(tags) or variants.keys() & set(tags):
        raise ValueError("Each prediction archive needs a distinct folder name or file stem")
    for tag, path in zip(tags, paths, strict=True):
        with np.load(path, allow_pickle=False) as f:
            if set(names) != set(f.files):
                raise ValueError(f"Evaluation IDs differ for {path}")
            variants[tag] = [f[name] for name in names]
    result = {"split": args.split, "data": args.data, "scorer": str(args.checkpoint),
              "corpus_size": len(names),
              "score": {}}
    if pairs:
        result["caption_pairs"] = [(names[i], names[j]) for i, j in pairs]
    baseline_tag = tags[0]
    for key, motions in variants.items():
        val = bt.evaluate(model, list(zip(names, references, motions, strict=True)), "cuda")
        result["score"][key] = {k: v for k, v in val.items() if k != "examples"}
        if pairs:
            result["score"][key]["assignment"] = assignment(model, motions, references, pairs)
        current = result["score"][key].copy()
        if pairs:
            current["assignment"] = {k: v for k, v in current["assignment"].items() if k != "gaps"}
        print(key, current, flush=True)
    if pairs:
        signal = {k: np.array(s["assignment"]["gaps"]) for k, s in result["score"].items()}
        anchor = signal[baseline_tag]
        draws = np.random.default_rng(244).integers(len(anchor), size=(5000, len(anchor)))
        result["assignment_margin_delta_from_baseline"] = {
            k: {"mean": float((value - anchor).mean()),
                "ci95": np.quantile((value - anchor)[draws].mean(axis=1),
                                    (.025, .975)).tolist()}
            for k, value in signal.items() if k != baseline_tag
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
