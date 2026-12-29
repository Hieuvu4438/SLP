"""CPU validation audit. Reuse stored SOKE scores and run MaDiS SiCLIP on the same named poses.

Run from the repository root in outputs/slp_redesign/venv_siclip. No training, no test
loader, no positional caches. The first run is the control. Output is for development.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")

import numpy as np
import yaml

from check_val import METRICS, REFERENCE_POSES, inspect_run
from panel import CORPORA, sha256, validation

PA = ("soke_dtw_pa_jpe_body", "soke_dtw_pa_jpe_hand", "soke_dtw_pa_jpe_body_ua")


def read_runs(corpus, runs, names):
    cfg = Path("configs/data") / (CORPORA[corpus] + ".yaml")
    expected = yaml.safe_load(cfg.read_text())["data"]
    rows, seen = [], set()
    for folder in runs:
        row, lengths = inspect_run(folder, corpus, names, expected)
        if row["pose_sha256"] in seen:
            raise ValueError(f"Duplicate poses: {folder}")
        seen.add(row["pose_sha256"])
        if rows and rows[0]["seed"] != row["seed"]:
            raise ValueError(f"Different run seeds: {folder}")
        if folder.parent.parent.name == "report_residual_val" and row["pose_sha256"] != REFERENCE_POSES[corpus]:
            raise ValueError("Frozen reference mismatch")
        scores = json.loads((folder / "metrics.json").read_text())
        for key in PA:
            if key in scores and not math.isfinite(scores[key]):
                raise ValueError(f"Invalid {key}")
            row[key] = scores.get(key)
        row.update(frames=sum(lengths), config_sha256=sha256(folder / "config.yaml"))
        rows.append(row)
    return rows


def batch_interval(diff, size):
    """Paired resampling of intact retrieval batches, conditional on this fixed grouping."""
    groups = np.arange(0, len(diff), size)
    numer = np.add.reduceat(diff, groups)
    denom = np.diff(np.r_[groups, len(diff)])
    pick = np.random.default_rng(20261229).integers(len(groups), size=(5000, len(groups)))
    draws = 100 * numer[pick].sum(1) / denom[pick].sum(1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=sorted(CORPORA))
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dest = args.out.resolve()
    if len(args.runs) < 2 or dest.exists() or not dest.is_relative_to(Path("outputs").resolve()):
        parser.error("Provide a control, at least one candidate and a new output under outputs/")
    dev = validation(args.corpus)
    ids = [row["name"] for row in dev.inputs]
    texts = [row["text"] for row in dev.inputs]
    rows = read_runs(args.corpus, args.runs, ids)
    frames = sum(len(x) for x in dev.targets)
    print(args.corpus, len(ids), "val IDs. Matched run seed", rows[0]["seed"], flush=True)

    import torch
    from lightning_fabric.utilities.device_dtype_mixin import _DeviceDtypeModuleMixin as Lightning
    from configs.experiments.morae_slp import score_ssl_siclip as scorer

    root = Path.cwd()
    madis = scorer.RELEASE
    provenance = dict(
        corpus=args.corpus, split="val", ids=ids, argv=sys.argv, torch=torch.__version__,
        madis_commit=subprocess.check_output(["git", "-C", str(madis), "rev-parse", "HEAD"], text=True).strip(),
        checkpoint_sha256=sha256(madis / "hf_assets/siclip.ckpt"),
        model_sha256=sha256(madis / "mGPT/models/madis.py"), scorer_sha256=sha256(Path(scorer.__file__)),
        audit_sha256=sha256(Path(__file__)),
        text_order_sha256=hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest(),
        variant="MaDiS release logits, dim=1, diagonal match, fixed val order, CPU",
    )
    source = scorer.load_stats("third_party/SOKE/deps/stats")
    # Same CPU adapter as docs/slp_redesign/audit/siclip.py. The MaDiS loader
    # selects its evaluation weights and stats. No MaDiS dataloader is iterated.
    def cpu(obj, *_a, **_kw):
        return obj

    with patch.object(Lightning, "cuda", cpu), patch.object(torch.nn.Module, "cuda", cpu), patch.object(torch.Tensor, "cuda", cpu):
        try:
            model, size, stats, crop = scorer.load_scorer(args.corpus)
        finally:
            os.chdir(root)
        if size != 45:
            raise ValueError(f"Unexpected retrieval pool {size}")
        provenance.update(batch_size=size, crop=list(crop), target_frames=frames)
        for index, (row, folder) in enumerate(zip(rows, args.runs, strict=True)):
            pred = folder / "predictions.npz"
            if sha256(pred) != row["archive_sha256"]:
                raise ValueError("Prediction archive changed during comparison")
            with np.load(pred, allow_pickle=False) as archive:
                poses = [archive[name.replace("/", "__")] for name in ids]
            scores = scorer.evaluate(model, size, texts, poses, source, stats, crop)
            hits = (np.asarray(scores["ranks_zero_based"]) == 0).astype(int)
            if len(hits) != len(ids) or not math.isclose(100 * hits.mean(), scores["recall"]["R@1"], abs_tol=1e-8):
                raise ValueError("Invalid SiCLIP output")
            row.update(siclip_r1=scores["recall"]["R@1"], hits=hits.tolist(), length_ratio=row["frames"] / frames)
            if index:
                row["delta_vs_control"] = {k: row[k] - rows[0][k] for k in (*METRICS, *PA, "siclip_r1", "length_ratio")
                                           if row[k] is not None and rows[0][k] is not None}
                row["siclip_delta_batch_ci95_pp"] = batch_interval(hits - rows[0]["hits"], size)
            print(folder, "Body %.4f Hands %.4f SiCLIP %.2f%% length %.3f" %
                  (row[METRICS[0]], row[METRICS[1]], row["siclip_r1"], row["length_ratio"]), flush=True)
    payload = json.dumps(dict(**provenance, rows=rows), indent=2, allow_nan=False)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x") as out:
        out.write(payload + "\n")


if __name__ == "__main__":
    main()
