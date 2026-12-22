"""Official locked single-pass frozen test evaluator for CAF-Sign (chereme_anchor_flow).

Runs strictly AFTER all design and operating-point choices are locked on validation, from a clean
committed git tree. Computes:
  - All 10 official SOKE metrics + duration MAE & length tertiles
  - Full-orientation realism & 5-defect physical audit + 4-chereme simultaneous binding coverage
  - Independent MaDiS SiCLIP R@1 / R@5 / R@10
  - 10,000-sample paired cluster bootstrap 95% CIs vs frozen baselines
  - Appends provenance entry to results/test_access_log.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_protocol_scores
from slp.utils.git import git_info
from slp.utils.seed import set_seed

from .diagnostics import SOKE_METRICS, compute_full_diagnostics
from .geometry import KinemaSMPLX
from .method import CAFSignInferenceBundle

DATASETS = {
    "phoenix": ("phoenix_smplx", 519, 642),
    "csl": ("csl_smplx", 1077, 1176),
    "how2sign": ("how2sign_smplx_soke", 1722, 2316),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _score_siclip(workspace: Path, corpus: str, split: str, ids: list[str], texts: list[str], pred_dir: Path, out_dir: Path) -> dict:
    manifest = {
        "corpus": corpus,
        "split": split,
        "ids": ids,
        "texts": texts,
        "runs": {"caf_sign": str(pred_dir.resolve())},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{workspace}:{workspace / 'src'}"
    subprocess.run(
        [
            str(workspace / "third_party/MaDiS/.venv/bin/python"),
            str(workspace / "configs/experiments/motion_alignment/eval_frozen.py"),
            "--score-archives",
            "--workspace",
            str(workspace),
            "--out",
            str(out_dir.resolve()),
        ],
        check=True,
        env=env,
        stdout=(out_dir / "siclip.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    return json.loads((out_dir / "siclip.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, default=Path("."))
    ap.add_argument("--corpus", choices=list(DATASETS), required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bidiflow-dir", type=Path, default=None)
    ap.add_argument("--exp-tag", default="caf_sign_s4")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    git = git_info()
    if args.split == "test" and not args.allow_dirty and (git["dirty"] or not git["commit"]):
        raise RuntimeError("Refusing official test evaluation on a dirty git tree without --allow-dirty")

    os.environ["SLP_SMPLX_DIR"] = str(ws / "third_party/SOKE/deps/smpl_models")
    os.environ["SLP_SOKE_STATS"] = str(ws / "third_party/SOKE/deps/stats")
    torch.set_num_threads(4)
    set_seed(0, True)

    dataset, val_n, test_n = DATASETS[args.corpus]
    expected_n = test_n if args.split == "test" else val_n
    args.out.mkdir(parents=True, exist_ok=True)
    bundle_sha = _sha256(args.bundle)

    cfg = yaml.safe_load((ws / "configs/data" / f"{dataset}.yaml").read_text())
    cfg["data"]["root"] = str(ws / cfg["data"]["root"])
    cfg["data"]["stats"] = os.environ["SLP_SOKE_STATS"]
    sp = load_sign_smplx_split(cfg, args.split)
    ids = [x["name"] for x in sp.inputs]
    texts = [x["text"] for x in sp.inputs]
    assert len(ids) == len(set(ids)) == expected_n
    targets = [np.asarray(sp.targets[i], dtype=np.float32) for i in range(expected_n)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    signer = CAFSignInferenceBundle(args.bundle, device=device)
    preds = signer.generate(sp.inputs, draw=0, seed=0, batch_size=32)
    preds_d2 = signer.generate(sp.inputs, draw=1, seed=0, batch_size=32)
    assert len(preds) == expected_n
    assert all(p.ndim == 2 and p.shape[1] == 133 and np.isfinite(p).all() for p in preds)

    pred_dir = args.out / "run"
    pred_dir.mkdir(exist_ok=True)
    npz_path = pred_dir / "predictions.npz"
    np.savez(npz_path, **dict(zip(ids, preds, strict=True)))
    del signer
    torch.cuda.empty_cache()

    scores = evaluate(preds, targets, SOKE_METRICS)
    fk = KinemaSMPLX().to(device).eval()
    scores.update(
        compute_full_diagnostics(
            preds, targets, fk, preds_draw2=preds_d2, subsample_anatomy=200,
            fps=(24.0 if args.corpus == "how2sign" else 25.0), device=device,
        )
    )
    del fk, preds_d2
    torch.cuda.empty_cache()

    per = soke_protocol_scores(preds, targets)
    per_arrays = {
        "body": per["jpe_body"],
        "hand": 0.5 * (per["jpe_lhand"] + per["jpe_rhand"]),
        "all": per["jpe_all"],
    }
    np.savez(pred_dir / "per_clip.npz", **per_arrays, lengths=list(map(len, preds)))

    clip_res = _score_siclip(ws, args.corpus, args.split, ids, texts, pred_dir, args.out)
    siclip_caf = clip_res["scores"]["caf_sign"]
    scores.update(siclip_caf["recall"])
    per_arrays["R@1"] = 100.0 * (np.asarray(siclip_caf["ranks_zero_based"]) == 0)

    paired_vs = {}
    if args.corpus == "csl":
        clusters = [t.strip() for t in texts]
    elif args.corpus == "how2sign":
        clusters = [s.rsplit("_", 1)[0] for s in ids]
    else:
        clusters = [s.rsplit("-", 1)[0] for s in ids]
    batch_groups = np.arange(len(ids)) // int(clip_res["batch_size"])

    if args.bidiflow_dir is not None and (args.bidiflow_dir / "run/per_clip.npz").is_file():
        b_per = np.load(args.bidiflow_dir / "run/per_clip.npz")
        b_scores = json.loads((args.bidiflow_dir / "siclip.json").read_text())["scores"]
        b_clip = next(iter(b_scores.values()))
        b_r1 = 100.0 * (np.asarray(b_clip["ranks_zero_based"]) == 0)
        paired_vs["bidiflow_llm"] = {
            "body": cluster_bootstrap_ci(per_arrays["body"] - b_per["body"], clusters, n_boot=10000)[:3],
            "hand": cluster_bootstrap_ci(per_arrays["hand"] - b_per["hand"], clusters, n_boot=10000)[:3],
            "all": cluster_bootstrap_ci(per_arrays["all"] - b_per["all"], clusters, n_boot=10000)[:3],
            "R@1": cluster_bootstrap_ci(per_arrays["R@1"] - b_r1, batch_groups, n_boot=10000)[:3],
        }

    if args.split == "test":
        with (ws / "results/test_access_log.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "event": "evaluated",
                        "method": "chereme_anchor_flow",
                        "data": dataset,
                        "seed": 0,
                        "commit": git["commit"],
                        "experiment": f"{args.corpus}_frozen_{args.exp_tag}_{args.split}",
                        "run_dir": str(args.out),
                        "checkpoint_sha256": bundle_sha,
                        "n": expected_n,
                        "metrics": scores,
                    }
                )
                + "\n"
            )

    summary = {
        "corpus": args.corpus,
        "split": args.split,
        "n": expected_n,
        "commit": git["commit"],
        "bundle": str(args.bundle),
        "bundle_sha256": bundle_sha,
        "scores": scores,
        "paired_vs": paired_vs,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
