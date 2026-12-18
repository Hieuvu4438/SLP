"""Official frozen test evaluation for Method 8: LexiPropFlow (Single-Encoder mBART).

Runs strictly after all model/operating-point choices are locked on validation.
Evaluates the standalone VQ-free, teacher-free LexiPropFlowSigner bundle on the official test split
(all 10 SOKE metrics + duration MAE & length ratio + Anti-Regression-to-Mean Realism Audit +
independent MaDiS SiCLIP R@1/R@5/R@10 + 10,000-sample paired cluster bootstrap vs frozen A4,
A4 + Planner 5, PropFlow-Sign, and UniPropFlow) and appends to results/test_access_log.jsonl.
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

from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.lexipropflow import LexiPropFlowSigner, pack_lexipropflow_checkpoint
from methods.motion_alignment.unipropflow import compute_realism_audit
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_protocol_scores
from slp.utils.git import git_info
from slp.utils.seed import set_seed

DATASETS = {
    "phoenix": ("phoenix_smplx", 519, 642),
    "csl": ("csl_smplx", 1077, 1176),
    "how2sign": ("how2sign_smplx_soke", 1722, 2316),
}

METRICS = [
    "soke_dtw_jpe_hand",
    "soke_dtw_jpe_body",
    "soke_dtw_jpe_all",
    "soke_dtw_pa_jpe_hand",
    "soke_dtw_pa_jpe_body",
    "soke_dtw_pa_jpe_body_ua",
    "soke_speed_ratio_hand",
    "soke_speed_ratio_body",
    "soke_accel_ratio_hand",
    "soke_accel_ratio_body",
]


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _score_siclip(
    workspace: Path, corpus: str, split: str, ids: list[str], texts: list[str], npz_path: Path, out_json: Path
) -> dict:
    manifest = {
        "corpus": corpus,
        "split": split,
        "ids": ids,
        "texts": texts,
        "runs": {"lexipropflow": str(npz_path.parent.resolve())},
    }
    out_json.with_name("manifest.json").write_text(json.dumps(manifest))
    subprocess.run(
        [
            str(workspace / "third_party/MaDiS/.venv/bin/python"),
            str(workspace / "configs/experiments/motion_alignment/eval_frozen.py"),
            "--score-archives",
            "--workspace",
            str(workspace),
            "--out",
            str(out_json.parent.resolve()),
        ],
        check=True,
        stdout=(out_json.parent / "siclip.log").open("w"),
        stderr=subprocess.STDOUT,
    )
    return json.loads((out_json.parent / "siclip.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--corpus", choices=list(DATASETS), required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--uni-codec", type=Path, required=True)
    ap.add_argument("--lexi-ckpt", type=Path, required=True)
    ap.add_argument("--a4-duration-pt", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-summary", type=Path, default=None)
    ap.add_argument("--propflow-dir", type=Path, default=None)
    ap.add_argument("--uniprop-dir", type=Path, default=None)
    ap.add_argument("--steps-ode", type=int, default=4)
    ap.add_argument("--sigma-body", type=float, default=0.28)
    ap.add_argument("--sigma-hand", type=float, default=0.55)
    ap.add_argument("--cfg-scale", type=float, default=1.15)
    ap.add_argument("--mbr-k", type=int, default=1)
    ap.add_argument("--use-a4-duration", action="store_true")
    ap.add_argument("--no-feedback", action="store_true")
    ap.add_argument("--exp-tag", default="lexipropflow_sharp")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    git = git_info()
    if args.split == "test" and not args.allow_dirty and (git["dirty"] or not git["commit"]):
        raise RuntimeError("Refusing test evaluation on a dirty tree without --allow-dirty")

    os.environ["SLP_SMPLX_DIR"] = str(ws / "third_party/SOKE/deps/smpl_models")
    os.environ["SLP_SOKE_STATS"] = str(ws / "third_party/SOKE/deps/stats")
    torch.set_num_threads(3)
    set_seed(0, True)

    dataset, val_n, test_n = DATASETS[args.corpus]
    expected_n = test_n if args.split == "test" else val_n

    args.out.mkdir(parents=True, exist_ok=True)
    bundle_pt = args.out / "lexipropflow_model.pt"
    pack_lexipropflow_checkpoint(
        args.uni_codec,
        args.lexi_ckpt,
        bundle_pt,
        a4_duration_pt=args.a4_duration_pt,
        steps=args.steps_ode,
        sigma_body=args.sigma_body,
        sigma_hand=args.sigma_hand,
        cfg_scale=args.cfg_scale,
        mbr_k=args.mbr_k,
        use_feedback=not args.no_feedback,
        use_elastic_duration=not args.use_a4_duration,
    )
    bundle_sha = _sha256(bundle_pt)

    cfg = yaml.safe_load((ws / "configs/data" / f"{dataset}.yaml").read_text())
    cfg["data"]["root"] = str(ws / cfg["data"]["root"])
    cfg["data"]["stats"] = os.environ["SLP_SOKE_STATS"]
    sp = load_sign_smplx_split(cfg, args.split)
    ids = [item["name"] for item in sp.inputs]
    texts = [item["text"] for item in sp.inputs]
    assert len(ids) == len(set(ids)) == expected_n
    targets = [sp.targets[i] for i in range(expected_n)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    signer = LexiPropFlowSigner(bundle_pt, device=device)
    preds = signer.generate(sp.inputs, draw=0, batch_size=32)
    preds_d2 = signer.generate(sp.inputs, draw=1, batch_size=32, mbr_k=1)
    assert len(preds) == expected_n
    assert all(p.ndim == 2 and p.shape[1] == 133 and np.isfinite(p).all() for p in preds)

    pred_dir = args.out / "run"
    pred_dir.mkdir(exist_ok=True)
    npz_path = pred_dir / "predictions.npz"
    np.savez(npz_path, **dict(zip(ids, preds, strict=True)))
    del signer
    torch.cuda.empty_cache()

    scores = evaluate(preds, targets, METRICS)
    gt_lens = np.asarray([len(t) for t in targets], dtype=np.float64)
    pr_lens = np.asarray([len(p) for p in preds], dtype=np.float64)
    scores["dur_mae_frames"] = float(np.abs(pr_lens - gt_lens).mean())
    scores["dur_len_ratio"] = float(pr_lens.mean() / gt_lens.mean())
    fk_audit = DifferentiableSMPLXFK().to(device).eval()
    scores.update(compute_realism_audit(preds, targets, fk_audit, preds_draw2=preds_d2, device=device))
    del fk_audit, preds_d2
    torch.cuda.empty_cache()

    per = soke_protocol_scores(preds, targets)
    per_arrays = {
        "body": per["jpe_body"],
        "hand": 0.5 * (per["jpe_lhand"] + per["jpe_rhand"]),
        "all": per["jpe_all"],
    }
    np.savez(pred_dir / "per_clip.npz", **per_arrays, lengths=list(map(len, preds)))

    clip_res = _score_siclip(ws, args.corpus, args.split, ids, texts, npz_path, args.out / "siclip.json")
    siclip_lp = clip_res["scores"]["lexipropflow"]
    scores.update(siclip_lp["recall"])
    per_arrays["R@1"] = 100.0 * (np.asarray(siclip_lp["ranks_zero_based"]) == 0)

    paired_vs = {}
    if args.corpus == "csl":
        clusters = [t.strip() for t in texts]
    elif args.corpus == "how2sign":
        clusters = [s.rsplit("_", 1)[0] for s in ids]
    else:
        clusters = [s.rsplit("-", 1)[0] for s in ids]
    batch_groups = np.arange(len(ids)) // int(clip_res["batch_size"])

    if args.ref_summary is not None and args.ref_summary.is_file():
        ref = json.loads(args.ref_summary.read_text())
        for ref_arm in ("a4", "planner5"):
            if ref_arm not in ref.get("runs", {}):
                continue
            rdir = Path(ref["runs"][ref_arm])
            if not (rdir / "per_clip.npz").is_file() or not (rdir / "siclip.json").is_file():
                continue
            ref_per = np.load(rdir / "per_clip.npz")
            ref_clip = json.loads((rdir / "siclip.json").read_text())
            ref_r1 = 100.0 * (np.asarray(ref_clip["ranks_zero_based"]) == 0)
            paired_vs[ref_arm] = {
                "body": cluster_bootstrap_ci(per_arrays["body"] - ref_per["body"], clusters, n_boot=10000)[:3],
                "hand": cluster_bootstrap_ci(per_arrays["hand"] - ref_per["hand"], clusters, n_boot=10000)[:3],
                "all": cluster_bootstrap_ci(per_arrays["all"] - ref_per["all"], clusters, n_boot=10000)[:3],
                "R@1": cluster_bootstrap_ci(per_arrays["R@1"] - ref_r1, batch_groups, n_boot=10000)[:3],
            }

    for label, pdir, run_key in [
        ("propflow", args.propflow_dir, "propflow"),
        ("unipropflow", args.uniprop_dir, "unipropflow"),
    ]:
        if pdir is not None and (pdir / "run/per_clip.npz").is_file():
            p_per = np.load(pdir / "run/per_clip.npz")
            p_clip = json.loads((pdir / "siclip.json").read_text())["scores"][run_key]
            p_r1 = 100.0 * (np.asarray(p_clip["ranks_zero_based"]) == 0)
            paired_vs[label] = {
                "body": cluster_bootstrap_ci(per_arrays["body"] - p_per["body"], clusters, n_boot=10000)[:3],
                "hand": cluster_bootstrap_ci(per_arrays["hand"] - p_per["hand"], clusters, n_boot=10000)[:3],
                "all": cluster_bootstrap_ci(per_arrays["all"] - p_per["all"], clusters, n_boot=10000)[:3],
                "R@1": cluster_bootstrap_ci(per_arrays["R@1"] - p_r1, batch_groups, n_boot=10000)[:3],
            }

    if args.split == "test":
        with (ws / "results/test_access_log.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "event": "evaluated",
                        "method": "motion_alignment",
                        "submethod": "lexipropflow",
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
        "seed": 0,
        "commit": git["commit"],
        "checkpoint_sha256": bundle_sha,
        "inference": {
            "steps_ode": args.steps_ode,
            "sigma_body": args.sigma_body,
            "sigma_hand": args.sigma_hand,
            "cfg_scale": args.cfg_scale,
            "mbr_k": args.mbr_k,
            "use_feedback": not args.no_feedback,
            "use_elastic_duration": not args.use_a4_duration,
        },
        "metrics": scores,
        "paired_delta_ci95_vs": paired_vs,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
