"""Official frozen test evaluation for Method 5: KineFlow-LLM (KineFlowSigner).

Runs strictly after all model/operating-point choices are locked on validation.
Evaluates the standalone VQ-free, teacher-free 1-pass-LLM + 4-step-Flow KineFlowSigner bundle
on the official test split (all 10 SOKE metrics + length-calibrated DTW-JPE/step + duration MAE +
independent MaDiS SiCLIP R@1/R@5/R@10 + 10,000-sample paired cluster bootstrap vs frozen A4,
A4 + Planner 5, and BridgePathField v3) and appends to results/test_access_log.jsonl.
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

from methods.motion_alignment.kineflow_llm import (
    DEFAULT_QWEN_PATH,
    KineFlowSigner,
    pack_kineflow_checkpoint,
)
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
        "runs": {"kineflow": str(npz_path.parent.resolve())},
    }
    man_path = out_json.with_name("manifest.json")
    man_path.write_text(json.dumps(manifest))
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
    ap.add_argument("--a4", type=Path, required=True)
    ap.add_argument("--kineflow-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qwen-path", type=Path, default=Path(DEFAULT_QWEN_PATH))
    ap.add_argument("--ref-summary", type=Path, default=None)
    ap.add_argument("--bridge-dir", type=Path, default=None, help="Optional BridgePathField v3 test dir for paired bootstrap")
    ap.add_argument("--steps-ode", type=int, default=4)
    ap.add_argument("--sigma-body", type=float, default=0.28)
    ap.add_argument("--sigma-hand", type=float, default=0.52)
    ap.add_argument("--vel-scale", type=float, default=1.0)
    ap.add_argument("--no-feedback", action="store_true")
    ap.add_argument("--mode", choices=["flow", "anchor"], default="flow")
    ap.add_argument("--exp-tag", default="kineflow_v3")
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
    bundle_pt = args.out / "kineflow_model.pt"
    pack_kineflow_checkpoint(
        args.a4 / "checkpoints/model.pt",
        args.kineflow_ckpt,
        bundle_pt,
        qwen_path=args.qwen_path,
        steps=args.steps_ode,
        sigma_body=args.sigma_body,
        sigma_hand=args.sigma_hand,
        vel_scale=args.vel_scale,
        use_feedback=not args.no_feedback,
        use_elastic_duration=True,
        mode=args.mode,
    )
    bundle_sha = _sha256(bundle_pt)

    cfg = yaml.safe_load((ws / "configs/data" / f"{dataset}.yaml").read_text())
    cfg["data"]["root"] = str(ws / cfg["data"]["root"])
    cfg["data"]["stats"] = os.environ["SLP_SOKE_STATS"]
    sp = load_sign_smplx_split(cfg, args.split)
    ids = [item["name"] for item in sp.inputs]
    texts = [item["text"] for item in sp.inputs]
    assert len(ids) == len(set(ids)) == expected_n, f"Expected {expected_n} clips, got {len(ids)}"
    targets = [sp.targets[i] for i in range(expected_n)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    signer = KineFlowSigner(bundle_pt, device=device, qwen_path_override=ws / args.qwen_path)
    preds = signer.generate(sp.inputs, draw=0, batch_size=24)
    assert len(preds) == expected_n
    assert all(p.ndim == 2 and p.shape[1] == 133 and np.isfinite(p).all() for p in preds)

    pred_dir = args.out / "run"
    pred_dir.mkdir(exist_ok=True)
    npz_path = pred_dir / "predictions.npz"
    np.savez(npz_path, **dict(zip(ids, preds, strict=True)))
    del signer
    torch.cuda.empty_cache()

    # 1. Official SOKE metrics + duration diagnostics
    scores = evaluate(preds, targets, METRICS)
    gt_lens = np.asarray([len(t) for t in targets], dtype=np.float64)
    pr_lens = np.asarray([len(p) for p in preds], dtype=np.float64)
    scores["dur_mae_frames"] = float(np.abs(pr_lens - gt_lens).mean())
    scores["dur_len_ratio"] = float(pr_lens.mean() / gt_lens.mean())

    per = soke_protocol_scores(preds, targets)
    per_arrays = {
        "body": per["jpe_body"],
        "hand": 0.5 * (per["jpe_lhand"] + per["jpe_rhand"]),
        "all": per["jpe_all"],
    }
    np.savez(pred_dir / "per_clip.npz", **per_arrays, lengths=list(map(len, preds)))

    # 2. Independent MaDiS SiCLIP
    clip_res = _score_siclip(ws, args.corpus, args.split, ids, texts, npz_path, args.out / "siclip.json")
    siclip_kf = clip_res["scores"]["kineflow"]
    scores.update(siclip_kf["recall"])
    per_arrays["R@1"] = 100.0 * (np.asarray(siclip_kf["ranks_zero_based"]) == 0)

    # 3. Paired 95% cluster bootstrap vs A4, Planner5, and optionally BridgePathField v3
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

    if args.bridge_dir is not None and (args.bridge_dir / "run/per_clip.npz").is_file():
        b_per = np.load(args.bridge_dir / "run/per_clip.npz")
        b_clip = json.loads((args.bridge_dir / "siclip.json").read_text())["scores"]["bridge"]
        b_r1 = 100.0 * (np.asarray(b_clip["ranks_zero_based"]) == 0)
        paired_vs["bridge_v3"] = {
            "body": cluster_bootstrap_ci(per_arrays["body"] - b_per["body"], clusters, n_boot=10000)[:3],
            "hand": cluster_bootstrap_ci(per_arrays["hand"] - b_per["hand"], clusters, n_boot=10000)[:3],
            "all": cluster_bootstrap_ci(per_arrays["all"] - b_per["all"], clusters, n_boot=10000)[:3],
            "R@1": cluster_bootstrap_ci(per_arrays["R@1"] - b_r1, batch_groups, n_boot=10000)[:3],
        }

    # 4. Append official test access log if split == test
    if args.split == "test":
        with (ws / "results/test_access_log.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "event": "evaluated",
                        "method": "motion_alignment",
                        "submethod": "kineflow_llm",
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
            "mode": args.mode,
            "steps_ode": args.steps_ode,
            "sigma_body": args.sigma_body,
            "sigma_hand": args.sigma_hand,
            "vel_scale": args.vel_scale,
            "use_feedback": not args.no_feedback,
        },
        "metrics": scores,
        "paired_delta_ci95_vs": paired_vs,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
