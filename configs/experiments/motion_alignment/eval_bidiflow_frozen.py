"""Official frozen test evaluation for Method 10: BiDiFlow-LLM (28L Bidirectional Qwen3-0.6B Smooth-GP Flow).

Runs strictly after all model/operating-point choices are locked on validation.
Evaluates the standalone VQ-free, single-backbone BiDiFlowSigner bundle on the official test split
(all 10 SOKE metrics + duration MAE & length ratio + Anti-Regression-to-Mean Realism Audit +
5-Defect Physical Audit + independent MaDiS SiCLIP R@1/R@5/R@10 + 10,000-sample paired cluster
bootstrap vs frozen A4, A4 + Planner 5, PropFlow-Sign, UniPropFlow, and LexiPropFlow) and appends
to results/test_access_log.jsonl.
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

from methods.motion_alignment.bidiflow_llm import BiDiFlowSigner, pack_bidiflow_checkpoint
from methods.motion_alignment.core.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.unipropflow import compute_realism_audit
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation import evaluate
from slp.evaluation.metrics import cluster_bootstrap_ci, soke_protocol_scores
from slp.evaluation.smplx_fk import SMPLXJoints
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


def _physical_audit(preds: list[np.ndarray], targets: list[np.ndarray]) -> dict[str, float]:
    fk_cpu = SMPLXJoints(device="cpu")
    sub = np.linspace(0, len(preds) - 1, min(150, len(preds)), dtype=int).tolist()
    jerk_w, hf_w, lf_w, biman_v, idle_l = [], [], [], [], []
    for i in sub:
        pr, gt = preds[i], targets[i]
        gb = fk_cpu(gt)[0]
        pb = fk_cpu(pr)[0]
        gw, pw = gb[:, [20, 21]].numpy(), pb[:, [20, 21]].numpy()
        gwr, pwr = gw - gb[:, 12:13].numpy(), pw - pb[:, 12:13].numpy()
        if len(gt) >= 6 and len(pr) >= 6:
            jerk_w.append(
                np.linalg.norm(np.diff(pw, n=3, axis=0), axis=-1).mean()
                / max(np.linalg.norm(np.diff(gw, n=3, axis=0), axis=-1).mean(), 1e-6)
            )

        def _sp(x):
            xc = x - x.mean(0, keepdims=True)
            f = np.fft.rfftfreq(len(x), d=1.0 / 25.0)
            s = np.fft.rfft(xc, axis=0)
            p = (np.abs(s) ** 2).mean((1, 2)) / max(len(x), 1)
            s_lp = s.copy()
            s_lp[f > 3.0] = 0
            xlp = np.fft.irfft(s_lp, n=len(x), axis=0)
            return float(p[f > 4.0].sum()), float(np.sqrt((xlp**2).sum(-1).mean()))

        hg, lg = _sp(gwr)
        hp, lp = _sp(pwr)
        hf_w.append(hp / max(hg, 1e-7))
        lf_w.append(lp / max(lg, 1e-4))
        idx = np.linspace(0, len(pr) - 1, len(gt)).round().astype(int)
        pwa = pwr[idx]
        biman_v.append(float(np.linalg.norm((pwa[:, 0] - pwa[:, 1]) - (gwr[:, 0] - gwr[:, 1]), axis=-1).mean() * 100.0))
        im = gwr[:, 0, 1] < -0.35
        if im.sum() >= 3:
            idle_l.append(float((pwa[im, 0, 1] - gwr[im, 0, 1]).mean() * 100.0))
    return {
        "jerk_wrist_ratio": float(np.mean(jerk_w)),
        "hf_gt4Hz_pwr_ratio": float(np.mean(hf_w)),
        "lf_lt3Hz_amp_ratio": float(np.mean(lf_w)),
        "biman_vec_err_cm": float(np.mean(biman_v)),
        "idle_lhand_lift_cm": float(np.mean(idle_l)) if idle_l else 0.0,
    }


def _score_siclip(
    workspace: Path, corpus: str, split: str, ids: list[str], texts: list[str], npz_path: Path, out_json: Path
) -> dict:
    manifest = {
        "corpus": corpus,
        "split": split,
        "ids": ids,
        "texts": texts,
        "runs": {"bidiflow_llm": str(npz_path.parent.resolve())},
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
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-summary", type=Path, default=None)
    ap.add_argument("--propflow-dir", type=Path, default=None)
    ap.add_argument("--uniprop-dir", type=Path, default=None)
    ap.add_argument("--lexiprop-dir", type=Path, default=None)
    ap.add_argument("--steps-ode", type=int, default=4)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--exp-tag", default="bidiflow_llm_s2")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    git = git_info()
    if args.split == "test" and not args.allow_dirty and (git["dirty"] or not git["commit"]):
        raise RuntimeError("Refusing test evaluation on a dirty tree without --allow-dirty")

    os.environ["SLP_SMPLX_DIR"] = str(ws / "third_party/SOKE/deps/smpl_models")
    os.environ["SLP_SOKE_STATS"] = str(ws / "third_party/SOKE/deps/stats")
    torch.set_num_threads(4)
    set_seed(0, True)

    dataset, val_n, test_n = DATASETS[args.corpus]
    expected_n = test_n if args.split == "test" else val_n

    args.out.mkdir(parents=True, exist_ok=True)
    bundle_pt = args.out / "bidiflow_model.pt"
    pack_bidiflow_checkpoint(
        args.uni_codec,
        args.ckpt,
        bundle_pt,
        steps=args.steps_ode,
        cfg_scale=args.cfg_scale,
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
    signer = BiDiFlowSigner(bundle_pt, device=device)
    preds = signer.generate(sp.inputs, draw=0, batch_size=32)
    preds_d2 = signer.generate(sp.inputs, draw=1, batch_size=32)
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
    scores.update(_physical_audit(preds, targets))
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
    siclip_bf = clip_res["scores"]["bidiflow_llm"]
    scores.update(siclip_bf["recall"])
    per_arrays["R@1"] = 100.0 * (np.asarray(siclip_bf["ranks_zero_based"]) == 0)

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
        ("lexipropflow", args.lexiprop_dir, "lexipropflow"),
    ]:
        if pdir is not None and (pdir / "run/per_clip.npz").is_file():
            p_per = np.load(pdir / "run/per_clip.npz")
            p_scores = json.loads((pdir / "siclip.json").read_text())["scores"]
            p_clip = p_scores[run_key] if run_key in p_scores else next(iter(p_scores.values()))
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
                        "submethod": "bidiflow_llm",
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
        "bundle": str(bundle_pt),
        "bundle_sha256": bundle_sha,
        "inference": {
            "steps_ode": args.steps_ode,
            "cfg_scale": args.cfg_scale,
        },
        "scores": scores,
        "paired_vs": paired_vs,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
