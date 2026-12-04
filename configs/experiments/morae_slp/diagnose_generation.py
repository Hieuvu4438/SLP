"""Dev-only text interventions and kinematic oracles for frozen SignRAE v3."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch

from methods.morae_slp.articulation_transport import broadcast_key
from methods.morae_slp.data import text_input, valid_frames
from methods.morae_slp.flow import integrate
from methods.morae_slp.method import Method
from methods.morae_slp.training import precision_context
from slp import geometry
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import (
    cluster_bootstrap_ci,
    dtw_cost,
    dtw_path,
    lowpass_kinematics,
    pairwise_part_cost,
)
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk
from slp.tracking.run import RunContext

RUNS = (
    ("phoenix_only", "seed0_20261126-051306-101792", 1.0),
    ("csl_60k_cont", "seed0_20261126-165759-601412", 0.7),
    ("how2sign_only", "seed0_20261126-084739-385442", 1.0),
)
SEED = 20261129


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def group(source, name):
    if source == "phoenix":
        return broadcast_key(name)
    if source == "how2sign":
        return re.sub(r"_\d+-\d+-rgb_front$", "", name)
    return name


def choose(cfg, val, count):
    seen = {normalized(row["text"]) for row in load_sign_smplx_split(cfg, "train").inputs}
    tuned = set(np.linspace(0, len(val) - 1, cfg["method"]["val_limit"], dtype=int))
    source = cfg["data"]["source"]
    strict = None
    if source == "how2sign":
        path = next((Path(cfg["data"]["root"]) / "val/re_aligned").glob("*.csv"))
        with path.open() as handle:
            strict = {r["SENTENCE_NAME"] for r in csv.DictReader(handle)
                      if float(r["END_REALIGNED"]) - float(r["START_REALIGNED"]) < 30}
    chosen = []
    for i in np.random.default_rng(SEED).permutation(len(val)):
        row = val.inputs[i]
        text = normalized(row["text"])
        if i in tuned or text in seen or (strict is not None and row["name"] not in strict):
            continue
        chosen.append(int(i))
        seen.add(text)
        if len(chosen) == count:
            return chosen
    raise ValueError(f"{source} could provide only {len(chosen)} of {count} distinct clips")


def donors(model, rows):
    from scipy.optimize import linear_sum_assignment
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts, lang = zip(*(text_input(item) for item in rows), strict=True)
    counts = np.asarray([len(x) for x in model.gen.text.tokenize(list(texts), list(lang))])
    vecs = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform(texts)
    cosine = (vecs @ vecs.T).toarray()
    cost = 2 * np.abs(np.log(counts[:, None] / counts[None, :])) - cosine
    for i in range(len(rows)):
        cost[i, i] = np.inf
    i, j = linear_sum_assignment(cost)
    assert np.array_equal(i, np.arange(len(rows)))
    return j, counts, cosine[i, j]


@torch.inference_mode()
def sample(model, rows, donor, temperature, noise_member=0, fixed_lengths=None):
    pairs = [text_input(item) for item in rows]
    texts, languages = zip(*pairs, strict=True)
    device = torch.device(model.device)
    languages = torch.tensor(languages, device=device)
    gen = model.gen
    keys = [f"{language}/{item['name']}" for language, item in zip(languages.tolist(), rows)]
    if noise_member:
        keys = [f"{key}#{noise_member}" for key in keys]
    result = {"correct": []}
    if not noise_member:
        result.update(swap=[], null=[])
    for start in range(0, len(rows), 16):
        which = np.arange(start, min(start + 16, len(rows)))
        lang = languages[which]
        drop = torch.zeros(len(which), dtype=torch.bool, device=device)
        with precision_context(device, model.precision):
            encoded, mask = gen.text([texts[i] for i in which], lang)
            if fixed_lengths is None:
                lengths = (gen.duration(encoded, mask, lang).float() + model.duration_bias).exp()
                lengths = lengths.round().clamp(40, 400).long()
            else:
                lengths = torch.as_tensor([fixed_lengths[i] for i in which], device=device)
            valid = valid_frames(lengths, int(lengths.max()))
            noise = model._noise([keys[i] for i in which], lengths.tolist()) * temperature
            conditions = [("correct", encoded, mask, drop)]
            if not noise_member:
                swapped, swapped_mask = gen.text([texts[donor[i]] for i in which], lang)
                conditions.extend((("swap", swapped, swapped_mask, drop),
                                   ("null", encoded, mask, ~drop)))
            for name, emb, m, d in conditions:
                condition = gen.dit.condition(emb, m, lang, d)
                latent = integrate(lambda x, t: gen.dit(x, t, valid, condition).float(),
                                   noise, 5, "euler", valid)
                with torch.autocast(device.type, enabled=False):
                    poses = model.space.decode_flow(latent.float(), lengths).cpu().numpy()
                result[name].extend(p[:n].copy() for p, n in zip(poses, lengths.tolist()))
    return result


def replace_wrist_orientation(fk, pred, ref):
    """Change only the two local wrist rotations to reach the reference global wrist frames."""
    mean, std = fk.mean[:30], fk.std[:30]
    paired = torch.as_tensor(np.stack([pred[:, :30], ref[:, :30]]), device=fk.device)
    local = geometry.aa_to_matrix((paired * std + mean).reshape(2, len(pred), 10, 3))
    global_rot = {}
    wrist = (20, 21)
    for joint in range(12, 22):  # the earlier rotations are identity in SOKE-133
        parent = int(fk.layer.parents[joint].item())
        rot = local[:, :, joint-12]
        global_rot[joint] = global_rot[parent] @ rot if parent in global_rot else rot
    restored = pred.copy()
    for joint in wrist:
        parent = int(fk.layer.parents[joint].item())
        desired = global_rot[joint][1]
        actual_parent = global_rot[parent][0]
        local_wrist = actual_parent.transpose(-1, -2) @ desired
        torch.testing.assert_close(actual_parent @ local_wrist, desired, atol=2e-5, rtol=0)
        feature = slice(3 * (joint-12), 3 * (joint-11))
        restored[:, feature] = ((geometry.matrix_to_aa(local_wrist) - mean[feature])
                               / std[feature]).cpu().numpy()
    return restored


def scores(pred, ref):
    def hand(align):
        totals, per_step = [], []
        for i in (1, 2):
            total, steps = dtw_cost(pairwise_part_cost(pred[i], ref[i], align=align))
            totals.append(total)
            per_step.append(total / steps)
        return float(np.mean(totals)), float(np.mean(per_step))

    body, body_steps = dtw_cost(pairwise_part_cost(
        pred[0][:, [0, *UPPER_BODY_IDX]], ref[0][:, [0, *UPPER_BODY_IDX]],
        wanted=list(range(1, len(UPPER_BODY_IDX) + 1))))
    jpe, jpe_step = hand("root")
    pa, pa_step = hand("procrustes")
    speed = np.mean([lowpass_kinematics(pred[i].cpu().numpy())[0] for i in (1, 2)])
    speed_gt = np.mean([lowpass_kinematics(ref[i].cpu().numpy())[0] for i in (1, 2)])
    return {"hand_jpe": jpe, "hand_pa": pa, "body_jpe": body, "hand_jpe_cm_per_step": 100*jpe_step,
            "hand_pa_cm_per_step": 100*pa_step, "body_jpe_cm_per_step": 100*body/body_steps,
            "hand_speed_ratio": float(speed / max(speed_gt, 1e-9))}


def oracle_errors(fk, pred, ref, pred_fk, ref_fk):
    # Fix one path before all interventions. Body DTW and normalized progress have
    # different timing assumptions. Keep the original corresponding pairs.
    joints = [0, *UPPER_BODY_IDX]
    idx = list(range(1, len(joints)))
    body_cost = pairwise_part_cost(pred_fk[0][:, joints], ref_fk[0][:, joints], wanted=idx)
    alignments = {"body_dtw": dtw_path(body_cost),
                  "progress": (np.rint(np.linspace(0, len(pred) - 1, len(ref))).astype(int),
                               np.arange(len(ref)))}
    out = {}
    for tag, (pi, ri) in alignments.items():
        base, target = pred[pi], ref[ri]
        hands_only = base.copy()
        hands_only[:, 30:120] = target[:, 30:120]
        body_only = base.copy()
        body_only[:, :30] = target[:, :30]
        points = {"base": tuple(a[pi] for a in pred_fk), "finger_oracle": fk(hands_only),
                  "carrier_oracle": fk(body_only),
                  "orientation_oracle": fk(replace_wrist_orientation(fk, base, target))}
        target_points = tuple(a[ri] for a in ref_fk)
        for name, values in points.items():
            def dist(i, relative):
                x, y = values[i], target_points[i]
                if relative:
                    x, y = x - x[:, :1], y - y[:, :1]
                return (x-y).norm(dim=-1).mean().item()
            out[f"{tag}_{name}_wrist_aligned_cm"] = 50 * (dist(1, True) + dist(2, True))
            out[f"{tag}_{name}_absolute_hand_cm"] = 50 * (dist(1, False) + dist(2, False))
    return out


def summarize(dataset, temperature, rows, items, perm, cosine, counts):
    labels = [group(dataset, row["name"]) for row in items]
    n = len(rows)
    # The swap reuses donor texts across targets. The intervals resample target
    # clusters conditional on this fixed assignment and these fixed checkpoints.
    comparisons = {}
    for arm in ("swap", "null", "seed_repeat"):
        stats = {}
        for key in rows[0]["correct"]:
            delta = np.array([r[arm][key] - r["correct"][key] for r in rows])
            stats[key] = [float(x) for x in cluster_bootstrap_ci(delta, labels, n_boot=4000)[:3]]
        comparisons[arm] = stats
    oracles = {}
    for key in rows[0]["oracles"]:
        baseline = re.sub(r"(finger|carrier|orientation)_oracle", "base", key)
        if baseline != key:
            delta = np.array([r["oracles"][key] - r["oracles"][baseline] for r in rows])
            oracles[key] = [float(x) for x in cluster_bootstrap_ci(delta, labels, n_boot=4000)[:3]]
    return {"clips": n, "clusters": len(set(labels)), "temperature": temperature,
            "median_donor_char_cosine": float(np.median(cosine)),
            "median_abs_token_diff": float(np.median(np.abs(counts-counts[perm]))),
            "means": {arm: {key: float(np.mean([r[arm][key] for r in rows])) for key in values}
                      for arm, values in rows[0].items() if isinstance(values, dict)},
            "differences_vs_correct_mean_ci95": comparisons,
            "oracle_differences_vs_base_mean_ci95": oracles,
            "length_mean_pred_and_ref": [float(np.mean([r[key] for r in rows]))
                                         for key in ("pred_length", "ref_length")]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=96)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    fk = default_fk("cuda")
    for name, seed_dir, temperature in RUNS:
        run = Path("outputs/runs") / f"morae_v2ctrl_{name}" / "morae_slp" / seed_dir
        cfg = load_yaml(run / "config.yaml")
        cfg["method"]["device"] = "cuda"
        dataset = cfg["data"]["source"]
        val = load_sign_smplx_split(cfg, "val")
        chosen = choose(cfg, val, args.clips)
        items = [val.inputs[i] for i in chosen]
        model = Method(cfg, RunContext(run, 0, logging.getLogger("probe")))
        model.load_checkpoint(run / "checkpoints/model.pt")
        assert model.prediction == "velocity" and model.memory_args is None
        perm, counts, cosine = donors(model, items)
        preds = sample(model, items, perm, temperature)
        preds["seed_repeat"] = sample(model, items, perm, temperature, 1)["correct"]
        rows = []
        for k, i in enumerate(chosen):
            ref = val.targets[i]
            ref_fk = fk(ref)
            arms_fk = {arm: fk(values[k]) for arm, values in preds.items()}
            row = {arm: scores(value, ref_fk) for arm, value in arms_fk.items()}
            row["oracles"] = oracle_errors(fk, preds["correct"][k], ref, arms_fk["correct"], ref_fk)
            row.update(name=items[k]["name"], donor=items[perm[k]]["name"],
                       cluster=group(dataset, items[k]["name"]),
                       pred_length=len(preds["correct"][k]), ref_length=len(ref))
            rows.append(row)
        summary = summarize(dataset, temperature, rows, items, perm, cosine, counts)
        meta = {"dataset": dataset, "run": str(run), "split": "val", "seed": SEED, **summary}
        (args.output / f"{dataset}.json").write_text(json.dumps(meta, indent=2, allow_nan=False)
                                                     + "\n")
        (args.output / f"{dataset}_clips.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False)+"\n" for row in rows))
        print(dataset, json.dumps(meta), flush=True)
        del model


if __name__ == "__main__":
    main()
