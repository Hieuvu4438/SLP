"""Train/dev audit of text-conditional motion prediction in a common physical descriptor."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.extmath import randomized_svd

from configs.experiments.morae_slp.diagnose_generation import group, normalized
from methods.morae_slp.data import text_input
from methods.morae_slp.text import TextEncoder, masked_pool
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import cluster_bootstrap_ci
from slp.skeleton_fk import SkeletonFK

DATA = ("phoenix_smplx", "csl_smplx", "how2sign_smplx_soke")
CHANNELS = ("body", "placement", "orientation", "shape", "bimanual", "face")
CONTEXTS = {"none": (), "near": (7, 8, 9, 22, 23, 24), "far": (0, 1, 2, 29, 30, 31)}
ANCHORS = tuple(sorted(set(CONTEXTS["near"] + CONTEXTS["far"])))
RANKS = (8, 24, 64)
TEXT_MODEL = "third_party/SOKE/deps/mbart-h2s-csl-phoenix"


def strict_how2sign(cfg, split_name):
    folder = Path(cfg["data"]["root"]) / split_name / "re_aligned"
    with next(folder.glob("*.csv")).open() as handle:
        return {r["SENTENCE_NAME"] for r in csv.DictReader(handle)
                if float(r["END_REALIGNED"])-float(r["START_REALIGNED"]) < 30}


def sample_indices(cfg, train, dev, args):
    source = cfg["data"]["source"]
    train_ids = np.arange(len(train.inputs))
    dev_ids = np.arange(len(dev.inputs))
    if source == "how2sign":
        allowed = strict_how2sign(cfg, "train"), strict_how2sign(cfg, "val")
        train_ids = [i for i in train_ids if train.inputs[i]["name"] in allowed[0]]
        dev_ids = [i for i in dev_ids if dev.inputs[i]["name"] in allowed[1]]
    seen = {normalized(train.inputs[i]["text"]) for i in train_ids}
    rng = np.random.default_rng(args.seed)
    fitted = rng.permutation(train_ids)[:args.train_clips]
    held = [i for i in rng.permutation(dev_ids) if normalized(dev.inputs[i]["text"]) not in seen]
    selected = []
    used = set()
    for i in held:
        text = normalized(dev.inputs[i]["text"])
        if text not in used:
            selected.append(int(i))
            used.add(text)
        if len(selected) >= args.dev_clips:
            break
    return fitted.tolist(), selected


def landmark_channels(fk, x):
    p = fk.from_features(x)
    left, right = p["lhand"], p["rhand"]
    wrists = p["body"][:, 5:7]-p["pelvis"][:, None]
    body = p["body"][:, :5]-p["pelvis"][:, None]
    tips = [h[:, [0, 4, 8, 12, 16, 20]] for h in (left, right)]
    pairs = torch.triu_indices(6, 6, 1, device=x.device)
    shape = torch.cat([(h[:, pairs[0]]-h[:, pairs[1]]).norm(dim=-1) for h in tips], dim=-1)
    orientation = []
    for h in (left, right):
        first = torch.nn.functional.normalize(h[:, 9]-h[:, 0], dim=-1)
        across = h[:, 5]-h[:, 17]
        normal = torch.nn.functional.normalize(torch.linalg.cross(first, across), dim=-1)
        orientation.extend((first, normal))
    bimanual = (tips[0][:, :, None]-tips[1][:, None, :]).norm(dim=-1)
    out = [body.flatten(1), wrists.flatten(1), torch.cat(orientation, -1), shape,
           bimanual.flatten(1), x[:, 120:133]]
    return torch.cat(out, dim=-1), [a.shape[1] for a in out]


@torch.inference_mode()
def extract(fk, text, split, indices, device):
    collected, embeddings, lens, tokens, names, sentences = [], [], [], [], [], []
    for start in range(0, len(indices), 32):
        ids = indices[start:start+32]
        items = [split.inputs[i] for i in ids]
        native = [np.asarray(split.targets[i], dtype=np.float32) for i in ids]
        lens.extend(len(q) for q in native)
        poses = np.stack([q[np.rint(np.linspace(0, len(q)-1, 32)).astype(int)] for q in native])
        value, dims = landmark_channels(fk, torch.from_numpy(poses).to(device).flatten(0, 1))
        collected.append(value.reshape(len(ids), 32, -1).cpu().numpy())
        pairs = [text_input(row) for row in items]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h, mask = text([q[0] for q in pairs], torch.tensor([q[1] for q in pairs], device=device))
        embeddings.append(masked_pool(h.float(), mask).cpu().numpy())
        tokens.extend(mask.sum(1).cpu().tolist())
        names.extend(row["name"] for row in items)
        sentences.extend(normalized(row["text"]) for row in items)
    motion = np.concatenate(collected)
    # DCT over the chosen central 12 frames. Define groups as contiguous descriptor blocks.
    target = np.concatenate([arr.reshape(len(motion), -1) for arr in np.split(
        dct(motion[:, 10:22], axis=1, norm="ortho")[:, :5],
        np.cumsum(dims)[:-1], axis=2)], axis=1)
    return {"target": target, "motion": motion[:, ANCHORS], "widths": dims,
            "embedding": np.concatenate(embeddings), "duration": np.asarray(lens),
            "tokens": np.asarray(tokens), "names": names, "text": sentences}


def split_fit(source, rows, seed):
    clusters = [q if source == "csl" else group(source, n)
                for n, q in zip(rows["names"], rows["text"], strict=True)]
    unique = sorted(set(clusters))
    rng = np.random.default_rng(seed)
    cal = set(rng.permutation(unique)[:max(1, len(unique)//5)])
    keep = np.array([x not in cal for x in clusters])
    return np.where(keep)[0], np.where(~keep)[0], clusters


def normalize_features(train, dev, fit):
    loc = train[fit].mean(0)
    scale = np.maximum(train[fit].std(0), 1e-4)
    return (train-loc)/scale, (dev-loc)/scale


def normalize_target(train, dev, fit, widths):
    avg = train[fit].mean(0)
    std = train[fit].std(0)
    cuts = np.cumsum([0]+[w*5 for w in widths])
    for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        typical = np.median(std[lo:hi])
        std[lo:hi] = np.maximum(std[lo:hi], max(.1*typical, 1e-6))*np.sqrt(widths[i]*5)
    return (train-avg)/std, (dev-avg)/std, cuts


def predictors(train, dev, fit, seed):
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=25000)
    tfidf.fit([train["text"][i] for i in fit])
    train_text = tfidf.transform(train["text"])
    dev_text = tfidf.transform(dev["text"])
    lsa = TruncatedSVD(n_components=192, random_state=seed)
    lsa.fit(train_text[fit])
    lexical = normalize_features(lsa.transform(train_text), lsa.transform(dev_text), fit)
    em = normalize_features(train["embedding"], dev["embedding"], fit)
    _, _, axes = randomized_svd(em[0][fit], n_components=192, random_state=seed)
    semantic = normalize_features(em[0] @ axes.T, em[1] @ axes.T, fit)
    def nuisance(rows):
        length = np.log(rows["duration"])
        tokens = np.log(rows["tokens"])
        return np.column_stack((length, tokens, length**2, tokens**2, length*tokens))
    scale = normalize_features(nuisance(train), nuisance(dev), fit)
    return {"length": scale, "lexical": lexical, "mBART": semantic,
            "combined": [np.hstack((x, y)) for x, y in zip(lexical, semantic, strict=True)]}


def fit_ridge(train, dev, y, fit, cal, device):
    # Identical validations and ridge search for nested predictors.
    a = torch.as_tensor(train, device=device, dtype=torch.float32)
    b = torch.as_tensor(dev, device=device, dtype=torch.float32)
    Y = torch.as_tensor(y, device=device, dtype=torch.float32)
    xf, xc = a[fit], a[cal]
    loc = Y[fit].mean(0)
    gram = xf.T @ xf
    cross = xf.T @ (Y[fit]-loc)
    eye = torch.eye(gram.shape[0], device=device)
    best = None
    for reg in (1., 10., 50., 200., 800., 3200.):
        beta = torch.linalg.solve(gram + reg*eye, cross)
        forecast = xc @ beta + loc
        error = float((forecast-Y[cal]).square().mean())
        if best is None or error < best[0]:
            best = (error, reg, beta, forecast)
    _, reg, beta, forecast = best
    return forecast.cpu().numpy(), (b @ beta + loc).cpu().numpy(), reg


def permute(rows):
    t = np.log(rows["tokens"])
    n = np.log(rows["duration"])
    cost = abs(t[:, None]-t[None, :]) + abs(n[:, None]-n[None, :])
    np.fill_diagonal(cost, np.inf)
    _, idx = linear_sum_assignment(cost)
    return idx, (float(np.median(abs(t-t[idx]))), float(np.median(abs(n-n[idx]))))


def squared(target, pred, cuts):
    e = (target-pred)**2
    return np.stack([e[:, lo:hi].sum(1)
                     for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)], 1)


def gain(baseline, other, groups, subset):
    d = baseline-other
    report = {}
    for i, name in enumerate((*CHANNELS, "overall")):
        a = baseline.mean(1) if name == "overall" else baseline[:, i]
        diff = d.mean(1) if name == "overall" else d[:, i]
        ratio = 100 * diff / a[subset].mean()
        report[name] = list(cluster_bootstrap_ci(ratio[subset], np.asarray(groups)[subset],
                                                  n_boot=4000)[:3])
    return report


def run_corpus(cfg, device, text_encoder, args):
    train, dev = (load_sign_smplx_split(cfg, s) for s in ("train", "val"))
    train_idx, dev_idx = sample_indices(cfg, train, dev, args)
    source = cfg["data"]["source"]
    fk = SkeletonFK(stats=cfg["data"]["stats"]).eval().to(device)
    train_data = extract(fk, text_encoder, train, train_idx, device)
    dev_data = extract(fk, text_encoder, dev, dev_idx, device)
    for label, extracted in (("train", train_data), ("dev", dev_data)):
        cache = {k: v for k, v in extracted.items() if k != "text"}
        np.savez_compressed(args.output/f"{source}_{label}_features.npz", **cache)
    fit, cal, train_groups = split_fit(source, train_data, args.seed)
    labels = [q if source == "csl" else group(source, n)
              for n, q in zip(dev_data["names"], dev_data["text"], strict=True)]
    y, y_dev, cuts = normalize_target(train_data["target"], dev_data["target"], fit,
                                      train_data["widths"])
    features = predictors(train_data, dev_data, fit, args.seed)
    shuffled, gap = permute(dev_data)
    full = np.arange(len(labels))
    by_context = {}
    for condition, frames in CONTEXTS.items():
        if frames:
            known = [ANCHORS.index(x) for x in frames]
            observations = [a["motion"][:, known].reshape(len(a["names"]), -1)
                            for a in (train_data, dev_data)]
            motion = normalize_features(*observations, fit)
        else:
            motion = [np.zeros((len(a["names"]), 0)) for a in (train_data, dev_data)]
        base_x = [np.hstack((t, a)) for t, a in zip(features["length"], motion, strict=True)]
        base_cal, base_dev, base_reg = fit_ridge(*base_x, y, fit, cal, device)
        base_loss = squared(y_dev, base_dev, cuts)
        rows = {"base_ridge": base_reg}
        for key in ("lexical", "mBART", "combined"):
            z = features[key]
            a = np.hstack((base_x[0], z[0]))
            b_true = np.hstack((base_x[1], z[1]))
            b_wrong = np.hstack((base_x[1], z[1][shuffled]))
            pred_cal, pred, reg = fit_ridge(a, np.vstack((b_true, b_wrong)), y, fit, cal, device)
            correct, wrong = np.split(pred, 2)
            loss = squared(y_dev, correct, cuts)
            ctrl = squared(y_dev, wrong, cuts)
            rows[key] = {"ridge": reg, "gain_percent": gain(base_loss, loss, labels, full),
                         "shuffle_gain_percent": gain(base_loss, ctrl, labels, full)}
            if key != "combined":
                continue
            delta_cal = pred_cal-base_cal
            delta = correct-base_dev
            _, _, axes_delta = randomized_svd(delta_cal, n_components=max(RANKS),
                                               random_state=args.seed)
            _, _, axes_pca = randomized_svd(y[cal]-base_cal, n_components=max(RANKS),
                                              random_state=args.seed)
            random, _ = np.linalg.qr(np.random.default_rng(args.seed).normal(
                size=(delta.shape[1], max(RANKS))))
            rows["rank_audit"] = {}
            for name, axes in (("predictive", axes_delta), ("pca", axes_pca),
                               ("random", random.T)):
                for rank in RANKS:
                    u = axes[:rank]
                    kept = (delta @ u.T) @ u
                    kept_loss = squared(y_dev, base_dev+kept, cuts)
                    residual_loss = squared(y_dev, correct-kept, cuts)
                    rows["rank_audit"][f"{name}_{rank}"] = {
                        "retained_gain_percent": gain(base_loss, kept_loss, labels, full),
                        "residual_gain_percent": gain(base_loss, residual_loss, labels, full),
                    }
        by_context[condition] = rows
    return {"dataset": source, "train_fit": len(fit), "train_cal": len(cal), "dev": len(labels),
            "dev_clusters": len(set(labels)), "source_groups_overlap": len(set(train_groups)&set(labels)),
            "contexts": by_context, "shuffle_log_token_and_frame_gap_median": gap,
            "train_ids": train_data["names"], "dev_ids": dev_data["names"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-clips", type=int, default=3200)
    parser.add_argument("--dev-clips", type=int, default=350)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_encoder = TextEncoder("mbart", TEXT_MODEL, 128).to(device).eval()
    meta = {"split": "train+val", "seed": args.seed, "torch": str(torch.__version__),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "window": [10, 22], "progress_frames": 32, "target_dct_modes": 5,
            "context_anchors": CONTEXTS, "fixed_ranks": RANKS, "mBART": TEXT_MODEL}
    (args.output/"plan.json").write_text(json.dumps(meta, indent=2)+"\n")
    for dataset in DATA:
        print(f"Starting {dataset}", flush=True)
        out = run_corpus(load_yaml(Path("configs/data")/f"{dataset}.yaml"),
                         device, text_encoder, args)
        (args.output/f"{out['dataset']}.json").write_text(json.dumps(out, indent=2,
                                                                    allow_nan=False)+"\n")
        for context, row in out["contexts"].items():
            print(dataset, context, row["combined"]["gain_percent"]["overall"],
                  row["rank_audit"]["predictive_24"]["retained_gain_percent"]["overall"],
                  flush=True)


if __name__ == "__main__":
    main()
