"""Fine-tune equal-budget native V3 flows and test text-only lexical timing plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.prepare_rwth_timeline import load_v3
from configs.experiments.morae_slp.probe_lexical_alignment import LocalGloss
from configs.experiments.morae_slp.probe_shared_clock import FRAMES, sample
from methods.morae_slp.data import valid_frames
from methods.morae_slp.flow import integrate, sample_time, target_weight, to_velocity, training_pair
from methods.morae_slp.gloss import GlossVocab, greedy, word_error_rate
from methods.morae_slp.layers import masked_mean
from methods.morae_slp.training import precision_context
from slp.data.sign_smplx import load_sign_smplx_split
from slp.evaluation.metrics import dtw_cost, lowpass_kinematics, pairwise_part_cost
from slp.evaluation.smplx_fk import UPPER_BODY_IDX, default_fk


class FrameHints(nn.Module):
    def __init__(self, n_gloss, width):
        super().__init__()
        self.embedding = nn.Embedding(n_gloss, 96, padding_idx=0)
        self.temporal = nn.Conv1d(96, 96, kernel_size=3, padding=1, bias=False)
        self.project = nn.Linear(96, width, bias=False)
        nn.init.normal_(self.embedding.weight, std=.10)
        nn.init.zeros_(self.embedding.weight[0])
        nn.init.zeros_(self.project.weight)

    def forward(self, paths, lengths, valid):
        if paths.ndim == 2:
            paths = paths[:, None, :]
        phase = (torch.arange(valid.shape[1], device=lengths.device) + .5) * FRAMES
        indices = (phase[None] / lengths[:, None]).long().clamp_max(FRAMES - 1)
        h = self.embedding(paths.long()).mean(1)
        h = h.gather(1, indices[..., None].expand(-1, -1, h.shape[-1]))
        h = h * valid[..., None]
        h = h + self.temporal(h.transpose(1, 2)).transpose(1, 2)
        return self.project(h) * valid[..., None]


def compatible(data, planned):
    return (planned["ids"] == [r["name"] for r in data["rows"]]
            and planned["vocab"] == data["vocab"])


def tensor_data(cache, dev):
    a = torch.load(cache / "train.pt", map_location="cpu", weights_only=True)
    b = torch.load(cache / "val.pt", map_location="cpu", weights_only=True)
    for data in (a, b):
        for key in ("text", "valid", "length", "dense"):
            data[key] = data[key].to(dev)
    return a, b


def training_paths(data, plans, ids, drop, rng):
    teacher = data["dense"][ids]
    posterior = plans["greedy"][ids]
    n = len(drop)
    gold = (torch.rand(n, device=drop.device, generator=rng) < .70) & (teacher >= 0).all(-1)
    real = torch.where(gold[:, None], teacher, posterior)
    soft = torch.rand(n, device=drop.device, generator=rng) < .25
    alt = torch.where((soft & gold)[:, None], posterior, real)
    enabled = (torch.rand(n, device=drop.device, generator=rng) > .20) & ~drop
    return torch.stack((real, alt), dim=1) * enabled[:, None, None]


def fit(model, data, plans, hints, steps, batch):
    dit = model.gen.dit.train().requires_grad_(True)
    params = list(dit.parameters())
    if hints is not None:
        params.extend(hints.parameters())
    opt = torch.optim.AdamW(params, lr=4e-5, betas=(.9, .99), weight_decay=1e-5,
                            fused=model.device.type == "cuda")
    torch.manual_seed(4327)
    motion_rng = torch.Generator(device=model.device).manual_seed(495)
    plan_rng = torch.Generator(device=model.device).manual_seed(2609)
    chooser = np.random.default_rng(8272)
    count = len(data["latents"])
    sorted_indices = np.argsort([len(q) for q in data["latents"]])
    buckets = np.array_split(sorted_indices, max(1, count // 320))
    for k in range(steps):
        pool = buckets[chooser.integers(len(buckets))]
        ids = chooser.choice(pool, size=batch, replace=False)
        length = torch.tensor([len(data["latents"][i]) for i in ids], device=model.device)
        target = pad_sequence([data["latents"][i] for i in ids], batch_first=True).to(model.device)
        target = target.float()
        valid = valid_frames(length, target.shape[1])
        keep = model._drop_tokens(data["valid"][ids])
        drop = torch.rand(len(ids), device=model.device, generator=motion_rng)
        drop = drop < model.flow_cfg["cond_drop"]
        tick = sample_time(len(ids), model.flow_cfg["time_sampling"], model.device, motion_rng)
        noise = torch.randn(target.shape, device=model.device, generator=motion_rng)
        state, velocity = training_pair(target, noise, tick)
        lang = torch.zeros(len(ids), device=model.device, dtype=torch.long)
        with precision_context(model.device, model.precision):
            condition = dit.condition(data["text"][ids].float(), keep, lang, drop)
            if hints is not None:
                p = training_paths(data, plans, ids, drop, plan_rng)
                condition["frame_hints"] = hints(p, length, valid)
            out = dit(state, tick, valid, condition).float()
        if model.prediction == "velocity":
            error = (out - velocity).square()
        else:
            w = target_weight(tick, model.flow_cfg.get("target_weighting", "uniform"))
            error = (out - target).square() * w[:, None, None]
        loss = masked_mean(error, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        if (k + 1) % 250 == 0 or k + 1 == steps:
            print("fit", k + 1, round(float(loss.detach()), 5), flush=True)
    model.gen.dit.eval()


@torch.inference_mode()
def generate(model, data, hints, plans, nfe, batch, temperature, hint_scale=1.):
    dit, result = model.gen.dit, []
    for start in range(0, len(data["rows"]), batch):
        sl = slice(start, start + batch)
        lengths = data["length"][sl]
        expected = lengths.tolist()
        valid = valid_frames(lengths, max(expected))
        lang = torch.zeros(len(lengths), device=model.device, dtype=torch.long)
        keys = [f"0/{r['name']}" for r in data["rows"][sl]]
        state = model._noise(keys, expected) * temperature
        with precision_context(model.device, model.precision):
            condition = dit.condition(data["text"][sl].float(), data["valid"][sl], lang,
                                      torch.zeros_like(lang, dtype=torch.bool))
            if hints is not None and plans is not None:
                condition["frame_hints"] = hints(plans[sl], lengths, valid) * hint_scale
            def field(x, t):
                out = dit(x, t, valid, condition).float()
                return to_velocity(out, x, t, model.prediction)

            z = integrate(field, state, nfe, "euler", valid)
        decoded = model.space.decode_flow(z.float(), lengths).cpu().numpy()
        result.extend(p[:n].copy() for p, n in zip(decoded, expected, strict=True))
    return result


@torch.no_grad()
def gloss_error(device, pose, train, dev, reader_dir):
    vocab = GlossVocab.from_items(train["rows"])
    x = np.stack([sample(p, np.linspace(0, len(p) - 1, FRAMES)) for p in pose], dtype=np.float32)
    x = torch.from_numpy(x).to(device)
    labels = [vocab.encode(r["gloss"]).tolist() for r in dev["rows"]]
    results = []
    for fold in (0, 1):
        net = LocalGloss(x.shape[-1], len(vocab)).to(device).eval()
        weights = torch.load(reader_dir / f"full_fold{fold}.pt", map_location=device, weights_only=True)
        net.load_state_dict(weights)
        predicted = [w for block in x.split(64)
                     for w in greedy(net(block), torch.full((len(block),), FRAMES))]
        results.append(word_error_rate(predicted, labels))
    return results


def joint_data(poses):
    fk = default_fk()
    return [tuple(t.cpu() for t in fk(p)) for p in poses]


def dynamics_of(points):
    out = []
    for joints, left, right in points:
        body = joints[:, UPPER_BODY_IDX] - joints[:, :1]
        hands = torch.cat((left - left[:, :1], right - right[:, :1]), dim=1)
        out.append([*lowpass_kinematics(body.numpy()), *lowpass_kinematics(hands.numpy())])
    return np.asarray(out).mean(0)


def geometry(predicted, refs):
    # Match the SOKE reference computation, skipping unreported all-joint aggregates.
    # CPU batched SVD is cheaper here and does not compete with the generator for GPU time.
    output = []
    upper = UPPER_BODY_IDX
    for (g, gl, gr), (r, rl, rr) in zip(predicted, refs, strict=True):
        left, right = [dtw_cost(pairwise_part_cost(a, b)) for a, b in ((gl, rl), (gr, rr))]
        hand_pa = [dtw_cost(pairwise_part_cost(a, b, align="procrustes"))[0]
                   for a, b in ((gl, rl), (gr, rr))]
        body = dtw_cost(pairwise_part_cost(g, r, upper))[0]
        body_pa = dtw_cost(pairwise_part_cost(g, r, upper, "procrustes"))[0]
        body_pa_upper = dtw_cost(pairwise_part_cost(g[:, upper], r[:, upper],
                                                  align="procrustes"))[0]
        step = (left[0] / left[1] + right[0] / right[1]) / 2
        output.append([(left[0] + right[0]) / 2, np.mean(hand_pa), body, body_pa,
                       body_pa_upper, step])
    fields = ("hand_jpe", "hand_pa", "body_jpe", "body_pa", "body_pa_upper_aligned",
              "hand_per_step_jpe")
    return dict(zip(fields, np.asarray(output).T, strict=True))


def record(args, model, data, train, refs, arm, hints, plan, results, baseline):
    scale = 4. if arm.startswith("amplified_") else 1.
    pose = generate(model, data, hints, plan, args.nfe, args.eval_batch, args.temperature, scale)
    folder = args.output / arm
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "generation.npz",
                        **{r["name"]: p for r, p in zip(data["rows"], pose, strict=True)})
    lexical = gloss_error(model.device, pose, train, data, args.readers)
    print(arm, "pose CTC before geometry", lexical, flush=True)
    joints = joint_data(pose)
    by_clip = geometry(joints, refs[0])
    speeds = dynamics_of(joints) / refs[1]
    dynamics = dict(zip(("body_speed", "body_accel", "hand_speed", "hand_accel"),
                        speeds.tolist(), strict=True))
    subset = (data["dense"] >= 0).all(-1).cpu().numpy()
    row = {"metrics": {k: float(x.mean()) for k, x in by_clip.items()} | dynamics,
           "aligned_subset": {k: float(x[subset].mean()) for k, x in by_clip.items()},
           "pose_ctc_wer": lexical, "hint_scale": scale}
    errors = np.stack(list(by_clip.values()), axis=1)
    if baseline is not None:
        row["delta_from_anchor"] = paired_intervals(errors - baseline, data["rows"])
    row["columns"] = list(by_clip)
    results["arms"][arm] = row
    np.save(folder / "geometry.npy", errors)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(arm, row["metrics"], row["pose_ctc_wer"], flush=True)
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--plans", type=Path)
    p.add_argument("--additional-plan", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--keep-weights", action="store_true")
    p.add_argument("--variants", nargs="+")
    p.add_argument("--readers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=1250)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval-batch", type=int, default=24)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--nfe", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg, model = load_v3(args.v3, args.output)
    train, val = tensor_data(args.cache, model.device)
    validation = load_sign_smplx_split(cfg, "val")
    if any(data["v3"] != str(args.v3) for data in (train, val)):
        raise ValueError("Caption and latent cache was made from a different V3")
    if [r["name"] for r in val["rows"]] != [r["name"] for r in validation.inputs]:
        raise ValueError("Pose and timeline dev manifests differ")
    joints = joint_data([validation.targets[i] for i in range(len(validation.inputs))])
    refs = joints, dynamics_of(joints)
    results = {"split": "val", "n": len(joints), "updates": args.updates, "batch": args.batch,
               "temperature": args.temperature, "nfe": args.nfe, "arms": {}}
    if args.plans is None:
        anchor = record(args, model, val, train, refs, "v3", None, None, results, None)
        fit(model, train, None, None, args.updates, args.batch)
        record(args, model, val, train, refs, "direct", None, None, results, anchor)
    else:
        a, b = [torch.load(args.plans / f"{s}_plans.pt", weights_only=True, map_location="cpu")
                for s in ("train", "val")]
        if not compatible(train, a) or not compatible(val, b):
            raise ValueError("Cache and plan manifests or vocabularies differ")
        torch.manual_seed(682)
        hints = FrameHints(len(val["vocab"]), model.gen.dit.inp.out_features).to(model.device)
        if args.weights:
            state = torch.load(args.weights, weights_only=True, map_location=model.device)
            model.gen.dit.load_state_dict(state["dit"])
            hints.load_state_dict(state["hints"])
        else:
            fit(model, train, {"greedy": a["greedy"].long().to(model.device)}, hints,
                args.updates, args.batch)
        if args.keep_weights and args.weights is None:
            torch.save({"dit": model.gen.dit.state_dict(), "hints": hints.state_dict()},
                       args.output / "timeline_weights.pt")
        paths = b["sampled"].to(model.device)
        votes = (paths[:, :, None, :] == paths[:, None, :, :]).sum(dim=2).amax(dim=1)
        reliable = (votes >= .75 * paths.shape[1])[:, None]
        shifted = torch.roll(reliable, FRAMES // 3, dims=-1)
        conditions = {"null": None, "greedy": b["greedy"], "posterior_mean": paths,
                      "coherent_0": paths[:, 0], "coherent_1": paths[:, 1],
                      "permuted_mean": torch.roll(paths, len(paths) // 2, dims=0),
                      "reliable_mean": paths * reliable,
                      "shifted_reliability": paths * shifted,
                      "amplified_reliable": paths * reliable,
                      "amplified_shifted": paths * shifted,
                      "oracle": val["dense"].clamp_min(0)}
        if args.additional_plan:
            extra = torch.load(args.additional_plan, map_location="cpu", weights_only=True)
            if not compatible(val, extra):
                raise ValueError("External plan uses a different dev manifest or vocabulary")
            conditions["external"] = extra["paths"]
        if args.variants:
            conditions = {k: conditions[k] for k in args.variants}
        anchor = None
        for arm, path in conditions.items():
            path = None if path is None else path.to(model.device)
            d = record(args, model, val, train, refs, arm, hints, path, results, anchor)
            if arm == "null":
                anchor = d


if __name__ == "__main__":
    main()
