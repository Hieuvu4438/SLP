"""Compare training on interpolated and generated halfway states at a fixed 3+2 NFE."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from configs.experiments.morae_slp.audit_segmental_caption_pairs import signer_map
from configs.experiments.morae_slp.pilot_articulator_clock import paired_intervals
from configs.experiments.morae_slp.pilot_receiver_slot_flow import (
    HINT,
    SIGMA,
    generate,
    group_error,
    native_motion,
    pose_chart,
    score,
)
from configs.experiments.morae_slp.pilot_rwth_timeline_flow import dynamics_of, gloss_error, joint_data
from configs.experiments.morae_slp.pilot_segmental_grounding import articulated_representation, normalize, partition
from configs.experiments.morae_slp.probe_articulated_donors import standard_pose
from methods.morae_slp.receiver_slot_flow import (
    PROXIMAL,
    ReceiverSlotFlow,
    apply,
    bounds_from_logits,
    relative,
    slot_hint,
    write_chart,
)
from methods.morae_slp.retrieval import normalise
from methods.morae_slp.rollout_hand import aligned_hand_mse, match_phase, midpoint, reference_score
from methods.morae_slp.segmental_grounding import LocalGlossEvidence, gloss_loss
from slp.config import load_yaml
from slp.data.sign_smplx import load_sign_smplx_split
from slp.fingertip_fk import SigningEndpointLoss


@dataclass(frozen=True)
class Arm:
    name: str
    halfway: str
    repeat: bool = False
    lexical: bool = True


def repeat_partners(names, rows, signers):
    records = {r["name"]: r for r in rows}
    group = defaultdict(list)
    for i, name in enumerate(names):
        row = records[name]
        key = normalise(row["text"]), row["gloss"]
        group[key].append(i)
    rng = np.random.default_rng(699)
    other = np.arange(len(names))
    for block in group.values():
        for i in block:
            eligible = [j for j in block if signers[names[i]] != signers[names[j]]]
            if eligible:
                other[i] = rng.choice(eligible)
    return other


class GeometryAndGloss:
    def __init__(self, teacher, vocabulary, stats, device, frames):
        cache = torch.load(teacher, weights_only=True, map_location=device)
        self.offset = cache["offset"]
        self.stats = stats
        self.frames = frames
        self.lexical = LocalGlossEvidence(len(self.offset[0]), vocabulary).to(device)
        self.lexical.load_state_dict(cache["model"])
        self.lexical.eval().requires_grad_(False)
        self.tip_rig = SigningEndpointLoss(None).to(device)
        self.hand_rig = SigningEndpointLoss(None, full_hands=True).to(device)

    @torch.no_grad()
    def prepare(self, target, boundaries, partners, include_repeat):
        same = []
        second = []
        for i in torch.arange(len(target), device=target.device).split(24):
            same.append((100 * self.hand_rig.hands(target[i][:, self.frames])).half())
            if include_repeat:
                j = partners[i]
                retimed = match_phase(target[j], boundaries[i], boundaries[j], self.frames)
                second.append((100 * self.hand_rig.hands(retimed)).half())
        return torch.cat(same), torch.cat(second) if second else None

    def errors(self, source, pose, words, boundaries, target, alternate, lexical=True):
        decoded = write_chart(source, pose, self.stats)
        points = 100 * self.hand_rig.hands(decoded[:, self.frames])
        observed = (aligned_hand_mse(points, target.float()) + .01).sqrt().mean((1, 2))
        paired = None if alternate is None else (aligned_hand_mse(points, alternate.float()) + .01).sqrt().mean((1, 2))
        geo = reference_score(observed, paired, .20)
        if not lexical:
            return geo, geo.new_zeros(())
        rep = normalize(articulated_representation(decoded, self.tip_rig), self.offset)
        lex = gloss_loss(self.lexical(rep, words), words, boundaries)
        return geo, lex


def fit(args, arm, batch, atlas, target_hand, alt_hand, supervise):
    device = atlas.device
    torch.manual_seed(args.seed)
    rng = torch.Generator(device=device).manual_seed(args.seed + 57)
    field = ReceiverSlotFlow(args.vocabulary).to(device)
    opt = torch.optim.AdamW(field.parameters(), lr=3e-4, weight_decay=.015, fused=device.type == "cuda")
    source = pose_chart(batch["coarse"], supervise.stats)
    truth = pose_chart(batch["target"], supervise.stats)
    target_step = relative(truth[:, 1:], truth[:, :-1])
    target_delta = relative(truth, source)
    totals = torch.zeros(5, device=device)
    for step in range(args.updates):
        ids = torch.randint(len(source), (args.batch,), device=device, generator=rng)
        q = source[ids]
        labels = batch["words"][ids]
        dropped = (torch.rand(labels.shape, device=device, generator=rng) < .12) & (labels != 0)
        words = torch.where(dropped, 1, labels)
        donors = batch["donors"][ids] * ~dropped
        uniform = bounds_from_logits(torch.zeros_like(words, dtype=torch.float32), words != 0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            motion, _ = field.place(batch["coarse"][ids][..., PROXIMAL].float(), words)
        hint, support = slot_hint(q, atlas[donors].float(), uniform, donors > 0)
        hint = HINT * hint
        initial = hint + SIGMA * support[..., None, None] * torch.randn(
            hint.shape, device=device, generator=rng)
        t0 = initial.new_zeros(len(initial))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            first = field.endpoint_prediction(q, initial, hint, support, motion, t0)
        target = target_delta[ids] * (support[..., None, None] > 0)
        state = midpoint(initial, first, target, arm.halfway)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            second = field.endpoint_prediction(q, state, hint, support, motion, t0 + .5)
        first_pose, last_pose = apply(q, first), apply(q, second)
        early = group_error(relative(truth[ids], first_pose).square())
        late = group_error(relative(truth[ids], last_pose).square())
        velocity = group_error((relative(last_pose[:, 1:], last_pose[:, :-1]) - target_step[ids]).square())
        geo, lex = supervise.errors(batch["coarse"][ids].float(), last_pose, labels, batch["bounds"][ids],
                                    target_hand[ids], alt_hand[ids] if arm.repeat else None, arm.lexical)
        loss = .4 * early + .6 * late + .5 * velocity + args.pa_weight * geo + args.lexical_weight * lex
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        totals += torch.stack((early.detach(), late.detach(), velocity.detach(), geo.detach(), lex.detach()))
        if (step + 1) % 200 == 0 or step + 1 == args.updates:
            print(arm.name, step + 1, [round(v, 5) for v in (totals / (step + 1)).tolist()], flush=True)
    return field.eval()


def read_fit(args, cfg, train, val, device, bank):
    fit_ids, _ = partition(bank["names"], train.inputs, val.inputs)
    names = [bank["names"][i] for i in fit_ids]
    pair = repeat_partners(names, train.inputs, signer_map(args.data, cfg, "train"))
    inputs = {k: bank[k][fit_ids].to(device) for k in ("words", "donors", "coarse", "target", "bounds")}
    return inputs, torch.from_numpy(pair).to(device)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, choices=("phoenix", "csl"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--readers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=700)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--clips", type=int, default=160)
    p.add_argument("--seed", type=int, default=1627)
    p.add_argument("--pa-weight", type=float, default=.16)
    p.add_argument("--lexical-weight", type=float, default=.08)
    p.add_argument("--arms", nargs="+", help="Select a subset of the corpus's available controls")
    return p.parse_args()


def main():
    args = options()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(f"configs/data/{args.data}_smplx.yaml")
    train = load_sign_smplx_split(cfg, "train")
    val = load_sign_smplx_split(cfg, "val")
    bank, dev, library = (torch.load(args.cache / f"{k}.pt", weights_only=True, mmap=True)
                          for k in ("fit", "dev", "atlas"))
    fit_data, partners = read_fit(args, cfg, train, val, device, bank)
    active = int((partners != torch.arange(len(partners), device=device)).sum())
    stats = tuple(torch.as_tensor(a, device=device) for a in standard_pose())
    atlas = pose_chart(library["poses"].to(device), stats).half()
    args.vocabulary = max(library["vocab"].values()) + 1
    samples = torch.linspace(1, fit_data["coarse"].shape[1] - 2, 16, device=device).round().long()
    supervise = GeometryAndGloss(args.teacher, args.vocabulary, stats, device, samples)
    cases = [Arm("interpolation", "interpolation"), Arm("detached", "detached"), Arm("rollout", "rollout")]
    if args.data == "csl":
        cases += [Arm("interpolation_repeat", "interpolation", True), Arm("rollout_repeat", "rollout", True)]
    cases.append(Arm("rollout_geometry", "rollout", lexical=False))
    if args.arms:
        unknown = set(args.arms) - {arm.name for arm in cases}
        if unknown:
            raise ValueError(f"Unavailable arms on {args.data}: {sorted(unknown)}")
        cases = [arm for arm in cases if arm.name in args.arms]
    references, alternate = supervise.prepare(fit_data["target"], fit_data["bounds"], partners,
                                               any(arm.repeat for arm in cases))
    args.output.mkdir(parents=True, exist_ok=True)
    record = {"data": args.data, "seed": args.seed, "fit": len(partners), "independent_repeat": active,
              "clocks": "uniform predicted gloss order", "updates": args.updates, "batch": args.batch,
              "receiver_nfe": 3, "hand_nfe": 2, "joint_count": 21, "pa_samples": samples.tolist(),
              "pa_weight": args.pa_weight, "lexical_weight": args.lexical_weight, "arms": {}}
    print({k: v for k, v in record.items() if k != "arms"}, flush=True)
    fields = {}
    for arm in cases:
        fields[arm.name] = fit(args, arm, fit_data, atlas, references, alternate, supervise)
        torch.save(fields[arm.name].state_dict(), args.output / f"{arm.name}.pt")
    del fit_data
    coarse = dev["coarse"]
    expected = [r["name"] for r in val.inputs]
    if coarse["predicted"]["names"] != expected:
        raise ValueError("Different alignment and validation manifests")
    idx = np.sort(np.random.default_rng(6546).choice(len(expected), min(len(expected), args.clips), replace=False))
    rows = [val.inputs[i] for i in idx]
    gt = joint_data([val.targets[i] for i in idx])
    speed = dynamics_of(gt)
    meta = json.loads((args.cache / "data.json").read_text())
    with np.load(meta["coarse_dev"], allow_pickle=False) as file:
        raw = [file[x if x in file else x.replace("/", "__")] for x in (expected[i] for i in idx)]
    reader_fit, reader_dev = {"rows": train.inputs}, {"rows": rows}
    target = torch.from_numpy(idx)
    past = score(args, "base_coarse", rows, raw, gt, speed, None, args.output, record)
    record["arms"]["base_coarse"]["ctc_wer"] = gloss_error(device, raw, reader_fit, reader_dev, args.readers)
    scores = {}
    for key, field in fields.items():
        deformed = native_motion(raw, generate(field, coarse, target, atlas, stats, fixed=True, raw=False), stats)
        scores[key] = score(args, key, rows, deformed, gt, speed, past, args.output, record)
        record["arms"][key]["ctc_wer"] = gloss_error(device, deformed, reader_fit, reader_dev, args.readers)
        print(key, "CTC", record["arms"][key]["ctc_wer"], flush=True)
    pairs = (("rollout", "interpolation"), ("detached", "interpolation"), ("rollout", "detached"),
             ("rollout", "rollout_geometry"), ("rollout_repeat", "interpolation_repeat"),
             ("rollout_repeat", "rollout"), ("interpolation_repeat", "interpolation"))
    record["comparisons"] = {f"{a}_minus_{b}": paired_intervals(scores[a] - scores[b], rows)
                             for a, b in pairs if a in scores and b in scores}
    if "rollout_repeat" in scores:
        diff = (scores["rollout_repeat"] - scores["interpolation_repeat"]
                - (scores["rollout"] - scores["interpolation"]))
        record["interaction"] = paired_intervals(diff, rows)
    record["columns"] = list(record["arms"]["base_coarse"]["scores"])
    (args.output / "scores.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
