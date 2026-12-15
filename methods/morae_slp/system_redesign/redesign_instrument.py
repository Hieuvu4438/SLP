"""Fit and audit the train-only instruments used by the assignment pilot."""
from __future__ import annotations

from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .assignment import (
    ConvMatcher,
    WindowMatcher,
    assignment_scores,
    broadcast_partitions,
    disjoint_captions,
    inverse_temperature,
    matched_pairs,
    nuisance_features,
    oriented_bce,
    pair_logits,
)
from ..core.data import valid_frames, with_velocity
from ..core.flow import training_pair
from ..core.stages import atomic_save
from ..core.training import precision_context

BINS = (.2, .35, .5, .65, .8)


def rngs(seed, device):
    torch.manual_seed(seed)
    return np.random.default_rng(seed), torch.Generator(device=device).manual_seed(seed)


def pair_batch(clips, pairs, device, motion=None, *, velocity=False):
    x, lengths, tokens, text_mask = clips.batch(pairs.reshape(-1), device, motion)
    if velocity:
        x = with_velocity(x, lengths)
    return x, lengths, tokens, text_mask


def at_time(x, lengths, times, rng):
    noise = torch.randn(x.shape, device=x.device, generator=rng)
    state, _ = training_pair(x, noise, times)
    return state * valid_frames(lengths, x.size(1))[..., None]


def schedule_times(n, device, rng):
    bins = torch.tensor(BINS, device=device)
    return bins[torch.randint(len(bins), (n,), device=device, generator=rng)].repeat_interleave(2)


def check_pairs(pairs, label):
    if len(pairs) < 4:
        raise ValueError(f"Only {len(pairs)} authentic pairs for {label}")
    return pairs


def fit_matcher(model, clips, make_pairs, updates, lr, device, precision, seed, *,
                motion=None, velocity=False, regime="hard_clean", targets=None, log=None):
    if regime not in ("hard_clean", "hard_noisy", "soft_noisy", "shuffled_noisy"):
        raise ValueError(f"Unknown matching regime {regime}")
    rng, gen = rngs(seed, device)
    shuffle_rng = np.random.default_rng(seed + 1234)
    started = monotonic()
    model.train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    pairs = None
    for step in range(updates):
        if step % 80 == 0:
            pairs = check_pairs(make_pairs(seed + step), regime)
        selected = rng.choice(len(pairs), size=min(len(pairs), 12), replace=False)
        x, lengths, tokens, mask = pair_batch(clips, pairs[selected], device, motion,
                                              velocity=velocity)
        if regime == "hard_clean":
            time = torch.ones(len(x), device=device)
        else:
            time = schedule_times(len(selected), device, gen)
            x = at_time(x, lengths, time, gen)
        swaps = torch.rand(len(selected), device=device, generator=gen) < .5
        with precision_context(device, precision):
            z = pair_logits(model, x, lengths, tokens, mask, time).float()
            hard = oriented_bce(z, torch.ones_like(z), swaps)
            loss = hard
            if regime in ("soft_noisy", "shuffled_noisy"):
                p = targets[selected].to(device)
                if regime == "shuffled_noisy":
                    p = p[shuffle_rng.permutation(len(p))]
                    flip = shuffle_rng.integers(2, size=len(p)).astype(bool)
                    p = torch.where(torch.as_tensor(flip, device=device), 1 - p, p)
                loss = oriented_bce(z, p, swaps) + .20 * hard
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if log is not None and (step == 0 or (step + 1) % 100 == 0 or step + 1 == updates):
            log(step + 1, updates, float(loss.detach()), monotonic() - started)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def read_logits(model, clips, pairs, device, *, motion=None, velocity=False, time=1.,
                seed=0, draws=1):
    gen = torch.Generator(device=device).manual_seed(seed)
    output = []
    for start in range(0, len(pairs), 12):
        x, lengths, tokens, mask = pair_batch(clips, pairs[start:start + 12], device, motion,
                                              velocity=velocity)
        t = torch.full((len(x),), time, device=device)
        output.append(torch.stack([
            pair_logits(model, x if time == 1. else at_time(x, lengths, t, gen),
                        lengths, tokens, mask, t).cpu() for _ in range(draws)
        ]))
    return torch.cat(output, dim=1)


def fit_nuisance(clips, pairs):
    x = torch.from_numpy(nuisance_features(clips, pairs)).float()
    scale = x.square().mean(0).sqrt().clamp_min(1e-4)
    weight = torch.zeros(x.shape[1], requires_grad=True)
    features = x / scale
    opt = torch.optim.LBFGS([weight], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = F.softplus(-(features @ weight)).mean() + .01 * weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return weight.detach() / scale


def nuisance_logits(weight, clips, pairs):
    return torch.from_numpy(nuisance_features(clips, pairs)).float() @ weight


def audit(model, train, cal_pairs, dev, dev_pairs, device, *, velocity=False, motion=None,
          dev_motion=None):
    cal = read_logits(model, train, cal_pairs, device, motion=motion, velocity=velocity)
    test = read_logits(model, dev, dev_pairs, device, motion=dev_motion, velocity=velocity)
    scale = inverse_temperature(cal)
    return {"calibration": assignment_scores(cal, scale), "dev": assignment_scores(test, scale)}, scale


def gate(score, nuisance):
    return (nuisance["logloss"] - score["logloss"] >= .03
            and score["accuracy"] - nuisance["accuracy"] >= .05)


def fit_instrument(train, dev, device, precision, seed, updates, out, progress):
    folds = broadcast_partitions(train, seed)
    main = np.sort(np.concatenate(folds[:3]))
    reference = disjoint_captions(train, folds[3], np.concatenate((main, folds[4])))
    cal = disjoint_captions(train, folds[4], np.concatenate(folds[:4]))
    # The official dev split shares broadcasts with train. Reserve a train-broadcast
    # partition before fitting anything and confirm on its official dev clips.
    used_groups = np.unique(train.groups[np.concatenate(folds[:5])])
    eligibility = np.flatnonzero(~np.isin(dev.sentences, train.sentences)
                                 & ~np.isin(dev.groups, used_groups))
    pair_sets = {
        "dev": check_pairs(matched_pairs(dev, eligibility, seed + 10), "dev"),
        "dev_exact": check_pairs(matched_pairs(dev, eligibility, seed + 11, exact=True),
                                 "exact-length dev"),
        "cal": check_pairs(matched_pairs(train, cal, seed + 12), "calibration"),
        "cal_exact": check_pairs(matched_pairs(train, cal, seed + 13, exact=True),
                                 "exact-length calibration"),
    }
    text_dim = train.tokens[0].shape[-1]
    teachers, temperatures, oof, oof_exact = [], [], [], []
    audit_rows = {"folds": []}
    for fold, held in enumerate(folds[:3]):
        stage = f"p0_teacher_{fold}"
        progress(stage)
        fit = disjoint_captions(train, np.setdiff1d(main, held), np.concatenate((held, folds[4])))
        model_seed = seed + 100 + fold
        torch.manual_seed(model_seed)
        teacher = WindowMatcher(2 * train.poses[0].size(1), text_dim).to(device)
        fit_matcher(teacher, train, lambda s: matched_pairs(train, fit, s),
                    updates, 3e-4, device, precision, model_seed, velocity=True,
                    log=lambda *args: progress(stage, *args))
        stats, scale = audit(teacher, train, pair_sets["cal"], dev, pair_sets["dev"], device,
                             velocity=True)
        soft_rows = []
        for exact, storage in ((False, oof), (True, oof_exact)):
            pairs = check_pairs(matched_pairs(train, held, seed + 450 + fold + int(exact) * 3,
                                              exact=exact), f"teacher fold {fold}")
            logits = read_logits(teacher, train, pairs, device, velocity=True).squeeze(0)
            storage.append((pairs, (scale * logits).sigmoid()))
            soft_rows.append(len(pairs))
        teachers.append(teacher)
        temperatures.append(scale)
        audit_rows["folds"].append({**stats, "fit_clips": len(fit), "held_clips": len(held),
                                    "soft_pairs": soft_rows[0], "exact_pairs": soft_rows[1]})
        print(f"Clean teacher fold {fold}: {stats['dev']}", flush=True)

    progress("p0_independent")
    torch.manual_seed(seed + 110)
    independent = ConvMatcher(train.poses[0].size(1) * 2, text_dim).to(device)
    fit_matcher(independent, train, lambda s: matched_pairs(train, reference, s), updates,
                3e-4, device, precision, seed + 110, velocity=True,
                log=lambda *args: progress("p0_independent", *args))
    stats, independent_scale = audit(independent, train, pair_sets["cal"], dev,
                                     pair_sets["dev"], device, velocity=True)
    audit_rows["independent"] = stats
    nuisance = fit_nuisance(train, np.concatenate([x[0] for x in oof]))
    for subset, clips in (("cal", train), ("dev", dev)):
        pair = pair_sets[subset]
        logits = torch.stack([read_logits(t, clips, pair, device, velocity=True)
                              * temperature for t, temperature in zip(teachers, temperatures,
                                                                       strict=True)]).mean(0)
        audit_rows[f"ensemble_{subset}"] = assignment_scores(logits)
        audit_rows[f"nuisance_{subset}"] = assignment_scores(nuisance_logits(nuisance, clips, pair))
    audit_rows["pass"] = (
        gate(audit_rows["ensemble_cal"], audit_rows["nuisance_cal"])
        and gate(stats["calibration"], audit_rows["nuisance_cal"])
    )
    audit_rows["dev_confirmation"] = (
        gate(audit_rows["ensemble_dev"], audit_rows["nuisance_dev"])
        and gate(stats["dev"], audit_rows["nuisance_dev"])
    )
    exact_audit = {}
    for subset, clips in (("cal_exact", train), ("dev_exact", dev)):
        pairs = pair_sets[subset]
        logits = read_logits(independent, clips, pairs, device, velocity=True)
        exact_audit[subset] = {"independent": assignment_scores(logits, independent_scale),
                               "nuisance": assignment_scores(nuisance_logits(nuisance, clips, pairs))}
    audit_rows["exact_length"] = exact_audit
    atomic_save({"teachers": [t.state_dict() for t in teachers], "temperatures": temperatures,
                 "independent": independent.state_dict(), "independent_scale": independent_scale,
                 "folds": [fold.tolist() for fold in folds]}, out / "instrument.pt")
    np.savez_compressed(
        out / "pairs.npz",
        **{kind: (dev if kind.startswith("dev") else train).names[pair]
           for kind, pair in pair_sets.items()},
        **{f"oof_{kind}_{fold}": train.names[pair]
           for kind, sets in (("standard", oof), ("exact", oof_exact))
           for fold, (pair, _) in enumerate(sets)},
        **{f"oof_{kind}_{fold}_posterior": p.numpy()
           for kind, sets in (("standard", oof), ("exact", oof_exact))
           for fold, (_, p) in enumerate(sets)},
    )
    audit_rows.update(pair_counts={k: len(v) for k, v in pair_sets.items()},
                      main_fit=len(main), independent_fit=len(reference), dev_eligible=len(eligibility),
                      reserved_train_clips=len(folds[5]),
                      train_clips=len(train.names), dev_clips=len(dev.names))
    print(f"Clean instrument gate: {audit_rows['pass']}; {stats=}", flush=True)
    return {
        "audit": audit_rows, "main": main, "reference": reference, "pairs": pair_sets,
        "teachers": teachers, "scales": temperatures, "oof": oof, "exact": oof_exact,
        "independent": independent, "independent_scale": independent_scale, "nuisance": nuisance,
    }


def signed_gradient(model, state, valid, text, text_mask, time, scale):
    """The per-state (1-t)/t grad(f(correct)-f(other)) on the generator's coordinates."""
    with torch.enable_grad(), torch.autocast(state.device.type, enabled=False):
        z = state.detach().float().requires_grad_(True)
        lengths = valid.sum(1)
        logit = pair_logits(model, z, lengths, text.float(), text_mask, time.float())
        gradient, = torch.autograd.grad(logit.sum() * scale, z)
    factor = ((1 - time) / time)[:, None, None]
    return (gradient.detach() * factor) * valid[..., None]


def vector_rms(vector, valid):
    denominator = valid.sum(1) * vector.size(-1)
    return (vector.square().sum((1, 2)) / denominator).sqrt()


def clip_target(vector, valid, cap):
    scale = (cap / vector_rms(vector, valid).clamp_min(1e-8)).clamp(max=1.)
    return vector * scale[:, None, None]
