"""Training intervention for text sensitivity with a shared source and duration."""

import torch

from .representation import PART_CHANNELS
from .spectral import SpectralGrid
from slp.temporal_tensors import valid_mask


def duration_matched_pairs(meta, lengths, max_pairs):
    """Select distinct captions within one language and within 15% of duration."""
    captions = [" ".join(row["text"].casefold().split()) for row in meta]
    order = sorted(range(len(meta)), key=lambda i: (meta[i]["src"], lengths[i]))
    pairs = []
    while len(order) > 1:
        i = order.pop(0)
        if not captions[i]:
            continue
        for position, j in enumerate(order):
            if meta[i]["src"] != meta[j]["src"] or lengths[i] < .85 * lengths[j]:
                break
            if captions[j] and captions[i] != captions[j]:
                pairs.append([i, j])
                order.pop(position)
                break
    return sorted(pairs, key=min)[:max_pairs]


def lowpass_delta(predicted, reference, grid):
    _, high = grid.split(predicted - reference)
    error = (predicted - reference - high).masked_fill(~grid.mask[..., None], 0)
    # Arm, wrist and hand groups contribute equally, regardless of channel count.
    losses = [error[..., group].square().sum((1, 2)) / (grid.lengths * len(group))
              for group in PART_CHANNELS[1:7]]
    return .5 * torch.stack(losses, dim=-1).mean()


def caption_response_loss(model, motion_grid, captions, text_mask, target, lengths, fps,
                          noise, meta, config, mode, rotation_path=None):
    pairs = duration_matched_pairs(meta, lengths.tolist(), config.get("caption_response_pairs", 4))
    if not pairs:
        return target.sum() * 0
    ids = torch.tensor(pairs, device=target.device)
    anchors = ids[:, 0]
    indices = ids.flatten()
    common = lengths[ids].min(dim=1).values
    frames = int(common.max())
    pair_lengths = common.repeat_interleave(2)
    pair_fps = fps[indices]
    pair_mask = valid_mask(pair_lengths, frames)
    grid = motion_grid(pair_lengths, frames, pair_fps)
    mask = valid_mask(common, frames)

    # Both members get the same initial draw, with no pose endpoint in the input.
    x = noise[anchors, :frames].repeat_interleave(2, dim=0)
    if rotation_path is not None:
        x = rotation_path.project(x)
    x = x.masked_fill(~pair_mask[..., None], 0)
    time = x.new_zeros(len(indices))
    was_training = model.training
    model.eval()  # A dropout draw is not part of the caption intervention.
    try:
        y = model(x, time, captions[indices], text_mask[indices], pair_lengths, pair_fps, pair_mask, grid)
    finally:
        model.train(was_training)
    if mode == "velocity":
        y = x + y
    targets = SpectralGrid.interpolate(target[indices], lengths[indices], pair_lengths, frames)
    baseline = SpectralGrid(common, frames, fps[anchors], config["cutoff_hz"])
    pred_delta = (y[::2] - y[1::2]).masked_fill(~mask[..., None], 0)
    reference_delta = (targets[::2] - targets[1::2]).masked_fill(~mask[..., None], 0)
    return lowpass_delta(pred_delta, reference_delta, baseline)
