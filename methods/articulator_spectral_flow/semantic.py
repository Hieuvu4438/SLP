"""Frozen pose features from a sign-language back-translator."""

from pathlib import Path

import torch
from torch import nn

from slp.pose_encoder import PoseEncoder


class SemanticFeatureLoss(nn.Module):
    """Match reference features using the training-only pose tower of a back-translator."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()

    @classmethod
    def load(cls, path):
        state = torch.load(Path(path), weights_only=True, map_location="cpu", mmap=True)
        prefix = "penc."
        weights = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        if not weights:
            raise ValueError("semantic teacher checkpoint has no penc.* pose encoder")
        width = weights["pos"].shape[-1]
        depth = len({key.split(".")[2] for key in weights if key.startswith("enc.layers.")})
        # Loading the auxiliary tower must not advance the control run's RNG.
        with torch.random.fork_rng(devices=[]):
            encoder = PoseEncoder(weights["proj.weight"].shape[0], d=width, layers=depth,
                                  max_len=weights["pos"].shape[1])
        encoder.load_state_dict(weights)
        return cls(encoder)

    def forward(self, predicted, target, mask, flow_time, conditioned):
        """Use equal clip weighting and emphasize earlier points of the flow."""
        predicted = predicted.masked_fill(~mask[..., None], 0)
        target = target.masked_fill(~mask[..., None], 0)
        # Always include the convolutional right context for the longest clip.
        predicted = torch.nn.functional.pad(predicted, (0, 0, 0, 4))
        target = torch.nn.functional.pad(target, (0, 0, 0, 4))
        mask = torch.nn.functional.pad(mask, (0, 4), value=False)
        with torch.no_grad():
            ref, valid = self.encoder(target, mask)
        value, _ = self.encoder(predicted, mask)
        error = 1 - torch.nn.functional.cosine_similarity(value.float(), ref.float(), dim=-1)
        per_clip = (error * valid).sum(1) / valid.sum(1).clamp_min(1)
        weights = conditioned.float() * (1 - flow_time.float())
        return (per_clip * weights).sum() / conditioned.sum().clamp_min(1)
