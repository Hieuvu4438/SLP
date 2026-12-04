"""A robust, late-stage loss in benchmark-aligned joint coordinates."""

from torch import Tensor


def endpoint_jpe(predicted, reference, path_progress: Tensor) -> Tensor:
    """Average root-aligned body and wrist-aligned hand errors in centimetres."""
    errors = []
    for endpoint, fit in zip(predicted, reference, strict=True):
        dist2 = (endpoint - fit).square().sum(-1)
        # Radial pseudo-Huber with a 2 cm transition, finite at zero error.
        penalized = 2 * ((1 + dist2 / 4).sqrt() - 1)
        errors.append(penalized.flatten(1).mean(1))
    return ((errors[0] + errors[1]) * path_progress.square()).mean()
