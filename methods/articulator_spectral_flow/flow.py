"""Linear conditional transport with optional endpoint and geometry supervision."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from slp.geometry import matrix_to_6d
from slp.temporal_tensors import masked_mean

from .caption_response import caption_response_loss
from .coupling import match_noise
from .endpoint_jpe import endpoint_jpe
from .handshape import handshape_loss
from .representation import PART_CHANNELS, PoseCodec
from .retrieval_context import donor_start
from .spectral import SpectralGrid
from .trajectory import trajectory_alignment


def part_mse(error: Tensor, mask: Tensor) -> Tensor:
    parts = torch.stack([error[..., channels].square().mean(-1) for channels in PART_CHANNELS], dim=-1)
    return masked_mean(parts, mask)


def flow_loss(model, codec: PoseCodec, text: Tensor, text_mask: Tensor, target: Tensor,
              lengths: Tensor, fps: Tensor, mask: Tensor, grid, config: dict, rig=None,
              generator=None, band_scale=None, semantic_teacher=None, rotation_path=None,
              *, caption_data=None, donor_motion=None, source_time=0., source_dropout=0.,
              source_uniform_mix=0.) -> tuple[Tensor, dict]:
    target = target.masked_fill(~mask[..., None], 0)
    physical_target = target
    if band_scale is not None:
        target = grid.scale_detail(target, band_scale.reciprocal())
    ambient_noise = torch.randn(target.shape, device=target.device, generator=generator)
    noise = match_noise(ambient_noise, target, lengths, fps, config["coupling"], config["cutoff_hz"],
                        config["spectral_ot_strength"])
    noise = noise.masked_fill(~mask[..., None], 0)
    u = torch.rand(len(target), device=target.device, generator=generator)
    t = source_time + (1. - source_time) * u if source_time else u
    uniform = torch.rand(len(target), device=target.device, generator=generator)
    dropped = uniform < config["text_dropout"]
    context = model.uncondition(text, dropped)
    fraction = t[:, None, None]
    if source_time:
        if donor_motion is not None and source_dropout:
            donor_motion = donor_motion.masked_fill((uniform < source_dropout)[:, None, None], 0)
        elif donor_motion is not None and source_uniform_mix:
            gain = (uniform / source_uniform_mix).clamp(max=1.).to(donor_motion)
            donor_motion = donor_motion * gain[:, None, None]
        start = donor_start(noise, donor_motion, source_time)
        state = start.lerp(target, u[:, None, None]).masked_fill(~mask[..., None], 0)
    elif rotation_path is None:
        state = noise.lerp(target, fraction)
    else:
        state = rotation_path.advance(noise, target, fraction).masked_fill(~mask[..., None], 0)
    result = model(state, t, context, text_mask, lengths, fps, mask, grid)
    if config["prediction"] == "target":
        endpoint = result
        fit = part_mse(result - target, mask)
    else:
        endpoint = state + (1 - fraction) * result
        fit = part_mse(result - (target - noise), mask)
    if band_scale is not None:
        endpoint = grid.scale_detail(endpoint, band_scale)
    target = physical_target
    losses = {"flow": fit}
    total = fit
    if grid is not None and config["detail_weight"] > 0:
        _, residual = grid.split(endpoint - target)
        losses["detail"] = part_mse(residual, mask)
        total = total + config["detail_weight"] * losses["detail"]
    rotation_weight = config["rotation_weight"]
    trajectory_weight = config.get("trajectory_weight", 0.)
    if rotation_weight or trajectory_weight:
        with torch.autocast(device_type=target.device.type, enabled=False):
            r_pred, r_ref = codec.rotations(endpoint), codec.rotations(target)
            if rotation_weight:
                delta = (r_pred - r_ref).square().sum(dim=(-2, -1))
                losses["rotation"] = masked_mean(delta, mask)
                total = total + rotation_weight * losses["rotation"]
            if trajectory_weight:
                basis = grid if type(grid) is SpectralGrid else SpectralGrid(
                    lengths, target.shape[1], fps, config["cutoff_hz"],
                )
                losses["trajectory"] = trajectory_alignment(
                    matrix_to_6d(r_pred).flatten(-2), matrix_to_6d(r_ref).flatten(-2),
                    basis, t, ~dropped,
                )
                total = total + trajectory_weight * losses["trajectory"]
    fk_weight = config["fk_weight"]
    shape_weight = config.get("handshape_weight", 0.)
    jpe_weight = config.get("endpoint_jpe_weight", 0.)
    if rig is not None and (fk_weight or shape_weight or jpe_weight):
        samples = min(target.shape[1], config["fk_frames"])
        locations = ((2 * torch.arange(samples, device=target.device) + 1) * lengths[:, None]) // (2 * samples)
        clips = torch.arange(len(target), device=target.device)[:, None]
        with torch.autocast(device_type=target.device.type, enabled=False):
            source = codec.decode(endpoint[clips, locations])
            with torch.no_grad():
                reference = codec.decode(target[clips, locations])
            if fk_weight:
                wr, tips = rig.positions(source)
                with torch.no_grad():
                    ref_wr, ref_tips = rig.positions(reference)
                losses["fk"] = (F.smooth_l1_loss(wr, ref_wr, beta=2) +
                                F.smooth_l1_loss(tips, ref_tips, beta=2))
                total = total + fk_weight * losses["fk"]
            if jpe_weight:
                joints = rig.benchmark_landmarks(source)
                with torch.no_grad():
                    ref_joints = rig.benchmark_landmarks(reference)
                losses["endpoint_jpe"] = endpoint_jpe(joints, ref_joints, u)
                total = total + jpe_weight * losses["endpoint_jpe"]
            if shape_weight:
                if jpe_weight:
                    hands, ref_hands = joints[1], ref_joints[1]
                else:
                    hands = rig.hands(source)
                    with torch.no_grad():
                        ref_hands = rig.hands(reference)
                losses["handshape"] = handshape_loss(hands, ref_hands, t)
                total = total + shape_weight * losses["handshape"]
    if semantic_teacher is not None:
        # The tower only sees generated pose, never caption tokens or the flow state.
        with torch.autocast(device_type=target.device.type, enabled=False):
            losses["semantic"] = semantic_teacher(codec.decode(endpoint), codec.decode(target),
                                                   mask, t, ~dropped)
        total = total + config["semantic_weight"] * losses["semantic"]
    if caption_data is not None:
        rows, make_grid = caption_data
        losses["caption_response"] = caption_response_loss(
            model, make_grid, text, text_mask, target, lengths, fps, ambient_noise,
            rows, config, config["prediction"], rotation_path,
        )
        total = total + config["caption_response_weight"] * losses["caption_response"]
    return total, losses


@torch.no_grad()
def integrate(model, state, text, text_mask, lengths, fps, mask, grid, *, steps,
              solver, prediction, guidance, detail_guidance=None, guidance_grid=None,
              rotation_path=None, guidance_steps=None, initial_time=0., time_grid_power=1.):
    if steps < 1 or solver not in {"euler", "midpoint"}:
        raise ValueError("integration requires positive steps and euler or midpoint")
    if rotation_path is not None and (solver != "euler" or prediction != "target"):
        raise ValueError("rotation paths require endpoint prediction with the replanned Euler solver")
    if not 0. <= initial_time < 1.:
        raise ValueError("initial flow time must be in [0, 1)")
    if not math.isfinite(time_grid_power) or time_grid_power <= 0:
        raise ValueError("time_grid_power must be finite and positive")
    if rotation_path is not None and (initial_time or time_grid_power != 1.):
        raise ValueError("late entrance and nonuniform times require the ambient linear flow")
    detail = guidance if detail_guidance is None else detail_guidance
    if not all(math.isfinite(gain) and gain >= 0 for gain in (guidance, detail)):
        raise ValueError("guidance scales must be finite and non-negative")
    if detail != guidance and guidance_grid is None:
        raise ValueError("different guidance scales require a DCT guidance grid")
    guided_steps = steps if guidance_steps is None else guidance_steps
    if not isinstance(guided_steps, int) or not 0 <= guided_steps <= steps:
        raise ValueError("guidance_steps must be an integer between zero and steps")
    interval = 1. - initial_time
    uniform_dt = interval / steps
    times = [initial_time + interval * ((i / steps) ** time_grid_power) for i in range(steps)] + [1.]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("integration times must be strictly increasing")
    needs_null = guided_steps > 0 and (guidance, detail) != (1, 1)
    null = model.null_text.to(text).expand_as(text) if needs_null else None

    def field(x, time, step):
        t = x.new_full((len(x),), time)
        result = model(x, t, text, text_mask, lengths, fps, mask, grid)
        if null is not None and step < guided_steps:
            base = model(x, t, null, text_mask, lengths, fps, mask, grid)
            delta = result - base
            result = base + guidance * delta
            if detail != guidance:
                _, high = guidance_grid.split(delta)
                result = result + (detail - guidance) * high
        return result

    if rotation_path is not None:
        state = rotation_path.project(state)
    state = state.masked_fill(~mask[..., None], 0)
    if rotation_path is not None:
        for i in range(steps):
            endpoint = field(state, i / steps, i)
            state = rotation_path.advance(state, endpoint, 1 / (steps - i))
            state = state.masked_fill(~mask[..., None], 0)
        return state

    def velocity(x, time, step):
        result = field(x, time, step)
        return (result - x) / (1 - time) if prediction == "target" else result
    for i in range(steps):
        time = times[i]
        dt = uniform_dt if time_grid_power == 1. else times[i + 1] - time
        v = velocity(state, time, i)
        if solver == "midpoint":
            v = velocity(state + .5 * dt * v, time + .5 * dt, i)
        state = (state + dt * v).masked_fill(~mask[..., None], 0)
    return state
