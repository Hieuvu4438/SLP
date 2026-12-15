"""Repository interface and text-only inference for Multi-Mask JEPA + Compact RAE."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from slp.data.sign_smplx import load_sign_smplx_split
from slp.method import BaseMethod

from ..backbone.codec import Decoder
from ..backbone.flow import Duration, guided_velocity, heun
from ..backbone.pose import MANUAL, Standardizer, export_soke
from ..backbone.training import Trainer, atomic_torch_save


class Method(BaseMethod):
    def fit(self, train, val):
        self.trainer = Trainer(self.hparams, self.ctx.ckpt_dir, self.ctx.seed, self.ctx.logger.info)
        self.trainer.fit([train], [val])

    def save(self):
        save_inference(self.trainer)

    def load(self, ckpt_dir):
        self.trainer = load_inference(Path(ckpt_dir) / "model.pt", self.hparams.get("device"))

    def predict(self, inputs):
        return predict(self.trainer, inputs)


def save_inference(trainer, path=None):
    atomic_torch_save({
        "hparams": trainer.hp, "seed": trainer.seed, "identity": trainer.identity,
        "pose_stats": trainer.pose_stats.state_dict(),
        "latent_stats": trainer.codec.stats.state_dict(),
        "decoder": trainer.codec.decoder.state_dict(), "flow": trainer.flow.state_dict(),
        "duration": trainer.duration.state_dict(), "export_buffers": trainer.export_buffers,
    }, trainer.output / "model.pt" if path is None else path)


def load_inference(path, device=None, *, flow_checkpoint=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    hp = state["hparams"]
    if device is not None:
        hp = hp | {"device": device}
    trainer = Trainer(hp, path.parent, state["seed"], for_inference="export_buffers" in state)
    trainer.identity = state.get("identity")
    if "export_buffers" in state:
        trainer.export_buffers = tuple(t.to(trainer.device) for t in state["export_buffers"])
    trainer.pose_stats.load_state_dict(state["pose_stats"])
    codec = hp["codec"]
    decoder = Decoder(state["decoder"]["stack.distances"], hp["patch"], codec["latent_dim"],
                      **codec["decoder"]).to(trainer.device)
    decoder.load_state_dict(state["decoder"])
    stats = Standardizer((3, codec["latent_dim"])).to(trainer.device)
    stats.load_state_dict(state["latent_stats"])
    trainer.codec = SimpleNamespace(decoder=decoder.eval(), stats=stats)
    trainer.flow = trainer.make_flow()
    flow = state["flow"]
    if flow_checkpoint is not None:
        snapshot = torch.load(flow_checkpoint, map_location="cpu", weights_only=True)
        if (trainer.identity is None or snapshot.get("identity") != trainer.identity
                or snapshot.get("stage", "c4") != "c4"):
            raise ValueError("Flow weights must be from C4 of the same training run")
        flow = snapshot["model"]
        trainer.flow_checkpoint_step = snapshot["step"]
    trainer.flow.load_state_dict(flow)
    trainer.flow.eval()
    trainer.duration = Duration(trainer.make_text()).to(trainer.device)
    trainer.duration.load_state_dict(state["duration"])
    trainer.duration.eval()
    return trainer


@torch.inference_mode()
def sample_latents(trainer, inputs, *, lengths=None, noise_items=None, batch_size=None):
    """Yield physical codec latents and frame masks for text prompts."""
    hp = trainer.hp
    patch, latent_dim, max_frames = (hp["patch"], hp["codec"]["latent_dim"], hp["max_frames"])
    predict_batch = batch_size
    if predict_batch is None:
        predict_batch = max(1, min(hp["microbatch"], hp["token_budget"] //
                                   (len(MANUAL) * math.ceil(max_frames / patch))))
    if predict_batch <= 0:
        raise ValueError("Inference batch size must be positive")
    if lengths is not None and (len(lengths) != len(inputs)
                                or any(not 2 <= n <= max_frames for n in lengths)):
        raise ValueError("Fixed diagnostic lengths must match the inputs and frame range")
    if noise_items is None:
        noise_items = inputs
    if len(noise_items) != len(inputs):
        raise ValueError("Noise keys must match the inputs")
    for start in range(0, len(inputs), predict_batch):
        items = inputs[start:start + predict_batch]
        tokens, text_mask, language = trainer.embed(items)
        if lengths is None:
            clip_lengths = trainer.duration.lengths(tokens, text_mask, language, max_frames,
                                                    hp.get('min_frames', 2))
        else:
            clip_lengths = torch.as_tensor(lengths[start:start + len(items)], device=trainer.device)
        patches = math.ceil(int(clip_lengths.max()) / patch)
        frames = torch.arange(patches * patch, device=trainer.device) < clip_lengths[:, None]
        valid = frames.unflatten(1, (-1, patch)).any(-1)[..., None].expand(-1, -1, 3)
        noise = []
        for item, length in zip(noise_items[start:start + len(items)], clip_lengths.tolist(),
                                strict=True):
            # Sampling is stable across inference batch order and padding.
            key = str((trainer.seed, item.get("name"), item.get("lang"))) if hp.get("v2") else str(
                (trainer.seed, item.get("name"), item.get("lang"), item["text"]))
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
            rng = torch.Generator(device=trainer.device).manual_seed(seed)
            noise.append(torch.randn(math.ceil(length / patch), 3, latent_dim,
                                     generator=rng, device=trainer.device))
        initial = torch.zeros(len(items), patches, 3, latent_dim, device=trainer.device)
        for i, value in enumerate(noise):
            initial[i, :len(value)] = value

        def field(y, tau):
            return guided_velocity(trainer.flow, y, tau, tokens, text_mask, language,
                                   valid, hp["flow"]["cfg"])

        sampled = heun(field, initial, valid, hp["flow"]["heun_steps"])
        z = trainer.codec.stats.inverse(sampled).masked_fill(~valid[..., None], 0)
        yield z, frames


def decode_latents(trainer, decoder, z, frames, *, part_valid=None, normalized=True):
    rot6 = trainer.pose_stats.inverse(decoder(z, frames, part_valid))
    hand_mean, mean, std = trainer.export_buffers
    exported = export_soke(rot6, hand_mean, mean if normalized else None, std)
    return [x[:t].cpu().numpy() for x, t in zip(exported, frames.sum(1).tolist(), strict=True)]


@torch.inference_mode()
def predict(trainer, inputs, *, normalized=True):
    out = []
    for z, frames in sample_latents(trainer, inputs):
        out.extend(decode_latents(trainer, trainer.codec.decoder, z, frames,
                                  normalized=normalized))
    return out


def load_training_splits(configs):
    return tuple([load_sign_smplx_split(cfg, split) for cfg in configs]
                 for split in ("train", "val"))
