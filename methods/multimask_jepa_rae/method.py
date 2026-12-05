"""Repository interface and text-only inference for Multi-Mask JEPA + Compact RAE."""

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from slp.data.sign_smplx import load_sign_smplx_split
from slp.method import BaseMethod

from .codec import Decoder
from .flow import Duration, guided_velocity, heun
from .pose import MANUAL, Standardizer, export_soke
from .training import Trainer, atomic_torch_save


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


def save_inference(trainer):
    atomic_torch_save({
        "hparams": trainer.hp, "seed": trainer.seed, "identity": trainer.identity,
        "pose_stats": trainer.pose_stats.state_dict(),
        "latent_stats": trainer.codec.stats.state_dict(),
        "decoder": trainer.codec.decoder.state_dict(), "flow": trainer.flow.state_dict(),
        "duration": trainer.duration.state_dict(), "export_buffers": trainer.export_buffers,
    }, trainer.output / "model.pt")


def load_inference(path, device=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    hp = state["hparams"]
    if device is not None:
        hp = hp | {"device": device}
    trainer = Trainer(hp, path.parent, state["seed"], for_inference="export_buffers" in state)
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
    trainer.flow.load_state_dict(state["flow"])
    trainer.flow.eval()
    trainer.duration = Duration(trainer.make_text()).to(trainer.device)
    trainer.duration.load_state_dict(state["duration"])
    trainer.duration.eval()
    return trainer


@torch.inference_mode()
def predict(trainer, inputs, *, normalized=True):
    hp = trainer.hp
    patch, latent_dim, max_frames = (hp["patch"], hp["codec"]["latent_dim"], hp["max_frames"])
    predict_batch = max(1, min(hp["microbatch"], hp["token_budget"] //
                               (len(MANUAL) * math.ceil(max_frames / patch))))
    out = []
    for start in range(0, len(inputs), predict_batch):
        items = inputs[start:start + predict_batch]
        tokens, text_mask, language = trainer.embed(items)
        lengths = trainer.duration.lengths(tokens, text_mask, language, max_frames)
        patches = math.ceil(int(lengths.max()) / patch)
        frames = torch.arange(patches * patch, device=trainer.device) < lengths[:, None]
        valid = frames.unflatten(1, (-1, patch)).any(-1)[..., None].expand(-1, -1, 3)
        noise = []
        for item, length in zip(items, lengths.tolist()):
            # Sampling is stable across inference batch order and padding.
            key = str((trainer.seed, item.get("name"), item.get("lang"), item["text"]))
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
        rot6 = trainer.pose_stats.inverse(trainer.codec.decoder(z, frames))
        hand_mean, mean, std = trainer.export_buffers
        exported = export_soke(rot6, hand_mean, mean if normalized else None, std)
        out.extend(x[:t].cpu().numpy() for x, t in zip(exported, lengths.tolist()))
    return out


def load_training_splits(configs):
    return tuple([load_sign_smplx_split(cfg, split) for cfg in configs]
                 for split in ("train", "val"))
