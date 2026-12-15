"""Fine-tune PHOENIX flow with a frozen codec and decoded endpoint supervision."""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.nn.utils.rnn import pad_sequence

from slp.data.sign_smplx import load_sign_smplx_split
from slp.paths import PROJECT_ROOT
from slp.utils.seed import set_seed

from ..backbone.data import BatchSource, index_clips
from ..backbone.flow import Duration, flow_training_pair, velocity_loss
from .method import save_inference
from ..backbone.soke_eval import sha256, write_json
from ..backbone.training import Trainer


def endpoint_crop(path, predicted, tau, lengths, patch, window_frames, generator):
    """Estimate z(1) and use the same patch-aligned time window for prediction and target."""
    max_patches = min(path.shape[1], window_frames // patch)
    valid_patches = (lengths + patch - 1) // patch
    starts = (torch.rand(tau.shape, generator=generator, device=path.device)
              * ((valid_patches - max_patches).clamp_min(0) + 1)).long()
    tokens = starts[:, None] + torch.arange(max_patches, device=path.device)
    dims = (*tokens.shape, *path.shape[2:])
    indices = tokens[:, :, None, None].expand(dims)
    endpoint = path.gather(1, indices) + (1 - tau[:, None, None, None]) * predicted.gather(1, indices)
    frames = starts[:, None] * patch + torch.arange(max_patches * patch, device=path.device)
    return endpoint, tokens, frames


class DecodedFlowTrainer(Trainer):
    """Reuse the C4 optimizer, logging and resume machinery with a decoded loss."""

    def cache_inputs(self, source, clips):
        self.cached_inputs = {}
        started = time.monotonic()
        with torch.no_grad():
            for cpu in source.sequential(clips):
                batch = cpu.to(self.device)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                    latent, valid = self.codec.encode(self.normalized(batch), batch.available,
                                                      batch.valid)
                    text, text_valid, languages = self.embed(batch.items)
                latent = self.codec.stats(latent).float()
                for i, item in enumerate(batch.items):
                    length = (int(cpu.lengths[i]) + self.hp["patch"] - 1) // self.hp["patch"]
                    self.cached_inputs[item["name"]] = (
                        latent[i, :length].cpu(), valid[i, :length].cpu(),
                        text[i, text_valid[i]].cpu(), int(languages[i]),
                    )
        if len(self.cached_inputs) != len(clips):
            raise ValueError("Cache keys must be disjoint across train and validation")
        self.log(f"Cached latent and text for {len(clips)} clips in {time.monotonic()-started:.1f}s")

    def objective(self, name, model, batch, rng, generator, totals, *, validation=False):
        latent, valid, tokens, language = zip(
            *(self.cached_inputs[item["name"]] for item in batch.items), strict=True
        )
        y = pad_sequence(latent, batch_first=True).to(self.device)
        valid = pad_sequence(valid, batch_first=True).to(self.device)
        text = pad_sequence(tokens, batch_first=True).to(self.device)
        text_lengths = torch.tensor([len(t) for t in tokens], device=self.device)
        textmask = torch.arange(text.shape[1], device=self.device) < text_lengths[:, None]
        language = torch.tensor(language, device=self.device)
        patch = self.hp["patch"]
        if y.shape[1] * patch != batch.valid.shape[1]:
            raise ValueError("Cached latent length differs from the source")
        path, velocity, predicted, tau, dropped = flow_training_pair(
            model, y, valid, text, textmask, language,
            0.0 if validation else self.hp["flow"]["text_dropout"], generator,
        )
        mse = velocity_loss(predicted, velocity, valid)
        options = self.hp["c4_endpoint"]
        if validation or options["weight"] == 0:
            return mse, {"flow_mse": mse}

        eligible = ((tau >= .25) & (tau <= .85) & ~dropped).nonzero(as_tuple=True)[0]
        indices = eligible[:options["clips_per_microbatch"]]
        if not indices.numel():
            return mse, {"flow_mse": mse, "decoded_windows": mse.new_tensor(0)}
        z, patches, frames = endpoint_crop(
            path[indices], predicted[indices], tau[indices], batch.lengths[indices],
            patch, options["window_frames"], generator,
        )
        part_mask = valid[indices[:, None], patches]
        frame_mask = batch.valid[indices[:, None], frames]
        available = batch.available[indices[:, None], frames]
        confidence = batch.confidence[indices[:, None], frames]
        target = self.normalized(batch)[indices[:, None], frames]
        z = self.codec.stats.inverse(z).masked_fill(~part_mask[..., None], 0)
        pose = self.codec.decoder(z, frame_mask, part_mask)
        decoded, detail = self.geometry.loss(
            pose, target, available, confidence, self.pose_stats, self.hp["fps"], self.hp["loss"]
        )
        stats = {"flow_mse": mse, "decoded_loss": decoded,
                 "decoded_windows": mse.new_tensor(indices.numel())}
        stats.update({f"decoded_{k}": v for k, v in detail.items()})
        return mse + options["weight"] * decoded, stats


def verify_tensors(actual, expected, prefix=""):
    for key, value in actual.items():
        if not torch.equal(value, expected[prefix + key]):
            raise ValueError(f"Frozen component mismatch for {prefix}{key}")


def finetune(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.run.resolve():
        raise ValueError("Fine-tuning requires a different run directory")
    anchor_path = args.run / "model.pt"
    codec_path = args.run / "c3.best.pt"
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive for a smoke test")
    anchor = torch.load(anchor_path, map_location="cpu", weights_only=True)
    identity = anchor["identity"]
    codec_state = torch.load(codec_path, map_location="cpu", weights_only=True)
    initial = torch.load(args.flow_checkpoint, map_location="cpu", weights_only=True)
    if (codec_state["identity"] != identity or initial["identity"] != identity
            or initial.get("stage", "c4") != "c4"):
        raise ValueError("Codec and flow must come from the model's original run")
    verify_tensors(anchor["decoder"], codec_state["model"], "decoder.")
    verify_tensors(anchor["latent_stats"], codec_state["model"], "stats.")
    hp = anchor["hparams"] | {"device": args.device, "microbatch": args.microbatch,
                              "token_budget": args.token_budget,
                              "validate_every": args.validate_every}
    hp["optim"] = hp["optim"] | {"min_lr": args.lr / 10}
    hp["stages"] = hp["stages"] | {"c4": dict(steps=args.steps, warmup=args.warmup, lr=args.lr,
                                             snapshot_steps=args.snapshots)}
    hp["c4_endpoint"] = dict(weight=args.endpoint_weight, window_frames=args.window_frames,
                             clips_per_microbatch=args.aux_clips)
    if (args.window_frames < hp["patch"] or args.window_frames % hp["patch"]
            or args.warmup < 0 or args.warmup >= args.steps or args.lr <= 0
            or args.endpoint_weight < 0 or min(args.aux_clips, args.steps) < 1):
        raise ValueError("Invalid pilot schedule or decoded endpoint settings")
    recipe = {
        "hparams": hp, "seed": anchor["seed"], "initial_flow_step": initial["step"],
        "source_sha256": {str(path.resolve()): sha256(path) for path in
                          (anchor_path, codec_path, args.flow_checkpoint)},
        "limit": args.limit,
    }
    recipe_path = args.output / "pilot_config.json"
    if recipe_path.is_file() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError("Fine-tuning recipe changed. Choose a new directory.")
    write_json(recipe_path, recipe)
    set_seed(anchor["seed"], deterministic=False)
    trainer = DecodedFlowTrainer(hp, args.output, anchor["seed"], log=lambda s: print(s, flush=True))
    cfg = yaml.safe_load((PROJECT_ROOT/"configs/data/phoenix_smplx.yaml").read_text())
    train, dev = [index_clips([load_sign_smplx_split(cfg, split)], hp["fps"], hp["source_fps"])
                  for split in ("train", "val")]
    original_manifest = args.run / "manifest.json"
    if sha256(original_manifest) != identity["manifest"]:
        raise ValueError("Source model and training manifest mismatch")
    recorded = json.loads(original_manifest.read_text())
    for split, clips in (("train", train), ("val", dev)):
        if [c.manifest_row() for c in clips] != recorded[split]:
            raise ValueError(f"Re-indexed PHOENIX {split} does not match the original run")
    if args.limit is not None:
        train, dev = train[:args.limit], dev[:args.limit]
    trainer._save_manifest(train, dev)
    trainer.identity["pilot_recipe_sha256"] = sha256(recipe_path)
    train, dev = ([c for c in clips if 2 <= c.length <= hp["max_frames"]
                   and c.coverage >= hp["min_coverage"]] for clips in (train, dev))
    if not train or not dev:
        raise ValueError("Pilot has an empty optimizer or loss-validation split")
    trainer.pose_stats.load_state_dict(anchor["pose_stats"])
    trainer.codec = trainer.make_codec(trainer.encoder())
    trainer.codec.load_state_dict(codec_state["model"])
    trainer.codec.eval().requires_grad_(False)
    trainer.flow = trainer.make_flow()
    trainer.flow.load_state_dict(initial["model"])
    trainer.duration = Duration(trainer.make_text()).to(trainer.device)
    trainer.duration.load_state_dict(anchor["duration"])
    trainer.duration.eval().requires_grad_(False)
    source = BatchSource(train, trainer.hand_mean, hp)
    trainer.cache_inputs(source, train + dev)
    trainer.run_stage("c4", trainer.flow, source, dev)
    # Export the original inference settings. Runtime training microbatch is recorded separately.
    trainer.hp = anchor["hparams"]
    save_inference(trainer)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--flow-checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--snapshots", type=int, nargs="+", default=[5000, 10000, 20000])
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=51200)
    parser.add_argument("--endpoint-weight", type=float, default=.15)
    parser.add_argument("--window-frames", type=int, default=24)
    parser.add_argument("--aux-clips", type=int, default=2)
    parser.add_argument("--limit", type=int, help="small train/dev fixture for a smoke run")
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    finetune(args)


if __name__ == "__main__":
    main()
