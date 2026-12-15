"""Generate paired PHOENIX dev diagnostics using a completed training run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment

from slp.data.sign_smplx import load_sign_smplx_split
from slp.paths import PROJECT_ROOT

from ..backbone.data import BatchSource, collate, index_clips, load_clip
from ..backbone.diagnostics import clip_subset, linear_probe
from .method import decode_latents, load_inference, sample_latents
from ..backbone.pose import export_soke
from ..backbone.soke_eval import sha256, write_json
from ..backbone.training import Trainer


def load_state(run, name, identity):
    state = torch.load(run / f"{name}.pt", map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError(f"Checkpoint {name} belongs to a different experiment")
    return state


def save_sequences(path, sequences, ids):
    if any(x.ndim != 2 or x.shape[1] != 133 or not len(x) or not np.isfinite(x).all()
           for x in sequences):
        raise ValueError(f"Invalid SOKE pose in {path}")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **dict(zip(ids, sequences, strict=True)))
    tmp.replace(path)


def swap_captions(items, frames):
    """Assign a different caption to each clip with minimal summed length change."""
    texts = np.asarray([i["text"] for i in items])
    lengths = np.asarray(frames)
    cost = np.abs(lengths[:, None] - lengths).astype(float)
    cost[texts[:, None] == texts] = np.inf
    source, donor = linear_sum_assignment(cost)
    return donor, [items[i] | {"text": items[j]["text"]} for i, j in zip(source, donor, strict=True)]


@torch.inference_mode()
def generate_diagnostics(run, out, device, batch_size, probe_clips, limit):
    if min(batch_size, probe_clips) < 1 or (limit is not None and limit < 2):
        raise ValueError("Use positive batch/probe sizes and at least two clips for caption swapping")
    out.mkdir(parents=True, exist_ok=True)
    ready = out / "manifest.json"
    if ready.exists():
        raise FileExistsError(f"Diagnostics already generated at {ready}")
    saved = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    identity = saved["identity"]
    trainer = load_inference(run / "model.pt", device)
    hp = trainer.hp
    fps = hp["fps"]
    mean_hand, mean, std = (v.cpu() for v in trainer.export_buffers)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/data/phoenix_smplx.yaml").read_text())
    train, dev = [index_clips([load_sign_smplx_split(cfg, split)], fps, hp["source_fps"])
                  for split in ("train", "val")]
    manifest_bytes = (run / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != identity["manifest"]:
        raise ValueError("Training manifest checksum mismatch")
    recorded = json.loads(manifest_bytes)
    for split, data in (("train", train), ("val", dev)):
        if [c.manifest_row() for c in data] != recorded[split]:
            raise ValueError(f"{split} manifest differs from this PHOENIX run")
    cohort = clip_subset(dev, limit) if limit is not None else dev
    ids = [c.item["name"].replace("/", "__") for c in cohort]
    items = [c.item for c in cohort]
    lengths = [c.length for c in cohort]
    if len(ids) != len(set(ids)) or any(c.coverage != 1.0 for c in cohort):
        raise ValueError("Diagnostics require unique, fully observed dev clips")
    donor, swapped = swap_captions(items, lengths)
    raw = [load_clip(c, mean_hand, fps)[0] for c in cohort]
    reference = [export_soke(x, mean_hand, mean, std).numpy() for x in raw]
    save_sequences(out/"reference.npz", reference, ids)

    stages = {n: load_state(run, n, identity) for n in
              ("c1.best", "c1.latest", "c2.best", "c3.best", "c4.best", "c4.latest")}
    # Exact compatibility: alternate decoders receive the same latent coordinate system.
    c2 = stages["c2.best"]["model"]
    c3 = stages["c3.best"]["model"]
    for name, tensor in c2.items():
        if name.startswith(("encoder.", "compressor.")) and not torch.equal(tensor, c3[name]):
            raise ValueError(f"C2/C3 incompatible codec tensor {name}")
    for name, tensor in saved["decoder"].items():
        if not torch.equal(tensor, c3[f"decoder.{name}"]):
            raise ValueError("Exported decoder differs from C3-best")
    for name, tensor in saved["flow"].items():
        if not torch.equal(tensor, stages["c4.best"]["model"][name]):
            raise ValueError("Exported flow differs from C4-best")

    with torch.random.fork_rng():
        torch.manual_seed(trainer.seed)
        probe_trainer = Trainer(hp, out, trainer.seed)
        teacher = probe_trainer.encoder().to(trainer.device).eval()
    probe_trainer.pose_stats.load_state_dict(trainer.pose_stats.state_dict())
    source = BatchSource(train, mean_hand, hp)
    probes = {}
    for label, stage in (("random", None), ("teacher_best", "c1.best"), ("teacher_latest", "c1.latest")):
        if stage is not None:
            teacher.load_state_dict({k.removeprefix("teacher."): v
                                     for k, v in stages[stage]["model"].items()
                                     if k.startswith("teacher.")})
        probes[label] = linear_probe(probe_trainer, teacher, source, train, dev, probe_clips)["phoenix"]
        print("Probe complete", label, flush=True)
    write_json(out/"encoder_probes.json", probes)
    codec = probe_trainer.make_codec(teacher).eval()
    codec.load_state_dict(c2)
    ckpt_decoder = codec.decoder

    rec_c2, rec_c3 = [], []
    for i in range(0, len(raw), batch_size):
        sample = [(x, torch.ones(x.shape[:-1], dtype=torch.bool), item)
                  for x, item in zip(raw[i:i+batch_size], items[i:i+batch_size], strict=True)]
        batch = collate(sample, hp["patch"]).to(trainer.device)
        z, mask = codec.encode(trainer.normalized(batch), batch.available, batch.valid)
        rec_c2.extend(decode_latents(trainer, ckpt_decoder, z, batch.valid, part_valid=mask))
        rec_c3.extend(decode_latents(trainer, trainer.codec.decoder, z, batch.valid, part_valid=mask))
    reconstructions = {"codec_c2": rec_c2, "codec_c3": rec_c3}
    arm_names = list(reconstructions)
    for arm, values in reconstructions.items():
        save_sequences(out/f"{arm}.npz", values, ids)
    print("Codec reconstruction complete", len(raw), flush=True)

    arms = [
        ("flow_best_predicted", items, None),
        ("flow_best_fixed", items, lengths),
        ("flow_best_swapped", swapped, lengths),
        ("flow_latest_fixed", items, lengths),
    ]
    for arm, texts, forced in arms:
        if arm == "flow_latest_fixed":
            trainer.flow.load_state_dict(stages["c4.latest"]["model"])
        generated, alternate = [], []
        for z, frames in sample_latents(trainer, texts, lengths=forced, noise_items=items,
                                        batch_size=batch_size):
            generated.extend(decode_latents(trainer, trainer.codec.decoder, z, frames))
            if arm == "flow_best_fixed":
                alternate.extend(decode_latents(trainer, ckpt_decoder, z, frames))
        save_sequences(out/f"{arm}.npz", generated, ids)
        arm_names.append(arm)
        if alternate:
            alt = "flow_best_fixed_c2_decoder"
            save_sequences(out/f"{alt}.npz", alternate, ids)
            arm_names.append(alt)
        print("Generation complete", arm, len(generated), flush=True)

    write_json(ready, {
        "split": "val", "data": "phoenix_smplx", "fps": fps, "expression": "neutral_both",
        "seed": trainer.seed, "checkpoint": str(run/"model.pt"), "train_manifest": identity["manifest"],
        "stage_step": {k: v["step"] for k, v in stages.items()},
        "checkpoint_hashes": {name: sha256(run / f"{name}.pt")
                              for name in ("model", *stages)},
        "clips": len(ids), "ids": ids, "arms": arm_names,
        "probe_train_clips": probe_clips, "probe_dev_clips": probe_clips,
        "reference_frames": lengths, "caption_donor_indices": donor.tolist(),
        "train_median_frames": float(np.median([c.length for c in train])),
        "heun_steps": hp["flow"]["heun_steps"], "cfg": hp["flow"]["cfg"], "batch_size": batch_size,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--probe-clips", type=int, default=24)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    generate_diagnostics(args.run.resolve(), args.output.resolve(), args.device,
                         args.batch_size, args.probe_clips, args.limit)


if __name__ == "__main__":
    main()
