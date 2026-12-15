"""Share J-only motion pretraining, then fit one text-to-motion generator per corpus."""

import copy
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..method import save_inference
from ..soke_eval import sha256, write_json
from .data import NAMES, SPLIT_SIZES, Source
from .masks import policy
from .optimize import initialize
from .paper_eval import write_paper_bundle
from .study import Study, config, freeze, read_json


class UnionStudy(Study):
    def __init__(self, args):
        cfg = config(args.config)
        updates = cfg.get("per_corpus_flow_updates", {})
        if (cfg["candidates"] != ["J-only"] or cfg["confirm_seeds"]
                or set(cfg["corpora"]) != set(NAMES)
                or set(updates) != set(NAMES)
                or any(type(steps) is not int or steps < 1 for steps in updates.values())
                or cfg["refine_updates"]):
            raise ValueError("Union requires the three corpora, one J-only seed, positive flow budgets, "
                             "and a shared codec without decoder refinement")
        super().__init__(args)

    def preflight(self):
        counts = {
            corpus: {
                split: sum(c.item["src"] == corpus for c in self.data[split])
                for split in ("train", "val")
            }
            for corpus in self.cfg["corpora"]
        }
        for corpus, n in counts.items():
            if (n["train"], n["val"]) != SPLIT_SIZES[corpus][:2]:
                raise ValueError(f"Unexpected train/dev counts for {corpus}: {n}")
        return {"counts": counts, "manifest": self.manifest,
                "per_corpus_flow_updates": self.cfg["per_corpus_flow_updates"]}

    @contextmanager
    def corpus_scope(self, corpus):
        """Keep the shared codec but isolate training, selection and latent statistics."""
        shared = (self.data, self.val_all, self.screen, self.check_dev,
                  self.clean_source, self.dev_clean, self.scorer, self.hp)

        def restrict(clips):
            return [c for c in clips if c.item["src"] == corpus]

        try:
            self.data = {split: restrict(clips) for split, clips in self.data.items()}
            self.val_all = self.data["val"]
            self.screen = restrict(self.screen)
            self.check_dev = restrict(self.check_dev)
            self.hp = copy.deepcopy(self.hp)
            self.hp["stages"]["c4"]["steps"] = self.cfg["per_corpus_flow_updates"][corpus]
            self.hp["stages"]["c4"]["warmup"] = min(
                self.hp["stages"]["c4"]["warmup"], self.hp["stages"]["c4"]["steps"])
            self.hp["corpora"] = [corpus]
            self.hp["v2"]["data_scope"] = [corpus]
            self.trainer.hp = self.hp
            self.clean_source = Source(self.data["train"], self.trainer.hand_mean, self.hp,
                                       paired=True, cache=self.cache)
            self.dev_clean = Source(self.val_all, self.trainer.hand_mean, self.hp,
                                     paired=True, cache=self.cache)
            self.scorer = None
            yield
        finally:
            (self.data, self.val_all, self.screen, self.check_dev,
             self.clean_source, self.dev_clean, self.scorer, self.hp) = shared
            self.trainer.hp = self.hp

    def train_corpus(self, corpus, path, shared_identity):
        trainer = self.trainer
        report_path = path / "result.json"
        if report_path.exists():
            report = read_json(report_path)
            if sha256(Path(report["checkpoint"])) != report["sha256"]:
                raise ValueError(f"Changed completed model for {corpus}")
            return report
        path.mkdir(parents=True, exist_ok=True)
        with self.corpus_scope(corpus):
            length = self.duration(directory=path / "length", identity=shared_identity | {"corpus": corpus})
            identity = shared_identity | {"corpus": corpus, "duration_sha256": sha256(length)}
            latents = trainer.latent_cache(trainer.codec, self.clean_source, self.data["train"],
                                           self.val_all, path / "latent_cache.pt", identity)
            flow = self.flow(path, self.cfg["per_corpus_flow_updates"][corpus],
                             latents, identity, rung="D")
            del latents
            native = path / "predictions_native.npz"
            evaluator = self.evaluator()
            result = evaluator.generated(self.val_all, self.cfg["full_heun_steps"],
                                         prediction_file=native)
            madis_reference = None
            if corpus == "how2sign":
                with np.load(native, allow_pickle=False) as predictions:
                    poses = [predictions[c.key.replace("/", "__")] for c in self.val_all]
                madis_reference = evaluator.score_madis_reference(self.val_all, poses)
            write_paper_bundle(path, native, result, self.val_all, self.packed,
                               madis_reference=madis_reference)
            checkpoint = path / "model.pt"
            trainer.identity = identity | {"flow_sha256": sha256(flow)}
            save_inference(trainer, checkpoint)
            report = {"candidate": "J-only", "corpus": corpus, "predicted": result,
                      "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                      "flow": str(flow), "length": str(length)}
            write_json(report_path, report)
            return report

    def train(self):
        self.preflight()
        lock_path = self.output / "final_lock.json"
        if lock_path.exists():
            lock = read_json(lock_path)
            if lock["identity"] != self.identity:
                raise ValueError("Union lock belongs to a different study")
            return lock
        seed = self.cfg["seed"]
        limits = self.cfg["rungs"]["D"]
        self.prepare(seed)
        trainer = self.trainer
        directory = self.output / f"seed{seed}" / "J-only"
        weights = policy("J-only")
        print("Training shared J-only SSL on all three corpora", flush=True)
        teacher_path = trainer.optimize(
            "SSL", initialize(seed, trainer.learner), self.ssl_source, limits["ssl"],
            self.hp["stages"]["c1"], directory / "ssl", self.identity | {"weights": weights},
            seed_offset=0, weights=weights, checkpoint_every=self.cfg.get("ssl_checkpoint_every", 2000))
        print("Training shared codec on all three corpora", flush=True)
        codec_path = self.codec("J-only", directory, teacher_path, limits["codec"])
        shared_identity = self.identity | {"teacher_sha256": sha256(teacher_path),
                                           "codec_sha256": sha256(codec_path)}
        self.scorer = None
        reports = {}
        for corpus in self.cfg["corpora"]:
            print(f"Training and validating J-only generator for {corpus}", flush=True)
            reports[corpus] = self.train_corpus(corpus, directory / corpus, shared_identity)
            trainer.flow = trainer.duration = None
        locked = {"identity": self.identity, "seed_count": 1, "candidate": "J-only",
                  "selection_inputs": "development only",
                  "shared_teacher": str(teacher_path), "shared_codec": str(codec_path),
                  "validation": {name: row["predicted"]["metrics"] for name, row in reports.items()},
                  "permitted_test_checkpoints": {str(seed): {
                      f"J-only-{name}": {"path": row["checkpoint"], "sha256": row["sha256"]}
                      for name, row in reports.items()}}}
        freeze(lock_path, locked)
        return locked
