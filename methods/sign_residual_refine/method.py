"""Sign prototypes laid out in time and corrected by the language model, by a flow or by repeated regression (see model.py)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from slp.data import Split
from slp.method import BaseMethod
from slp.paths import PROJECT_ROOT

from .infer import Generator
from .train import parser, train_network


def options(train: dict) -> list[str]:
    """{aligned: 3000, absolute: true, init: null} -> [--aligned, 3000, --absolute]"""
    out: list[str] = []
    for k, v in train.items():
        if v is None or v is False:
            continue
        out.append("--" + k.replace("_", "-"))
        out += [] if v is True else [str(q) for q in v] if isinstance(v, (list, tuple)) else [str(v)]
    return out


class Method(BaseMethod):
    generator: Generator | None = None

    def fit(self, train: Split, val: Split) -> None:
        """trains on the cached latents of the training clips; `val` gives only the names that its stored plans belong to"""
        hp, corpus = self.hparams, self.cfg["data"]["source"]
        plans = PROJECT_ROOT / hp["plans"].format(corpus=corpus)
        told = ["--evidence", str(PROJECT_ROOT / hp["evidence"].format(corpus=corpus))] if hp["evidence"] else []
        self.plans = dict(zip([x["name"] for x in val.inputs], json.loads(plans.read_text())["val"], strict=True))
        if hp["more_plans"]:  # {name: [sign, ...]}, made from the sentences alone
            self.plans |= json.loads((PROJECT_ROOT / hp["more_plans"].format(corpus=corpus)).read_text())
        if hp["trained"]:
            self.path = PROJECT_ROOT / hp["trained"].format(corpus=corpus)
        else:
            self.path = train_network(parser().parse_args([corpus, "model", "--plans", str(plans), "--seed", str(self.ctx.seed), "--out", str(self.ctx.ckpt_dir), *told, *options(hp["train"])]))
        self.ctx.logger.info(f"network {self.path}")

    def predict(self, inputs: list[dict]) -> list[np.ndarray]:
        missing = [x["name"] for x in inputs if x["name"] not in self.plans]
        if missing:
            raise KeyError(f"{len(missing)} sentences have no sign plan (first: {missing[0]}); plans are made beforehand, see README.md")
        if self.generator is None:
            self.generator = Generator(self.path)
        stretch = self.hparams["stretch"]
        if isinstance(stretch, dict):
            stretch = stretch[self.cfg["data"]["source"]]
        out = self.generator(inputs, [self.plans[x["name"]] for x in inputs], batch=self.hparams["batch_size"], stretch=stretch, clear=self.hparams["clear"], calm=self.hparams["calm"])
        np.savez_compressed(Path(self.ctx.ckpt_dir).parent / "predictions.npz", **{x["name"].replace("/", "__"): y for x, y in zip(inputs, out)})
        return out

    def save(self) -> None:
        d = Path(self.ctx.ckpt_dir)
        (d / "plans.json").write_text(json.dumps(self.plans, ensure_ascii=False))
        if self.hparams["trained"]:
            (d / "trained.txt").write_text(str(self.path))
        elif self.path.parent != d:
            shutil.move(self.path, d / "model.pt")
            self.path = d / "model.pt"

    def load(self, ckpt_dir: str | Path) -> None:
        d = Path(ckpt_dir)
        self.plans = json.loads((d / "plans.json").read_text())
        self.path = Path((d / "trained.txt").read_text()) if (d / "trained.txt").exists() else d / "model.pt"
        self.generator = None
