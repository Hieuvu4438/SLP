"""Sign forms, estimate, transport: the forms of the planned signs are laid out in time, the language model turns them into an estimate
for this sentence, and a small four-stream flow that sees nothing but its own state carries the estimate to real motion. Everything is
made from the sentence alone."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from slp.data import Split
from slp.method import BaseMethod
from slp.paths import PROJECT_ROOT
from slp.planning import SignPlanner

from .infer import Generator
from .train import parser, train_network
from .transport import fit as fit_transport


def options(train: dict) -> list[str]:
    """{aligned: 3000, split: true, cascade: null} -> [--aligned, 3000, --split]"""
    out: list[str] = []
    for k, v in train.items():
        if v is None or v is False:
            continue
        out.append("--" + k.replace("_", "-"))
        out += [] if v is True else [str(q) for q in v] if isinstance(v, (list, tuple)) else [str(v)]
    return out


class Method(BaseMethod):
    generator: Generator | None = None
    planner: str | None = None  # folder of a sign planner, for sentences without a stored plan

    def fit(self, train: Split, val: Split) -> None:
        """trains on the cached latents of the training clips; `val` gives only the names that its stored plans belong to"""
        hp, corpus = self.hparams, self.cfg["data"]["source"]
        if hp["plans"] is None:  # control: signs from the sentence alone
            self.plans = None
            self.path = PROJECT_ROOT / hp["trained"] if hp["trained"] else train_network(parser().parse_args([corpus, "model", "--seed", str(self.ctx.seed), "--out", str(self.ctx.ckpt_dir), *options(hp["train"])]))
            self.ctx.logger.info(f"network without plans {self.path}")
            return
        plans, told = PROJECT_ROOT / hp["plans"].format(corpus=corpus), []
        if plans.is_dir():  # written by scripts/make_sign_plans.py
            self.planner = str(plans)
            if hp["train"].get("tell_evidence"):
                told = ["--evidence", str(plans / "evidence.json")]
            plans = plans / "plans.json"
        elif hp["evidence"]:
            told = ["--evidence", str(PROJECT_ROOT / hp["evidence"].format(corpus=corpus))]
        self.plans = dict(zip([x["name"] for x in val.inputs], json.loads(plans.read_text())["val"], strict=True))
        if hp["more_plans"]:  # {name: [sign, ...]}, made from the sentences alone
            self.plans |= json.loads((PROJECT_ROOT / hp["more_plans"].format(corpus=corpus)).read_text())
        if hp["trained"]:
            self.path = PROJECT_ROOT / hp["trained"]
        else:
            self.path = train_network(parser().parse_args([corpus, "model", "--plans", str(plans), "--seed", str(self.ctx.seed), "--out", str(self.ctx.ckpt_dir), *told, *options(hp["train"])]))
            if hp["transport"]:  # asks for signs as clear as `predict` does
                bare, self.path = self.path, fit_transport(self.path, corpus=corpus, ask=hp["clear"], calm=hp["calm"], seed=self.ctx.seed, **hp["transport"])
                bare.unlink()
        self.ctx.logger.info(f"network {self.path}")

    def predict(self, inputs: list[dict]) -> list[np.ndarray]:
        missing = [] if self.plans is None else [x for x in inputs if x["name"] not in self.plans]
        if missing and self.planner is None:
            raise KeyError(f"{len(missing)} sentences have no sign plan (first: {missing[0]['name']}) and no planner is given, see docs/02_kien_truc.md")
        if missing:
            self.plans |= {x["name"]: q for x, q in zip(missing, SignPlanner.load(self.planner, "cuda" if torch.cuda.is_available() else "cpu")([x["text"] for x in missing]))}
        if self.generator is None:
            self.generator = Generator(self.path, corpus=self.cfg["data"]["source"])
        out = self.generator(inputs, None if self.plans is None else [self.plans[x["name"]] for x in inputs], batch=self.hparams["batch_size"], stretch=self.hparams["stretch"], sure=self.hparams["clear"], calm=self.hparams["calm"])
        np.savez_compressed(Path(self.ctx.ckpt_dir).parent / "predictions.npz", **{x["name"].replace("/", "__"): y for x, y in zip(inputs, out)})
        return out

    def save(self) -> None:
        d = Path(self.ctx.ckpt_dir)
        (d / "plans.json").write_text(json.dumps(self.plans, ensure_ascii=False))
        if self.planner:
            (d / "planner.txt").write_text(self.planner)
        if self.hparams["trained"]:
            (d / "trained.txt").write_text(str(self.path))
        elif self.path.parent != d:
            shutil.move(self.path, d / "model.pt")
            self.path = d / "model.pt"

    def load(self, ckpt_dir: str | Path) -> None:
        d = Path(ckpt_dir)
        self.plans = json.loads((d / "plans.json").read_text())
        self.planner = (d / "planner.txt").read_text() if (d / "planner.txt").exists() else None
        self.path = Path((d / "trained.txt").read_text()) if (d / "trained.txt").exists() else d / "model.pt"
        self.generator = None
