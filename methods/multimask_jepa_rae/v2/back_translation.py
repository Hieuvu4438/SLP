"""Optional frozen, train-only internal BLEU gate (separate from SOKE paper BLEU)."""

import json
from pathlib import Path

import torch

from ..soke_eval import sha256
from .select import cluster


def verify_specs(specs, train):
    """Require a fixed scorer, preprocessing and manifest of its training IDs."""
    ids = {}
    for clip in train:
        ids.setdefault(clip.item["src"], set()).add(clip.item["name"])
    if set(specs) != set(ids):
        raise ValueError("Internal BLEU requires a verified scorer for every evaluated corpus")
    for corpus, spec in specs.items():
        for field in ("checkpoint", "train_manifest"):
            if sha256(Path(spec[field])) != spec[field + "_sha256"]:
                raise ValueError(f"Internal BLEU {corpus} {field} SHA-256 differs")
        manifest = json.loads(Path(spec["train_manifest"]).read_text())
        seen = manifest["train_ids"]
        if (manifest["training_split"] != "train" or not seen or len(seen) != len(set(seen))
                or not set(seen) <= ids[corpus]):
            raise ValueError(f"Internal BLEU scorer has unsupported training IDs for {corpus}")
        if spec["pose_format"] != "normalized_soke_133_benchmark" or spec["beams"] != 1:
            raise ValueError("Internal mBART scorer expects benchmark SOKE poses and greedy decode")


class InternalBT:
    def __init__(self, specs, device):
        self.specs = specs
        self.device = device
        self.models = {}
        self.ceilings = {}

    def model(self, corpus):
        from scripts.train_backtranslator import LANG, MBartBT

        if corpus not in self.models:
            spec = self.specs[corpus]
            scorer = MBartBT(LANG[corpus])
            state = torch.load(spec["checkpoint"], weights_only=True, map_location="cpu", mmap=True)
            scorer.load_state_dict(state)
            self.models[corpus] = scorer.to(self.device).eval().requires_grad_(False)
        return self.models[corpus]

    @torch.inference_mode()
    def score(self, corpus, clips, poses):
        from methods.signmflow_kinematic.backtranslation import summarize
        from scripts.train_backtranslator import batches, seq_logprob

        records = [(c.key, c.item["text"], p) for c, p in zip(clips, poses, strict=True)]
        rows = []
        model = self.model(corpus)
        for ids, refs, pose, mask in batches(records, 16, False):
            pose, mask = pose.to(self.device), mask.to(self.device)
            hyps = model.generate(pose, mask, beams=self.specs[corpus]["beams"])
            likelihood = seq_logprob(model, pose, mask, refs)
            rows.extend({"id": k, "reference": r, "hypothesis": h, "logprob": float(lp)}
                        for k, r, h, lp in zip(ids, refs, hyps, likelihood, strict=True))
        tokenizer = "zh" if corpus == "csl" else "13a"
        return {"metrics": summarize(rows, tokenizer), "translations": rows, "tokenizer": tokenizer}

    def report(self, clips, predictions, references):
        arms = {}
        for corpus in sorted(self.specs):
            idx = [i for i, c in enumerate(clips) if c.item["src"] == corpus]
            items = [clips[i] for i in idx]
            key = (corpus, tuple(c.key for c in items))
            if key not in self.ceilings:
                self.ceilings[key] = self.score(corpus, items, [references[i] for i in idx])
            arm = self.score(corpus, items, [predictions[i] for i in idx])
            arms[corpus] = arm | {
                "gt_ceiling": self.ceilings[key]["metrics"],
                "scorer_sha256": self.specs[corpus]["checkpoint_sha256"],
                "scorer_train_manifest_sha256": self.specs[corpus]["train_manifest_sha256"],
            }
        return arms


def compare(candidate, reference, draws, seed):
    from methods.signmflow_kinematic.backtranslation import paired_corpus_bleu

    if candidate is None and reference is None:
        return None
    if candidate is None or reference is None or set(candidate) != set(reference):
        raise ValueError("Internal BLEU comparisons require the same verified corpora")
    report = {}
    for corpus, a in candidate.items():
        b = reference[corpus]
        if (a["scorer_sha256"] != b["scorer_sha256"] or a["tokenizer"] != b["tokenizer"]
                or [r["id"] for r in a["translations"]] != [r["id"] for r in b["translations"]]):
            raise ValueError("Internal BLEU comparisons require identical scorers, IDs and order")
        groups = ["/".join(cluster(row["id"])) for row in a["translations"]]
        report[corpus] = paired_corpus_bleu([(b["translations"], a["translations"])],
                                            groups, a["tokenizer"], draws, seed)
    return report
