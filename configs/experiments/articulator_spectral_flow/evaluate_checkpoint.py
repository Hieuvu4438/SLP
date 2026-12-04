"""Evaluate an ASF checkpoint with the shared SOKE metric and test-access guard."""

import argparse
from pathlib import Path

import torch

from methods.articulator_spectral_flow.method import BENCHMARK_DATASETS, LANGUAGES, Method
from methods.articulator_spectral_flow.retrieval_context import DONOR_DC_CHANNELS
from scripts.run import run_one
from slp import config
from slp.paths import PROJECT_ROOT
from slp.utils.git import git_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, help="source checkpoints directory")
    parser.add_argument("--data", choices=BENCHMARK_DATASETS)
    parser.add_argument("--name", default="asf_checkpoint_eval")
    parser.add_argument("--state", choices=["best", "last"], default="best")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--solver", choices=("euler", "midpoint"))
    parser.add_argument("--disable-retrieval", action="store_true")
    parser.add_argument("--retrieval-gain", type=float, help="multiply the donor-source motion by a gain in [0, 1]")
    parser.add_argument("--retrieval-dc-gain", type=float, help="scale the donor's mean pose relative to training")
    parser.add_argument("--retrieval-dc-part", choices=("all", *DONOR_DC_CHANNELS),
                        help="restrict the DC gain to the selected pose channels")
    parser.add_argument("--retrieval-dynamics-gain", type=float,
                        help="scale the donor's non-DC low-frequency motion relative to training")
    parser.add_argument("--retrieval-rerank-k", type=int,
                        help="rerank the top K distinct lexical donor captions using checkpoint mBART")
    parser.add_argument("--retrieval-rerank-min-lexical-ratio", type=float,
                        help="require this fraction of top-1 TF-IDF similarity before reranking")
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--detail-guidance", type=float)
    parser.add_argument("--guidance-steps", type=int)
    parser.add_argument("--time-grid-power", type=float)
    args = parser.parse_args()
    if args.retrieval_dc_part is not None and args.retrieval_dc_gain is None:
        parser.error("--retrieval-dc-part requires --retrieval-dc-gain")
    if args.split == "test" and git_info()["dirty"]:
        parser.error("test requires a clean worktree")
    if args.dev_limit and args.split != "val":
        parser.error("--dev-limit applies only to validation")
    path = args.checkpoints.resolve()
    filename = "model.pt" if args.state == "best" else "training.pt"
    if not (path / filename).is_file():
        parser.error(f"missing {path / filename}")
    cfg = config.load_yaml(path.parent / "config.yaml")
    if cfg["method_name"] != "articulator_spectral_flow":
        parser.error("the source checkpoint is not an ASF run")
    if args.data is not None:
        if cfg["method"].get("retrieval_tokens") and args.data != cfg["data"]["name"]:
            parser.error("a monolingual donor bank requires the source data protocol")
        dataset_cfg = config.load_yaml(PROJECT_ROOT / "configs" / "data" / f"{args.data}.yaml")
        cfg = config.deep_merge(cfg, dataset_cfg)
    if args.disable_retrieval:
        cfg["method"]["sampler"]["use_retrieval"] = False
    for key in ("retrieval_gain", "retrieval_dc_gain", "retrieval_dynamics_gain"):
        gain = getattr(args, key)
        if gain is None:
            continue
        if args.disable_retrieval or not 0. <= gain <= 1. or not cfg["method"].get("retrieval_source_time"):
            parser.error(f"--{key.replace('_', '-')} requires an enabled donor-source checkpoint and gain in [0, 1]")
        cfg["method"]["sampler"][key] = gain
    if args.retrieval_dc_part is not None:
        cfg["method"]["sampler"]["retrieval_dc_part"] = args.retrieval_dc_part
    sampler = cfg["method"]["sampler"]
    if args.retrieval_rerank_k is not None:
        sampler["retrieval_rerank_k"] = args.retrieval_rerank_k
    rerank_k = sampler.get("retrieval_rerank_k", 0) if sampler.get("use_retrieval", True) else 0
    if (args.retrieval_rerank_k is not None or rerank_k) and (
            rerank_k < 2 or not cfg["method"].get("retrieval_source_time")
            or cfg["method"]["text"]["backend"] != "mbart"):
        parser.error("reranking requires K ≥ 2 and an enabled mBART donor-source checkpoint")
    if args.retrieval_rerank_min_lexical_ratio is not None:
        sampler["retrieval_rerank_min_lexical_ratio"] = args.retrieval_rerank_min_lexical_ratio
    lexical_ratio = sampler.get("retrieval_rerank_min_lexical_ratio", 0.)
    if not 0. <= lexical_ratio <= 1. or (args.retrieval_rerank_min_lexical_ratio is not None and not rerank_k):
        parser.error("--retrieval-rerank-min-lexical-ratio requires enabled reranking and a ratio in [0, 1]")
    if args.steps is not None:
        sampler["steps"] = args.steps
    if args.solver is not None:
        sampler["solver"] = args.solver
    if args.guidance is not None:
        cfg["method"]["sampler"]["guidance"] = args.guidance
    if args.detail_guidance is not None:
        cfg["method"]["sampler"]["detail_guidance"] = args.detail_guidance
    if args.guidance_steps is not None:
        cfg["method"]["sampler"]["guidance_steps"] = args.guidance_steps
    if args.time_grid_power is not None:
        cfg["method"]["sampler"]["time_grid_power"] = args.time_grid_power

    class LoadedMethod(Method):
        def fit(self, train, val):
            if args.state == "best":
                self.load(path)
            else:
                self._setup()
                state = torch.load(path / filename, weights_only=True, map_location="cpu")
                self._restore(state["motion"])
                if self.retrieval_tokens:
                    self._load_donor_bank(path)
                self.ctx.logger.info("Using last weights at epoch %d", state["epoch"])
            self.ctx.logger.info("Inference from %s", path / filename)

        @torch.no_grad()
        def predict(self, inputs):
            if rerank_k:
                self.text.eval()
                language_id = LANGUAGES[cfg["data"]["source"]][0]

                def embed(captions):
                    pooled = []
                    for offset in range(0, len(captions), sampler["batch_size"]):
                        batch = captions[offset:offset + sampler["batch_size"]]
                        languages = torch.full((len(batch),), language_id, device=self.device)
                        tokens, mask = self.text(batch, languages)
                        mean = (tokens.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                        pooled.append(mean.cpu())
                    return torch.cat(pooled)

                n, eligible, changed = self.donor_bank.rerank(
                    [row["text"] for row in inputs], limit=rerank_k, embed=embed, min_lexical_ratio=lexical_ratio)
                self.ctx.logger.info("Donor reranking K=%d, lexical ratio %.2f: %d captions, %d eligible, %d changed",
                                     rerank_k, lexical_ratio, n, eligible, changed)
            return super().predict(inputs)

    run_one(cfg, cfg["seed"], args.name, args.split, dev_limit=args.dev_limit,
            method_class=LoadedMethod)


if __name__ == "__main__":
    main()
