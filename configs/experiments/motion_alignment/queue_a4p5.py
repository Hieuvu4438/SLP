"""Sequential seed-0 A4 + planner 5 runs. Requires a separate clean checkout.

Run via python -m configs.experiments.motion_alignment.queue_a4p5 --help.
One process group per stage. Markers are only accepted with the corresponding files.
"""

import argparse
import fcntl
import hashlib
import json
import math
import shlex
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from configs.experiments.motion_alignment.eval_frozen import DATASETS
from slp.utils.git import git_info

# Fixed budgets: keep the validated PHOENIX architecture. Select each checkpoint
# independently on validation. Planner exposure is approximately 20 passes.
RECIPES = {
    "csl": dict(train=18399, flow=100000, planner=8000, codec_micro=64),
    "how2sign": dict(train=30938, flow=150000, planner=13000, codec_micro=32),
}
KEYS = [
    "soke_dtw_jpe_body",
    "soke_dtw_jpe_hand",
    "soke_dtw_jpe_all",
    "R@1",
    "R@5",
    "R@10",
    "soke_speed_ratio_body",
    "soke_speed_ratio_hand",
    "soke_accel_ratio_body",
    "soke_accel_ratio_hand",
    "soke_dtw_pa_jpe_body",
    "soke_dtw_pa_jpe_body_ua",
    "soke_dtw_pa_jpe_hand",
]
EXPT = "configs.experiments.motion_alignment."


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if not isinstance(value, str):
        value = json.dumps(value, indent=2, allow_nan=False) + "\n"
    tmp.write_text(value)
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_summary(folder, corpus, split, commit):
    row = json.loads((folder / split / "summary.json").read_text())
    expected = DATASETS[corpus][1 if split == "val" else 2]
    if (row["corpus"], row["split"], row["n"], row["seed"], row["commit"]) != (
        corpus,
        split,
        expected,
        0,
        commit,
    ):
        raise ValueError(f"Wrong evaluation provenance for {folder}/{split}")
    for arm, sub in [("a4", "a4"), ("planner5", "combined")]:
        if row["hashes"][arm] != digest(folder / sub / "checkpoints/model.pt"):
            raise ValueError(f"{arm} was changed after evaluation")
        if not all(math.isfinite(row["metrics"][arm][k]) for k in KEYS):
            raise ValueError("Non-finite evaluation metric")
        run = Path(row["runs"][arm])
        ranks = json.loads((run / "siclip.json").read_text())["ranks_zero_based"]
        if len(ranks) != expected or not (run / "per_clip.npz").is_file():
            raise ValueError("Incomplete scoring")
    return row


def report(root, rows):
    lines = [
        "# A4 + Planner 5 · CSL-Daily và How2Sign",
        "",
        "Một mô hình riêng mỗi bộ, seed 0. Euler 5, CFG 1, trộn 0,7, bán kính 10. Chọn checkpoint trên val và dùng cùng trọng số để chấm test. SiCLIP tính trên các batch ứng viên cùng thứ tự loader.",
        "",
        "| Tập | Split | Số câu | Mô hình | Body ↓ | Hand ↓ | All ↓ | R@1 ↑ | R@5 ↑ | R@10 ↑ | Speed B | Speed H | Acc B | Acc H | PA Body | PA UA | PA Hand |",
        "|" + "---|" * 17,
    ]
    for r in rows:
        for arm in ["a4", "planner5"]:
            values = [
                f"{r['metrics'][arm][k]:.2f}%"
                if k.startswith("R@")
                else f"{r['metrics'][arm][k]:.4f}"
                for k in KEYS
            ]
            lines.append(
                "| " + " | ".join([r["corpus"], r["split"], str(r["n"]), arm, *values]) + " |"
            )
    lines += ["", "## Checkpoint và khoảng tin cậy", ""]
    for r in rows:
        label = r["corpus"] + "/" + r["split"]
        lines.append(
            f"- [{label}]({label}/summary.json) gồm metrics và bootstrap 95% theo cụm. [Checkpoint planner]({r['corpus']}/combined/checkpoints/model.pt)"
        )
    write(root / "report.md", "\n".join(lines) + "\n")
    write(root / "results.json", rows)


class Queue:
    def __init__(self, args):
        self.workspace = args.workspace.resolve()
        self.root = args.job.resolve()
        self.commit = git_info()["commit"]
        self.args = args
        self.rows = []
        self.corpus = self.stage = None

    def status(self, state, **details):
        event = dict(
            time=now(),
            state=state,
            commit=self.commit,
            corpus=self.corpus,
            stage=self.stage,
            completed_splits=len(self.rows),
            **details,
        )
        write(self.root / "status.json", event)
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(event) + "\n")
        print(event, flush=True)

    def command(self, stage, module, *args, python=sys.executable):
        self.stage = stage
        logfile = self.folder / (stage + ".log")
        cmd = [str(x) for x in [python, "-u", "-m", module, *args]]
        with logfile.open("a") as f:
            print(now(), shlex.join(cmd), file=f, flush=True)
            child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            self.status("running", pid=child.pid, log=str(logfile))
            code = child.wait()
        if code:
            raise subprocess.CalledProcessError(code, cmd)
        self.status("stage_done", log=str(logfile))

    def cache(self, recipe):
        self.stage = "cache"
        if self.corpus == "csl" and self.args.precompute_unit:
            self.status(
                "running", unit=self.args.precompute_unit, log=str(self.folder / "cache.log")
            )
            while (
                subprocess.run(
                    ["systemctl", "--user", "is-active", "--quiet", self.args.precompute_unit]
                ).returncode
                == 0
            ):
                time.sleep(10)
        index = self.folder / "cache/index.json"
        if not index.exists():
            self.command(
                "cache",
                "methods.motion_alignment",
                "cache-teachers",
                "--out",
                index.parent,
                "--datasets",
                self.dataset,
                "--device",
                "cuda",
                "--verify-sha256",
                "--madis-file",
                self.workspace / "third_party/MaDiS/hf_assets/tokenizer.ckpt",
                "--unisign-file",
                self.workspace / "third_party/unisign_ckpt/csl_stage1_weight.pth",
            )
        data = json.loads(index.read_text())
        meta = data["metadata"]
        if (
            meta["split"] != "train"
            or meta["datasets"] != [self.dataset]
            or meta["num_clips"] != recipe["train"]
            or len(data["entries"]) != recipe["train"]
        ):
            raise ValueError("Incorrect cache index")
        for shard in {e["shard"] for e in data["entries"]}:
            if not (index.parent / f"shard_{shard:04d}.pt").is_file():
                raise FileNotFoundError(f"Missing teacher cache shard {shard}")
        self.status("verified", clips=len(data["entries"]))

    def train(self, recipe):
        self.stage = "train"
        target = self.folder / "a4"
        if (target / "checkpoints/model.pt").is_file():
            return
        # Resume only completed stages. Never treat a partial flow_best.pt as a finished run.
        for attempt in range(3):
            codec_micro = recipe["codec_micro"] // (2**attempt)
            flow_micro = 64 // (2**attempt)
            name = f"{self.corpus}_a4p5_train"
            overrides = [
                "method.cache_shards=64",
                "method.preload_poses=true",
                "method.codec.train.updates=30000",
                "method.codec.train.batch=64",
                f"method.codec.train.microbatch={codec_micro}",
                "method.codec.loss.fk_chunk=2048",
                "method.duration.train.updates=8000",
                "method.duration.train.batch=128",
                "method.flow.train.batch=64",
                f"method.flow.train.microbatch={flow_micro}",
                f"method.flow.train.updates={recipe['flow']}",
                "method.flow.train.patience=4",
                "method.flow.train.eval_every=2000",
                "method.sample.steps=5",
                "method.sample.cfg=1.0",
            ]
            parent = Path.cwd() / "outputs/runs" / name / "motion_alignment"
            previous = sorted(parent.glob("seed0_*"), reverse=True)
            for run in previous:
                selected = run / "checkpoints/codec_selected.pt"
                if selected.is_file():
                    overrides.append(f"method.init_codec={selected}")
                    break
            for run in previous:
                duration = run / "checkpoints/duration_best.pt"
                history = run / "metrics_history.jsonl"
                if (
                    duration.exists()
                    and history.exists()
                    and any(
                        "duration/val_macro_mae_frames" in line and '"step": 8000,' in line
                        for line in history.read_text().splitlines()
                    )
                ):
                    overrides.append(f"method.init_duration={duration}")
                    break
            stage = f"train_{attempt}"
            try:
                self.command(
                    stage,
                    "methods.motion_alignment",
                    "train",
                    "--preset",
                    "A4",
                    "--budget",
                    "full",
                    "--data",
                    self.dataset,
                    "--seed",
                    0,
                    "--name",
                    name,
                    "--teacher-cache",
                    self.folder / "cache",
                    "--device",
                    "cuda",
                    *overrides,
                )
            except subprocess.CalledProcessError:
                text = (
                    (self.folder / (stage + ".log")).read_text().lower().rsplit("run dir:", 1)[-1]
                )
                if attempt == 2 or "out of memory" not in text:
                    raise
                self.status("retry_smaller_microbatch", attempt=attempt + 1)
                continue
            candidates = set(parent.glob("seed0_*")) - set(previous)
            if len(candidates) != 1:
                raise ValueError("Expected one new training run")
            run = candidates.pop()
            if not (run / "checkpoints/model.pt").is_file():
                raise FileNotFoundError("A4 training checkpoint")
            target.symlink_to(run, target_is_directory=True)
            return

    def one(self, corpus, recipe):
        self.corpus = corpus
        self.dataset = DATASETS[corpus][0]
        self.folder = self.root / corpus
        d = self.folder
        d.mkdir(exist_ok=True)
        self.cache(recipe)
        self.train(recipe)
        planner = d / "planner.pt"
        if not planner.exists():
            self.command(
                "planner",
                EXPT + "fit_planner",
                d / "a4",
                "--out",
                d / "pending.pt",
                "--updates",
                recipe["planner"],
                "--batch",
                48,
                "--eval-every",
                250,
            )
            (d / "pending.pt").replace(planner)
        combined = d / "combined"
        if not combined.exists():
            temp = d / ("bundle_" + str(time.time_ns()))
            self.command(
                "bundle",
                EXPT + "bundle",
                d / "a4",
                "--out",
                temp,
                "--planner",
                planner,
                "--strength",
                0.7,
                "--radius",
                10,
                "--steps",
                5,
            )
            temp.rename(combined)
        for split in ["val", "test"]:
            self.stage = split
            result = d / split / "summary.json"
            if not result.exists():
                if result.parent.exists():
                    raise RuntimeError(
                        f"Review incomplete {split} evaluation at {result.parent} before retrying"
                    )
                if split == "test":
                    validate_summary(d, corpus, "val", self.commit)
                self.command(
                    split,
                    EXPT + "eval_frozen",
                    "--pair",
                    d,
                    "--corpus",
                    corpus,
                    "--split",
                    split,
                    "--workspace",
                    self.workspace,
                    "--out",
                    result.parent,
                )
            row = validate_summary(d, corpus, split, self.commit)
            self.rows.append(row)
            report(self.root, self.rows)
            self.status("verified", split=split, n=row["n"])

    def run(self):
        if git_info()["dirty"] or not self.commit:
            raise RuntimeError("A clean evaluation checkout is required")
        write(
            self.root / "plan.json",
            dict(
                commit=self.commit,
                seed=0,
                recipes=RECIPES,
                order=list(RECIPES),
                steps=5,
                cfg=1,
                alpha=0.7,
                radius=10,
            ),
        )
        for corpus, recipe in RECIPES.items():
            self.one(corpus, recipe)
        if len(self.rows) != 4:
            raise RuntimeError("Missing splits")
        self.status("complete", report=str(self.root / "report.md"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--precompute-unit")
    args = parser.parse_args()
    queue = Queue(args)
    with (queue.root / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            queue.run()
        except Exception as exc:
            traceback.print_exc()
            queue.status("failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
