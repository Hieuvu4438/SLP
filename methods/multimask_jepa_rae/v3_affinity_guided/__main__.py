"""Affinity-guided multi-mask study (protocol 07): run stages, list policies, locked test.

    python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until audit
    python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until reference
    python -m methods.multimask_jepa_rae.affinity_v3 run --output OUT --until A|B|C|D
    python -m methods.multimask_jepa_rae.affinity_v3 track --output OUT --name rmatch|...|all
    python -m methods.multimask_jepa_rae.affinity_v3 export-signrae --output OUT --dest DIR
    python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage plan|r1|r1-audit
    python -m methods.multimask_jepa_rae.affinity_v3 ssl --output OUT --stage r2-compat|r2|report
    python -m methods.multimask_jepa_rae.affinity_v3 policies [--background H-C_h-T]
    python -m methods.multimask_jepa_rae.affinity_v3 test --output OUT --seed 17 --candidate X

``test`` only scores a checkpoint listed in ``final_lock.json`` (written after D from
development data only) and reuses the v2 sealed evaluation and access log.
"""

import argparse
import fcntl
import json
from pathlib import Path

import torch

from ..soke_eval import PHOENIX_RAW, SOKE_ROOT
from ..v2_controlled_native25.__main__ import locked_test
from ..v2_controlled_native25.data import DEFAULT_PACKED
from . import families as fam
from . import ssl_transfer
from .signrae_export import export
from .study import AffinityStudy, config, extension_policies, resolve
from .track_runs import TRACKS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    exhaustive = sub.add_parser("exhaustive", help="Protocol 08 exhaustive multi-fidelity study")
    exhaustive.add_argument("--config", type=Path)
    exhaustive.add_argument("--until", choices=["audit", "reference", "calibration", "forks",
                                                "L1", "L2", "L3", "L4", "L5"], default="L5")
    exhaustive.add_argument("--csl-fps", type=float, help="Verified CSL source cadence")
    exhaustive.add_argument("--retry-failed", action="store_true")
    track = sub.add_parser("track", help="Conditional §5.3/§6.3/§7.3/§8/§10 tracks after rung A")
    track.add_argument("--config", type=Path)
    track.add_argument("--name", choices=[*TRACKS, "all"], required=True)
    track.add_argument("--csl-fps", type=float, help="Verified CSL source cadence; union only")
    test = sub.add_parser("test")
    signrae = sub.add_parser("export-signrae", help="R1/R2 study configs from the lock (§10.3)")
    signrae.add_argument("--output", type=Path, required=True, help="Study directory")
    signrae.add_argument("--config", type=Path)
    signrae.add_argument("--dest", type=Path, required=True)
    signrae.add_argument("--r1-base", type=Path,
                         default=Path("methods/multimask_signrae/configs/study_r1_phoenix.yaml"))
    signrae.add_argument("--r2-base", type=Path,
                         default=Path("methods/multimask_signrae/configs/study_r2_joint_time.yaml"))
    ssl = sub.add_parser("ssl", help="SSL_SLP R1/R2 transfer runs (§10.3-§10.4), dev only")
    ssl.add_argument("--stage", required=True,
                     choices=["plan", "r1", "r1-audit", "r2-compat", "r2", "report"])
    ssl.add_argument("--arm", help="One arm of the plan (default: every arm in order)")
    ssl.add_argument("--track", choices=ssl_transfer.TRACKS, help="For --stage report")
    ssl.add_argument("--teacher", type=Path, help="R2: explicit core SSL snapshot for --arm")
    ssl.add_argument("--ssl-config", type=Path, help="Override of ssl_slp/config.yaml")
    ssl.add_argument("--stats", type=Path, default=SOKE_ROOT / "deps" / "stats")
    ssl.add_argument("--config", type=Path, help="affinity_v3 study config (seed, draws, eta)")
    ssl.add_argument("--csl-fps", type=float, help="Verified CSL source cadence; union only")
    listing = sub.add_parser("policies", help="Print candidate weights (no data access)")
    listing.add_argument("--config", type=Path)
    listing.add_argument("--background", help="Core background for matched extension rows (§8)")
    listing.add_argument("--exhaustive", action="store_true", help="List protocol 08 policies")
    run.add_argument("--config", type=Path)
    run.add_argument("--until", choices=["audit", "reference", "A", "B", "C", "D"], default="A")
    run.add_argument("--csl-fps", type=float, help="Verified CSL source cadence; union only")
    for p in (run, track, test, ssl, exhaustive):
        p.add_argument("--output", type=Path, required=True, help="Study directory")
        p.add_argument("--device")
        p.add_argument("--soke-root", type=Path, default=SOKE_ROOT)
        p.add_argument("--raw-root", type=Path, default=PHOENIX_RAW)
        p.add_argument("--packed", type=Path, default=DEFAULT_PACKED)
        p.add_argument("--cpu-threads", type=int, default=4)
    test.add_argument("--seed", type=int, required=True)
    test.add_argument("--candidate", required=True)
    args = parser.parse_args(argv)
    if args.action == "export-signrae":
        cfg = config(args.config)
        report = export(args.output, cfg["seed"], args.r1_base, args.r2_base, args.dest,
                        lambda name: resolve(name, cfg))
        print(json.dumps(report, indent=2))
        return
    if args.action == "policies":
        if args.exhaustive:
            from ..v4_exhaustive_search.exhaustive import exhaustive_config, registry

            cfg = exhaustive_config(args.config)
            print(json.dumps(registry(cfg["exhaustive"]["extended8"]), indent=2))
            return
        cfg = config(args.config)
        report = {"core": fam.registry(cfg["custom_policies"])}
        if args.background:
            report["extensions"] = extension_policies(args.background, cfg)
        print(json.dumps(report, indent=2))
        return
    torch.set_num_threads(args.cpu_threads)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"A worker already owns {args.output}") from error
        if args.action == "run":
            report = AffinityStudy(args).execute(args.until)
        elif args.action == "exhaustive":
            from ..v4_exhaustive_search.exhaustive import ExhaustiveStudy

            report = ExhaustiveStudy(args).execute(args.until, retry_failed=args.retry_failed)
        elif args.action == "ssl":
            if args.arm and args.stage not in ("r1", "r2"):
                raise SystemExit("--arm applies to r1/r2")
            cfg = config(args.config)

            def core_study():
                study = AffinityStudy(args)
                study.prepare(cfg["seed"])  # cached A0 assets; no training
                return study

            report = ssl_transfer.execute(args, cfg, core_study)
        elif args.action == "track":
            study = AffinityStudy(args)
            study.execute("A")  # cached core reports; computes nothing already done
            report = study.track(args.name)
        else:
            report = locked_test(args)
    print(json.dumps(report, indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
