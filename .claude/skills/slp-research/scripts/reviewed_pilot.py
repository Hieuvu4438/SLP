"""Tab 0 only: freeze a validation plan and dispatch exactly one job through its existing runner."""
import fcntl
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml


CORPORA = {"phoenix": "phoenix_smplx", "csl": "csl_smplx", "how2sign": "how2sign_smplx_soke"}
TEXT = ("id", "method", "corpus", "control", "evidence", "hypothesis", "alternative",
        "discriminator", "stop_if", "render_risk")
DESIGN = {"question", "intuition", "core_change", "closest_work", "novelty", "simple_control", "decisive_ablation"}
FIELDS = {*TEXT, "design", "seed", "panel_seed", "per_bin", "gpu_hours", "min_gain", "overrides"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def plan_job(plan):
    require(isinstance(plan, dict) and set(plan) - {"purpose"} == FIELDS,
            f"Expected these fields and optional purpose: {sorted(FIELDS)}")
    purpose = plan.get("purpose", "candidate")
    require(purpose in ("candidate", "ablation", "baseline"), "Unknown purpose")
    for key in TEXT:
        require(isinstance(plan[key], str) and plan[key].strip(), f"Missing {key}")
    design = plan["design"]
    require(isinstance(design, dict) and set(design) == DESIGN, f"Expected design fields: {sorted(DESIGN)}")
    for key in DESIGN:
        require(isinstance(design[key], str) and design[key].strip(), f"Missing design.{key}")
    require(design["core_change"].strip() != design["simple_control"].strip(),
            "Identify the mechanism that differs from the simple control")
    for key in ("seed", "panel_seed", "per_bin"):
        require(type(plan[key]) is int and plan[key] >= (1 if key == "per_bin" else 0), f"Invalid {key}")
    require(plan["hypothesis"].strip() != plan["alternative"].strip(), "Give competing explanations")
    require(number(plan["gpu_hours"]) and plan["gpu_hours"] > 0, "Estimate GPU hours")
    name, method, corpus = plan["id"], plan["method"], plan["corpus"]
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name), "Invalid pilot ID")
    require(re.fullmatch(r"[a-z][a-z0-9_]*", method), "Invalid method folder")
    require(corpus in CORPORA, "Unknown corpus")
    require(method not in ("sign_residual_flow", "decide_average_transport", "coupled_transport", "pseudo_gt"),
            "Preserve frozen and parked methods and other sessions")
    gains = plan["min_gain"]
    if purpose == "baseline":
        require(gains is None, "An unpaired baseline is for calibration only. Set min_gain: null")
    else:
        require(isinstance(gains, dict) and set(gains) == {"body", "hands", "siclip"}
                and all(number(v) for v in gains.values()) and max(gains.values()) > 0,
                "Specify signed minimum gains for body, hands and siclip, at least one positive")
    overrides = plan["overrides"]
    require(isinstance(overrides, list) and all(isinstance(x, str) and
            re.fullmatch(r"method(?:\.[a-zA-Z0-9_]+)+=.+", x) for x in overrides),
            "Only method.* overrides permitted")
    require(len({s.split("=", 1)[0] for s in overrides}) == len(overrides), "Duplicate overrides")
    args = ["scripts/run.py", "--method", method, "--data", CORPORA[corpus],
            "--name", name, "--seeds", str(plan["seed"]), "--split", "val", *overrides]
    return dict(name=name, corpus=corpus, args=args)


def check_control(plan):
    from check_val import inspect_run
    from panel import select, validation

    corpus = plan["corpus"]
    dev = validation(corpus)
    ids = [x["name"] for x in dev.inputs]
    data = yaml.safe_load((Path("configs/data") / (CORPORA[corpus] + ".yaml")).read_text())["data"]
    row, _ = inspect_run(Path(plan["control"]), corpus, ids, data)
    if plan.get("purpose") != "baseline":
        require(row["seed"] == plan["seed"], "Control must have the same run seed")
    lengths = [len(x) for x in dev.targets]
    sample = select(lengths, plan["panel_seed"], plan["per_bin"])
    return dict(control=row, panel=[ids[i] for _, i, _ in sample])


def save_json(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def lab_snapshot(root):
    """Capture the actual discussion available at launch, including incomplete reviews."""
    lab = root / "docs/slp_research/lab"
    if not (lab / "ACTIVE").is_file():
        return None
    active = (lab / "ACTIVE").read_text().strip()
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", active), "Invalid ACTIVE round name")
    folder = lab / active
    files = {}
    for name in ("BRIEF", "claude/brief", "agy/first", "agy/review", "claude/reply", "agy/check"):
        doc = folder / (name + ".md")
        if doc.is_file() and doc.resolve().is_relative_to(lab.resolve()):
            files[name] = doc.read_text()
    return {"round": active, "messages": files}


def dispatch(runner, plan, launch):
    job = plan_job(plan)
    name, root, here = job["name"], runner.ROOT, runner.HERE
    require(Path.cwd() == root, "Start in the SLP repository root")
    require((root / "methods" / plan["method"] / "config.yaml").is_file(), "Check method configuration")
    source = (root / plan["evidence"]).resolve()
    require(source.is_relative_to(root) and source.suffix == ".md" and source.read_text().strip(),
            "Link the local review with measured evidence, sources, confounds and design")
    jobs, state = runner.read(runner.JOBS), runner.status()
    require(not any(j["name"] == name for j in jobs) and name not in state, "Use a fresh ID")
    require(not (root / "outputs/runs" / name).exists(), "Experiment already exists")
    require(all(state.get(j["name"]) in ("done", "failed") for j in jobs), "Resolve unfinished jobs before launch")
    for old in (here / "reviews").glob("*/plan.json"):
        decision = old.with_name("decision.md")
        require(decision.is_file() and decision.read_text().strip(), f"Record prior decision in {decision}")
    # panel.py runs its checks on CPU. Do not leak its process-local device
    # setting to the training subprocess or override the user's GPU allocation.
    device = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        snapshot = check_control(plan)
    finally:
        if device is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = device
    snapshot["lab"] = lab_snapshot(root)
    if snapshot["lab"]:
        print("Lab round:", snapshot["lab"]["round"], "| Available:", sorted(snapshot["lab"]["messages"]))
    print("Purpose:", plan.get("purpose", "candidate"))
    print("One validation job:", json.dumps(job, ensure_ascii=False), flush=True)
    print("Panel size:", len(snapshot["panel"]), "| Budget (GPU h):", plan["gpu_hours"], flush=True)
    if not launch:
        if (here / "STOP").exists():
            print("STOP is present. Review before releasing this hold.")
        return 0
    require(not (here / "STOP").exists(), "STOP is present. Leave the queue parked until the review is complete.")
    folder = here / "reviews" / name
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / "plan.json", dict(at=datetime.now().astimezone().isoformat(), plan=plan, job=job, **snapshot))
    shutil.copyfile(source, folder / "review.md")
    shutil.copyfile(root / "methods" / plan["method"] / "config.yaml", folder / "method.yaml")
    with runner.JOBS.open("a") as q:
        q.write(json.dumps(job, ensure_ascii=False) + "\n")
    # Never loop over the queue. Even a successful child requires a new decision.
    return 0 if runner.one(job) else 1


def screen(runner, name):
    """Report a numerical miss, never promote an architecture from scores alone."""
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name), "Invalid pilot ID")
    folder = runner.HERE / "reviews" / name
    frozen = json.loads((folder / "plan.json").read_text())
    plan = frozen["plan"]
    purpose = plan.get("purpose", "candidate")
    require(purpose != "baseline", "Baseline only. No paired claim or promotion. Compare in a matched candidate run.")
    report = json.loads((folder / "comparison.json").read_text())
    require(plan["id"] == name and report["split"] == "val" and report["corpus"] == plan["corpus"],
            "Unexpected comparison")
    require(len(report["rows"]) == 2, "Compare just the control and the pilot")
    control, trial = report["rows"]
    final = [r for r in runner.read(runner.STATE) if r["name"] == name]
    require(final and final[-1]["status"] == "done" and Path(final[-1]["run"]).resolve() == Path(trial["run"]).resolve(),
            "Comparison does not match the successful job")
    require(control["pose_sha256"] == frozen["control"]["pose_sha256"] and
            trial["pose_sha256"] != control["pose_sha256"] and trial["seed"] == control["seed"] == plan["seed"],
            "Wrong control, seed or duplicate output")
    outcomes = {}
    if purpose == "ablation":
        print("Ablation: testing the advantage of the full control over the retrained reduced variant.")
    for key, metric, sign in (("body", "soke_dtw_jpe_body", -1), ("hands", "soke_dtw_jpe_hand", -1),
                              ("siclip", "siclip_r1", 1)):
        gain = sign * (trial[metric] - control[metric])
        if purpose == "ablation":
            gain = -gain
        require(number(gain), "Non-finite score")
        threshold = plan["min_gain"][key]
        outcomes[key] = gain >= threshold
        print(f"{key}: gain {gain:+.5f}, minimum {threshold:+.5f}, {'met' if outcomes[key] else 'miss'}")
    if purpose == "ablation":
        print("Contrast only. Do not promote the reduced variant from this screen.")
        return 0 if all(outcomes.values()) else 1
    if not all(outcomes.values()):
        print("Do not expand. Record the miss, check the cause and revisit the hypothesis.")
        return 1
    print("Numerical screen only. Review mechanism, uncertainty, lengths and blind clips before any expansion.")
    return 0


def main(runner, argv):
    if len(argv) != 2 or argv[0] not in ("check", "pilot", "screen"):
        print("No automatic queue. Use runner.py show | check PLAN.yaml | pilot PLAN.yaml | screen ID. "
              "See docs/slp_research/QUEUE.md.", file=sys.stderr)
        return 2
    try:
        if argv[0] == "screen":
            return screen(runner, argv[1])
        plan = yaml.safe_load(Path(argv[1]).read_text())
        if argv[0] == "check":
            return dispatch(runner, plan, False)
        with (runner.HERE / "runner.pid").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.seek(0)
            old = lock.read().strip()
            require(not old or not old.isdigit() or not Path(f"/proc/{old}").exists(), "Another runner is live")
            lock.truncate(0)
            lock.write(str(os.getpid()))
            lock.flush()
            try:
                return dispatch(runner, plan, True)
            finally:
                lock.truncate(0)
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Pilot held: {exc}", file=sys.stderr)
        return 2
