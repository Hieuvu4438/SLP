"""SSL_SLP R1/R2 transfer (protocol 07 §10.3-§10.4) as study configs for the R1/R2 package.

R1 keeps the frame encoder, predictor, codec and flow of SSL_SLP and changes only the mask
policy; R2 swaps the encoder.  Their training lives in ``methods/multimask_signrae`` (the repo
forbids cross-method imports), so the transfer is a *data* handoff: this module reads the locked
affinity_v3 decision and writes study YAMLs in that package's own format, plus a provenance
JSON.  Nothing here imports the other method; ``tests/`` checks the overlays resolve there.

Candidates (07 §10.3 "start native R0N, R1 with J-based or selected structured mixture,
matched baseline control"):

* R1: ``J-only`` (reference), ``R0N_TRAJ`` (native whole-trajectory bridge), ``R-only``
  (non-semantic baseline), the selected policy, its rung-A best constituent and its measured
  parents (needed for any transfer claim).
* R2: ``J-only``, the selected policy and its best constituent (independent pilot; R2 vs R1
  conflates architecture, so causal mask tests stay within R2).

Core affinities are never transplanted: the overlay asks the R1/R2 study to repeat its own
gradient/proxy audit on the frame model.
"""

import copy
import json
from pathlib import Path

import yaml

from ..soke_eval import sha256, write_json

FAMILY_MAP = {"J": "J", "H": "H", "C_h": "C_hand", "W": "W", "T": "T", "R": "R"}
NATIVE = {"J-only": {"J": 100.0}, "R-only": {"R": 100.0}}
LEGACY = ("R0N_TRAJ",)  # native whole-trajectory bridge of the R1 package, passed through
PARITY_NOTES = {
    "C_hand": "multimask_signrae samples the C_hand gap start uniformly in [0, k-n] (context may"
              " be one-sided); affinity_v3 C_h keeps hand context before and after the gap."
              " Audit or align before claiming geometry parity.",
}


def signrae_weights(weights):
    """Map affinity_v3 family weights to the R1 sampler's names; refuse unsupported families."""
    missing = sorted(set(weights) - set(FAMILY_MAP))
    if missing:
        raise ValueError(f"No R1/R2 sampler for families {missing}; transfer core families only")
    return {FAMILY_MAP[f]: float(w) for f, w in weights.items()}


def signrae_name(candidate):
    return candidate if candidate in NATIVE or candidate in LEGACY else f"AFF-{candidate}"


def selection(final_lock, rung_a):
    """Selected policy and its matched controls from the dev-only lock and rung A."""
    winner = final_lock.get("winner")
    groups = {g["candidate"]: g for g in rung_a["groups"]}
    if winner is None:
        rows = rung_a["candidates"]
        feasible = [n for n, r in rows.items() if r.get("score") is not None and not r["issues"]
                    and n in groups]
        if not feasible:
            raise ValueError("No locked winner and no feasible core group to transfer")
        winner = min(feasible, key=lambda n: (rows[n]["score"], n))
        status = "no demonstrated Method C winner; best observed rung-A group transferred"
    else:
        status = "Method C dev-locked winner"
    group = groups.get(winner, {})
    best = group.get("best_constituent")
    parents = [m["parent"] for m in (group.get("marginal") or {}).values() if m.get("parent")]
    return winner, best, list(dict.fromkeys(parents)), status


def overlay(base, candidates, weights, *, protected, label):
    cfg = copy.deepcopy(base)
    names = [signrae_name(c) for c in candidates]
    cfg["candidates"] = list(dict.fromkeys(names))
    custom = dict(cfg.get("custom_policies") or {})
    for c in candidates:
        if c in NATIVE or c in LEGACY or c not in weights:
            continue
        custom[signrae_name(c)] = signrae_weights(weights[c])
    cfg["custom_policies"] = custom
    cfg["protected"] = list(dict.fromkeys(signrae_name(c) for c in protected))
    cfg["reference"] = "J-only"
    cfg["study"] = f"{base.get('study', 'signrae')}_{label}"
    return cfg


def export(output, seed, base_r1, base_r2, destination, resolve):
    """Write ``r1_affinity.yaml``, ``r2_affinity.yaml`` and ``transfer_provenance.json``."""
    output, destination = Path(output), Path(destination)
    lock_path = output / "final_lock.json"
    rung_path = output / f"seed{seed}" / "rung_A.json"
    final_lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    rung_a = json.loads(rung_path.read_text())
    winner, best, parents, status = selection(final_lock, rung_a)
    names = [n for n in (winner, best, *parents) if n]
    weights = {n: resolve(n) for n in names}
    used = sorted({FAMILY_MAP[f] for w in weights.values() for f in w if f in FAMILY_MAP})
    r1 = overlay(yaml.safe_load(Path(base_r1).read_text()),
                 ["J-only", "R0N_TRAJ", "R-only", *names], weights,
                 protected=["J-only", winner, *([best] if best else [])], label="affinity_r1")
    r1["candidates"].insert(1, r1["candidates"].pop(r1["candidates"].index("R0N_TRAJ")))
    r2 = overlay(yaml.safe_load(Path(base_r2).read_text()),
                 ["J-only", winner, *([best] if best else [])], weights,
                 protected=["J-only", winner], label="affinity_r2")
    destination.mkdir(parents=True, exist_ok=True)
    header = ("# Generated by affinity_v3 signrae_export (07 §10.3-10.4). R1 changes only the mask\n"
              "# policy; repeat the gradient/proxy audit on the frame model (no transplanted\n"
              "# affinities). See transfer_provenance.json.\n")
    for name, cfg in (("r1_affinity.yaml", r1), ("r2_affinity.yaml", r2)):
        (destination / name).write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    provenance = {
        "status": status, "selected": winner, "best_constituent": best, "parents": parents,
        "affinity_v3_weights": weights,
        "family_map": FAMILY_MAP, "parity_notes": {f: PARITY_NOTES[f] for f in used
                                                   if f in PARITY_NOTES},
        "final_lock_sha256": sha256(lock_path) if lock_path.exists() else None,
        "rung_A_sha256": sha256(rung_path),
        "base_configs": {"r1": str(base_r1), "r2": str(base_r2)},
        "rules": ["R1: same frame encoder/predictor/codec/flow; only the mask policy changes",
                  "pose+velocity inputs: hide v_t when x_t or x_{t-1} is hidden or invalid",
                  "repeat gradient/proxy audit on the frame model; core ranks are not reused",
                  "R2 conclusions stay within R2 (architecture differs from R1)"]}
    write_json(destination / "transfer_provenance.json", provenance)
    return provenance
