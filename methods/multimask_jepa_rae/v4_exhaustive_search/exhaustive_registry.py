"""Protocol 08 registry and exact sampling laws for registered policies."""

import numpy as np

from ..pose import PARTS
from ..v2_controlled_native25 import masks as v2masks
from ..v2_controlled_native25.audit import metadata_window, motion_tracks, observed_patches
from ..v3_affinity_guided import extensions, families as fam, mask_audit
from ..v3_affinity_guided.study import AffinityTrainer


EXTENDED = (*fam.CORE, "Mj", "KA", "KB")
FAST = {"FA0", "FI0", "FA", "FI", "FG", "FG0"}
LEGACY_FAMILIES = {*v2masks.FAMILIES, "C_hand"}
EXTENSION_ROWS = {
    "X01-U": dict(H=30, C=25, T=20, Uj=20, R=5),
    "X01-M": dict(H=30, C=25, T=20, Mj=20, R=5),
    "X02-U": dict(H=30, C=25, K0A=20, K0B=20, R=5),
    "X02-K": dict(H=30, C=25, KA=20, KB=20, R=5),
    "X03-A": dict(H=30, C=25, KA=40, R=5),
    "X03-B": dict(H=30, C=25, KB=40, R=5),
    "X03-UA": dict(H=30, C=25, K0A=40, R=5),
    "X03-UB": dict(H=30, C=25, K0B=40, R=5),
    "X04-C": dict(H=30, Cs=25, T=40, R=5),
    "X04-C0": dict(H=30, Cs0=25, T=40, R=5),
    "X04-L": dict(H=30, Cl=25, T=40, R=5),
    "X05-G0": dict(H=20, C=25, T=30, G0=20, R=5),
    "X05-G": dict(H=20, C=25, T=30, Gnear=20, R=5),
    "X06-F0": dict(H=30, C=25, FA0=20, FI0=20, R=5),
    "X06-F": dict(H=30, C=25, FA=20, FI=20, R=5),
    "X07-Gap": dict(H=30, C=25, FA=20, FI=10, FG=10, R=5),
    "X07-Gap0": dict(H=30, C=25, FA=20, FI=10, FG0=10, R=5),
    "X08-00": dict(H=30, C=25, K0A=10, K0B=10, Uj=20, R=5),
    "X08-10": dict(H=30, C=25, KA=10, KB=10, Uj=20, R=5),
    "X08-01": dict(H=30, C=25, K0A=10, K0B=10, Mj=20, R=5),
    "X08-11": dict(H=30, C=25, KA=10, KB=10, Mj=20, R=5),
    "X09": dict(Cs=25, Mj=25, Gnear=25, KA=12.5, KB=12.5),
    "X09-R5": dict(Cs=23.75, Mj=23.75, Gnear=23.75, KA=11.875, KB=11.875, R=5),
    "X01-U-J": dict(J=55, T=20, Uj=20, R=5),
    "X01-M-J": dict(J=55, T=20, Mj=20, R=5),
    "X02-U-J": dict(J=55, K0A=20, K0B=20, R=5),
    "X02-K-J": dict(J=55, KA=20, KB=20, R=5),
}


def registry(extended):
    rows = {}

    def add(name, requested, scope, legacy=False):
        if not np.isclose(sum(requested.values()), 100) or name in rows:
            raise ValueError(f"Invalid or duplicate policy {name}")
        law = {f"v2:{f}" if legacy and f in LEGACY_FAMILIES else f: p
               for f, p in requested.items()}
        reason = ("Requires verified FAST alignment, licensing and overlap"
                  if FAST.intersection(requested) else None)
        rows[name] = {"id": name, "scope": scope, "requested_weights_pct": requested,
                      "sampling_law": law, "policy_sha256": fam.weights_hash(law),
                      "eligibility": "BLOCKED" if reason else "eligible", "reason": reason,
                      "placement": "train-calibrated kinematic proxy (heuristic events)"
                      if set(requested) & {"S", "B", "S0", "B0", "E(T)"} else None}

    for name, weights in fam.registry().items():
        add(name, weights, "core")
    for name in (*(f"C{i}" for i in range(9)), "J95", "T95", "Hs-F-W-T", "H-C_hand-W-T",
                 "J-Hs"):
        add(name, v2masks.policy(name), "legacy", legacy=True)
    for name, weights in {"Legacy-Hs-only": {"Hs": 100}, "Legacy-F-only": {"F": 100},
                          "Legacy-C-only": {"C": 100}, "Legacy-Hs-F": {"Hs": 50, "F": 50}}.items():
        add(name, weights, "legacy", legacy=True)
    for name, weights in EXTENSION_ROWS.items():
        add(name, weights, "extension", legacy=True)
    for f in ("Cs", "Cs0", "Cl", "Uj", "Mj", "KA", "KB", "K0A", "K0B", "G0", "Gnear",
              "S", "S0", "B", "B0", "E(T)", *sorted(FAST)):
        add(f"Primitive-{f}", {f: 100}, "primitive", legacy=True)
    if extended:
        for group in fam.core_subsets(primitives=EXTENDED):
            name = fam.candidate_id(group)
            if name not in rows:
                add(name, fam.equal_mixture(group), "extended8")
        add("REF8", fam.equal_mixture(EXTENDED), "reference")
    return rows


class ExhaustiveTrainer(AffinityTrainer):
    """Apply core, original v2 and file06 laws with the same data/optimizer contract."""

    def draw_family(self, observed, family, key, item, source):
        patch, fps = self.hp["patch"], item["nominal_fps"]
        if family.startswith("v2:") or family == "Cl":
            primitive = "C_hand" if family == "Cl" else family.removeprefix("v2:")
            events, energy = (), None
            if primitive in {"S", "B", "S0", "B0", "E(T)"}:
                clip_key = item["v2_key"]
                if clip_key not in self.tracks:
                    x, a, _ = source.sample(source.lookup[clip_key], "events")
                    self.tracks[clip_key] = motion_tracks(self, x, a)
                events, energy, _ = metadata_window(
                    self.tracks[clip_key], item, patch,
                    self.legacy_audit["thresholds"].get(item["src"]))
            draw = v2masks.sample(observed, {primitive: 100}, key=key, fps=fps, patch=patch,
                                  events=events, energy=energy, bank=self.legacy_audit["banks"])
            draw.requested = family
            if family == "Cl" and not draw.fallback:
                draw.effective = "Cl"
            return draw
        if family == "Cs0":
            return self.draw_cs0(observed, key, fps, patch)
        return fam.sample_family(observed, family, key=key, fps=fps, patch=patch,
                                 bank=self.r_bank, part_matched=family == "R",
                                 sidecar=self.sidecar_for(item), extensions=self.extension_options)

    def draw_cs0(self, observed, key, fps, patch):
        last = None
        for attempt in range(10):
            template = extensions.short_cam(observed, v2masks.rng_for(*key, "Cs", attempt), fps, patch)
            if template is None:
                continue
            hidden, span = template
            start = int(np.flatnonzero(hidden.any(1))[0])
            rng = v2masks.rng_for(*key, "Cs0-placement", attempt)
            left = int(rng.integers(7, 9))
            joints = np.concatenate([rng.choice(v2masks.JOINTS[p], n, replace=False)
                                     for p, n in zip(PARTS[1:], (left, 15 - left), strict=True)])
            last = v2masks.block(len(observed), start, span, joints)
            valid = (last & observed).sum() >= .8 * last.sum()
            if valid and v2masks.legal(last, observed, "Cs0") and \
                    fam.both_sides_visible(last, observed, joints):
                return fam.Draw(last, "Cs0", "Cs0", False, span, attempt + 1)
        return fam._fallback(observed, last, key, "Cs0")

    def draw_policy(self, observed, weights, key, item, source):
        rng = v2masks.rng_for(*key, "family")
        family = str(rng.choice(list(weights), p=np.asarray(list(weights.values())) / 100))
        return self.draw_family(observed, family, key, item, source)

    def masks(self, cpu, source, weights, totals=None, *, fixed=False):
        if fixed or set(weights) <= set(fam.ORDER):
            return super().masks(cpu, source, weights, totals, fixed=fixed)
        visible = cpu.available.clone()
        patch = self.hp["patch"]
        drawn = []
        for row, item in enumerate(cpu.items):
            n = int(cpu.lengths[row])
            observed = observed_patches(cpu.available[row, :n], patch)
            key = (self.seed, item["draw"], item["v2_key"], item["crop_offset"])
            draw = self.draw_policy(observed, weights, key, item, source)
            visible[row, :n] &= ~visible.new_tensor(draw.hidden.repeat(patch, axis=0)[:n])
            drawn.append((item["src"], draw.requested))
            if totals is not None:
                rec, _ = mask_audit.record(draw, observed, fps=item["nominal_fps"], patch=patch)
                tag = f"{item['src']}/{draw.requested}"
                for metric in ("fallback", "ratio", "target_slots", "max_span_seconds"):
                    totals.add(f"{tag}/{metric}", float(rec[metric]))
                totals.add(f"{tag}/effective/{draw.effective}", 1.)
        return visible.to(self.device), drawn
