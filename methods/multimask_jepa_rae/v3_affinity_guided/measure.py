"""Per-family gradients, Gram matrices and TAG lookahead at frozen checkpoints (07 §4.1-§4.5).

Measured parameters: the online encoder only (stem, embeddings, all blocks, final norm).  The
shared predictor and the EMA teacher are fixed; teacher targets are computed once per batch in
FP32 and reused for every family and every virtual update (V-JEPA style).  Gradients are taken
with ``torch.autograd.grad`` (no ``.grad`` pollution), flattened in a fixed parameter order
(unused parameters contribute zeros at fixed positions) and kept on CPU in FP32; Gram matrices
are accumulated in FP64.  Virtual updates use ``torch.func.functional_call`` on shifted
parameter copies: the model, optimizer, EMA, RNG streams and buffers are never mutated, which is
asserted through a state hash, ``.grad`` checks and a forked RNG.
"""

import hashlib
import math
from collections import OrderedDict
from contextlib import contextmanager

from types import SimpleNamespace

import numpy as np
import torch
from torch.func import functional_call
from torch import nn
from torch.nn import functional as F

from ..data import Batch, collate
from ..encoder import patch_views
from ..jepa import gather
from ..pose import PART_IDS, part_per_sample, weight_mean
from ..v2_controlled_native25.audit import observed_patches
from ..v2_controlled_native25.data import cohort
from ..v2_controlled_native25.masks import rng_for
from .affinity import jsonable
from .families import sample_family


def layer_of(name):
    if name.startswith("predictor."):
        return "predictor"
    name = name.removeprefix("online.").removeprefix("encoder.")
    if name.startswith("stack.blocks."):
        return "block" + name.split(".")[2]
    if name.startswith("stack.norm"):
        return "final_norm"
    return "stem"


class Layout:
    """Fixed ordering of the measured parameters and their flattened slices."""

    def __init__(self, module):
        self.params = OrderedDict((n, p) for n, p in module.named_parameters() if p.requires_grad)
        if not self.params:
            raise ValueError("No trainable encoder parameters to measure")
        self.slices, offset = OrderedDict(), 0
        for name, p in self.params.items():
            self.slices[name] = slice(offset, offset + p.numel())
            offset += p.numel()
        self.size = offset
        self.layers = OrderedDict()
        for name, s in self.slices.items():
            self.layers.setdefault(layer_of(name), []).append(s)

    def flatten(self, grads, device="cpu"):
        flat = torch.zeros(self.size, dtype=torch.float32, device=device)
        unused = []
        for (name, _), g in zip(self.params.items(), grads, strict=True):
            if g is None:
                unused.append(name)
            else:
                flat[self.slices[name]] = g.detach().float().reshape(-1).to(device)
        return flat, unused

    def shifted(self, delta):
        """Parameter dict ``theta + delta`` for ``functional_call`` (no in-place change)."""
        return {name: p.detach() + delta[self.slices[name]].to(p.device, p.dtype).view_as(p)
                for name, p in self.params.items()}

    def gram(self, A, B=None):
        """FP64 inner products, total and per layer: ``A @ B.T``."""
        B = A if B is None else B
        total = (A.double() @ B.double().T).cpu().numpy()
        layers = {}
        for layer, slices in self.layers.items():
            value = sum(A[:, s].double() @ B[:, s].double().T for s in slices)
            layers[layer] = value.cpu().numpy()
        return total, layers


def state_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()
                 if value.dtype != torch.bool else value.cpu().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def frozen_measurement(model):
    """Eval mode (no dropout), FP32, forked RNG; assert no state, buffer or .grad change."""
    training = model.training
    before = state_hash(model)
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Measurement requires a model without accumulated .grad")
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == "cuda" else []
    model.eval()
    try:
        with torch.random.fork_rng(devices=devices), \
                torch.autocast(device.type, enabled=False):
            yield
    finally:
        model.train(training)
    if state_hash(model) != before:
        raise RuntimeError("Affinity measurement changed model parameters or buffers")
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Affinity measurement polluted .grad")


@torch.no_grad()
def teacher_targets(model, x, batch):
    """Clean EMA targets with the same non-affine LayerNorm as ``JEPA.forward``."""
    t = model.teacher(x, batch.available, batch.available, batch.valid).float()
    return F.layer_norm(t, (t.shape[-1],), eps=1e-6)


def jepa_loss(model, x, batch, visible, teacher, *, params=None):
    """``JEPA.forward`` loss with cached teacher targets and optional functional encoder params.

    Reduction is unchanged from v2: SmoothL1 mean over channels, per-sample mean over each
    nonempty part (equal part weight within a clip), then mean over samples with targets.
    """
    patch = model.online.patch
    available = batch.available
    target_frames = available & ~visible
    vp = patch_views(visible, patch).any(-1)
    tp = patch_views(target_frames, patch).any(-1) & ~vp
    t = patch_views(target_frames, patch)
    weights = patch_views(batch.confidence * target_frames, patch).sum(-1)
    weights = weights / t.sum(-1).clamp_min(1)
    args = (x, available, visible, batch.valid)
    online, predictor = split_params(params)
    h = model.online(*args) if online is None else functional_call(model.online, online, args)
    prediction, index, sample_mask = (model.predictor(h, vp, tp) if predictor is None else
                                      functional_call(model.predictor, predictor, (h, vp, tp)))
    reference = gather(teacher.flatten(1, 2), index)
    w = weights.flatten(1).gather(1, index) * sample_mask
    part = model.part_ids[index % len(PART_IDS)]
    wp = [w * (part == i) for i in range(3)]
    error = F.smooth_l1_loss(prediction.float(), reference, reduction="none").mean(-1)
    samples, active = part_per_sample([error] * 3, wp)
    return weight_mean(samples, active, 0)[0]


def split_params(params):
    """Encoder-only dicts use bare names; the encoder+predictor scope prefixes both."""
    if params is None:
        return None, None
    if not any(k.startswith(("online.", "predictor.")) for k in params):
        return params, None
    online = {k[7:]: v for k, v in params.items() if k.startswith("online.")}
    predictor = {k[10:]: v for k, v in params.items() if k.startswith("predictor.")}
    return online or None, predictor or None


def scope_module(model, scope):
    if scope == "encoder":
        return model.online
    if scope == "encoder+predictor":  # secondary audit (07 §4.1), shared predictor included
        return nn.ModuleDict({"online": model.online, "predictor": model.predictor})
    raise ValueError(f"Unknown measurement scope {scope}")


def take(batch, rows):
    idx = torch.as_tensor(rows, dtype=torch.long, device=batch.x.device)
    return Batch(batch.x[idx], batch.available[idx], batch.confidence[idx], batch.valid[idx],
                 [batch.items[i] for i in rows], batch.lengths[idx])


def build_bank(train, dev, *, batches, batch_size, crops, seed, label="affinity", span=None):
    """Fixed paired batches ``B`` (train) and ``B'`` (dev_screen), length-stratified alike.

    Per corpus, both pools are drawn with the hash-ranked length-stratified ``cohort`` and sorted
    by length, so batch ``b`` of ``B`` and ``B'`` cover the same length stratum.  Each batch has
    one crop length and fixed per-clip offsets.  When the dev pool is smaller than needed, its
    clips are reused in later batches with different crop offsets (repeated stratified draws).
    """
    span = span or (lambda c: len(c.indices))  # pass ``len(source.indices(c))`` for paired views
    out = []
    corpora = sorted({c.item["src"] for c in train})
    for corpus in corpora:
        need = batches * batch_size
        pools = {}
        for side, clips in (("B", train), ("V", dev)):
            rows = [c for c in clips if c.item["src"] == corpus]
            picked = cohort(rows, need, seed, f"{label}-{side}")
            if not picked:
                raise ValueError(f"No {side} clips for {corpus}")
            picked = sorted(picked, key=lambda c: (span(c), c.key))
            reps = math.ceil(need / len(picked))
            pools[side] = [(c, r) for r in range(reps) for c in picked][:need]
            pools[side].sort(key=lambda cr: (span(cr[0]), cr[1], cr[0].key))
        for b in range(batches):
            crop = int(rng_for(seed, label, "crop", corpus, b).choice(crops))
            entry = {"corpus": corpus, "batch": len(out), "crop": crop}
            for side in ("B", "V"):
                rows = []
                for clip, repeat in pools[side][b * batch_size:(b + 1) * batch_size]:
                    offset = int(rng_for(seed, label, "offset", side, clip.key, repeat)
                                 .integers(1 + max(0, span(clip) - crop)))
                    rows.append({"key": clip.key, "offset": offset, "repeat": repeat})
                entry[side] = rows
            out.append(entry)
    digest = hashlib.sha256(repr([(e["corpus"], e["crop"], [(r["key"], r["offset"]) for r in e["B"]],
                                   [(r["key"], r["offset"]) for r in e["V"]]) for e in out])
                            .encode()).hexdigest()
    return {"batches": out, "sha256": digest, "seed": seed, "batch_size": batch_size}


def bank_batch(source, entry, side, patch):
    rows = [source.sample(source.lookup[r["key"]], ("affinity", side, entry["batch"]),
                          crop=entry["crop"], offset=r["offset"]) for r in entry[side]]
    return collate(rows, patch)


class Meter:
    """Measure one checkpoint; ``sample_options`` is forwarded to ``sample_family``."""

    def __init__(self, trainer, model, families, *, eta, seed, min_rows=2, sample_options=None,
                 geo=None, txt=None, store="cpu", scope="encoder", sampler=None,
                 include_fallback=False):
        self.trainer = trainer
        self.model = model
        self.families = list(families)
        self.eta = float(eta)
        self.seed = seed
        self.min_rows = min_rows
        self.options = sample_options or {}
        self.geo = geo
        self.txt = txt
        self.store = store
        self.scope = scope
        self.sampler = sampler
        self.include_fallback = include_fallback
        self.layout = Layout(scope_module(model, scope))
        self.patch = model.online.patch
        self.device = next(model.parameters()).device

    # -- masks ---------------------------------------------------------------------------
    def masks(self, cpu, side, batch, draw):
        """Fixed per-family masks; key is independent of the training RNG and of candidates."""
        out = {}
        for family in self.families:
            visible = cpu.available.clone()
            draws = []
            for row, item in enumerate(cpu.items):
                n = int(cpu.lengths[row])
                observed = observed_patches(cpu.available[row, :n], self.patch)
                key = (self.seed, "affinity-mask", side, batch, draw, item["v2_key"],
                       item["crop_offset"])
                options = dict(self.options)
                sidecar = options.pop("sidecar", None)
                if self.sampler is not None:
                    m = self.sampler(observed, family, key, item, side)
                else:
                    m = sample_family(observed, family, key=key, fps=item["nominal_fps"],
                                      patch=self.patch, sidecar=sidecar(item) if sidecar else None,
                                      **options)
                visible[row, :n] &= ~torch.from_numpy(m.hidden.repeat(self.patch, axis=0)[:n])
                draws.append(m)
            out[family] = (visible, draws)
        return out

    def common_rows(self, masks):
        n = len(next(iter(masks.values()))[1])
        if self.include_fallback:
            return list(range(n))
        return [r for r in range(n) if all(not masks[f][1][r].fallback for f in self.families)]

    # -- gradients -----------------------------------------------------------------------
    def family_loss(self, ctx, family, params=None):
        x, sub, visible, teacher = ctx
        return jepa_loss(self.model, x, sub, visible[family], teacher, params=params)

    def context(self, cpu, masks):
        """Device tensors restricted to the common eligible pool, plus cached teacher targets."""
        rows = self.common_rows(masks)
        batch = cpu.to(self.device)
        x = self.trainer.normalized(batch).float()
        teacher = teacher_targets(self.model, x, batch)
        if len(rows) < self.min_rows:
            return None, rows
        sub = take(batch, rows)
        visible = {f: masks[f][0][rows].to(self.device) for f in self.families}
        return (x[rows], sub, visible, teacher[rows]), rows

    def family_gradients(self, ctx):
        params = list(self.layout.params.values())
        grads, losses, na, unused = [], [], {}, set()
        for family in self.families:
            loss = self.family_loss(ctx, family)
            if not torch.isfinite(loss):
                na[family] = "nonfinite loss"
                grads.append(torch.full((self.layout.size,), float("nan"), device=self.store))
                losses.append(float("nan"))
                continue
            g = torch.autograd.grad(loss, params, allow_unused=True)
            flat, missing = self.layout.flatten(g, self.store)
            unused.update(missing)
            if not torch.isfinite(flat).all():
                na[family] = "nonfinite gradient"
            grads.append(flat)
            losses.append(float(loss.detach()))
        return torch.stack(grads), losses, na, sorted(unused)

    def proxy_gradients(self, cpu_full):
        """Gradients of the fitted proxies on clean, uncropped B' clips; NA when unavailable."""
        out = {}
        if self.geo is None and self.txt is None:
            return out
        batch = cpu_full.to(self.device)
        x = self.trainer.normalized(batch).float()
        params = list(self.layout.params.values())
        for name, probe in (("geo", self.geo), ("txt", self.txt)):
            if probe is None or not probe.valid:
                out[name] = {"valid": False, "reason": getattr(probe, "reason", "not fitted")}
                continue
            h = self.model.online(x, batch.available, batch.available, batch.valid)
            if name == "geo":
                loss, parts = probe.loss(self.trainer, h, x, cpu_full, batch)
            else:
                valid = patch_views(batch.available, self.patch).any(-1)
                loss, parts = probe.loss(h, valid, cpu_full.items), {}
            if not torch.isfinite(loss) or float(loss) <= 0:
                out[name] = {"valid": False, "reason": "nonpositive or nonfinite proxy loss"}
                continue
            g = torch.autograd.grad(loss, params, allow_unused=True)
            flat, _ = self.layout.flatten(g, self.store)
            norm = float(flat.double().norm())
            if not math.isfinite(norm) or norm <= 1e-20:
                out[name] = {"valid": False, "reason": "near-zero proxy gradient"}
                continue
            out[name] = {"valid": True, "loss": float(loss.detach()), "grad": flat, "norm": norm,
                         "components": parts, "head_sha256": probe.sha256}
        return out

    # -- one observation -----------------------------------------------------------------
    def observe(self, meta, cpu_B, cpu_V, cpu_full=None):
        masks_B = self.masks(cpu_B, "B", meta["batch"], meta["draw"])
        masks_V = self.masks(cpu_V, "V", meta["batch"], meta["draw"])
        ctx_B, rows_B = self.context(cpu_B, masks_B)
        ctx_V, rows_V = self.context(cpu_V, masks_V)
        record = meta | {"families": self.families, "eta": self.eta, "rows_B": len(rows_B),
                         "rows_V": len(rows_V),
                         "predictor": "included" if self.scope == "encoder+predictor" else "frozen",
                         "parameters": ("online_encoder+predictor"
                                        if self.scope == "encoder+predictor"
                                        else "online_encoder"),
                         "eligible_B": {f: sum(not d.fallback for d in masks_B[f][1])
                                        for f in self.families},
                         "eligible_V": {f: sum(not d.fallback for d in masks_V[f][1])
                                        for f in self.families}}
        nan = [[None] * len(self.families) for _ in self.families]
        if ctx_B is None or ctx_V is None:
            reason = "common eligible pool below min_rows"
            return record | {"na": dict.fromkeys(self.families, reason), "K": nan, "Kval": nan,
                             "KV": nan, "L_B": [None] * len(self.families),
                             "L_V": [None] * len(self.families), "layers": {}, "proxy": {}}, None
        G_B, L_B, na_B, unused = self.family_gradients(ctx_B)
        G_V, L_V, na_V, _ = self.family_gradients(ctx_V)
        K, layers = self.layout.gram(G_B)
        Kval, layers_val = self.layout.gram(G_B, G_V)
        KV, _ = self.layout.gram(G_V)
        na = {f: na_B.get(f) or na_V.get(f) for f in self.families}
        bad = [i for i, f in enumerate(self.families) if na[f]]
        for M in (K, Kval, KV, *layers.values(), *layers_val.values()):
            M[bad, :] = np.nan
            M[:, bad] = np.nan
        proxy = {}
        if cpu_full is not None:
            for name, entry in self.proxy_gradients(cpu_full).items():
                if entry["valid"]:
                    dots = (G_B.double() @ entry["grad"].double()).cpu().numpy()
                    dots[bad] = np.nan
                    proxy[name] = {k: v for k, v in entry.items() if k != "grad"} | {"dot_B": dots}
                else:
                    proxy[name] = entry
        record |= {"na": na, "K": K, "Kval": Kval, "KV": KV, "L_B": L_B, "L_V": L_V,
                   "layers": {name: {"K": layers[name], "Kval": layers_val[name]} for name in layers},
                   "unused_parameters": unused, "proxy": proxy}
        cache = {"G_B": G_B, "G_V": G_V, "ctx_B": ctx_B, "ctx_V": ctx_V, "na": na}
        return jsonable(record), cache

    # -- finite lookahead ----------------------------------------------------------------
    @torch.no_grad()
    def lookahead(self, delta, ctx, targets=None):
        """Losses of every target family after the virtual update ``theta + delta``."""
        params = self.layout.shifted(delta)
        return [float(self.family_loss(ctx, f, params=params))
                if targets is None or f in targets else float("nan") for f in self.families]

    @torch.no_grad()
    def finite_pairs(self, meta, cache, *, step_size, track, mode, scale=1.0):
        """Exact TAG matrix: row i = update from ``g_i^B``, column j = loss j after it."""
        ctx = cache["ctx_V"] if track == "heldout" else cache["ctx_B"]
        G = cache["G_B"]
        before = [float(self.family_loss(ctx, f)) for f in self.families]
        after, norms = [], []
        for i, family in enumerate(self.families):
            g = G[i]
            if cache["na"][family] or not torch.isfinite(g).all():
                after.append([float("nan")] * len(self.families))
                norms.append(float("nan"))
                continue
            if mode == "sgd":
                delta = -self.eta * scale * g
            else:  # direction-only: fixed norm step, labelled separately
                norm = float(g.double().norm())
                delta = -step_size * g / norm if norm > 0 else g * float("nan")
            norms.append(float(delta.double().norm()))
            after.append(self.lookahead(delta, ctx))
        return jsonable(meta | {"kind": "pair", "track": track, "mode": mode, "scale": scale,
                                "eta": self.eta, "families": self.families, "L_before": before,
                                "L_after": after, "delta_norm": norms})

    @torch.no_grad()
    def finite_group(self, meta, cache, weights, group_id, *, pairwise=None):
        """Direct ``A_{S->j}`` (incl. self) and leave-one ``A_{-j->j}`` on B', plus proxies."""
        ctx = cache["ctx_V"]
        idx = [self.families.index(f) for f in weights]
        p = torch.tensor([weights[f] for f in weights], dtype=torch.float32)
        p = p / p.sum()
        G = cache["G_B"][idx]
        rows = []
        before = {f: float(self.family_loss(ctx, f)) for f in weights}
        g_S = (p[:, None] * G).sum(0)
        after = self.lookahead(-self.eta * g_S, ctx, targets=set(weights))
        for f in weights:
            j = self.families.index(f)
            rows.append(meta | {"kind": "group", "group": group_id, "source": "S", "target": f,
                                "L_before": before[f], "L_after": after[j],
                                "delta_norm": float((self.eta * g_S).double().norm()),
                                "pairwise_prediction": None})
            if len(weights) > 1:
                keep = torch.tensor([g != f for g in weights])
                q = p[keep] / p[keep].sum()
                g_minus = (q[:, None] * G[keep]).sum(0)
                loo = self.lookahead(-self.eta * g_minus, ctx, targets={f})
                predicted = None
                if pairwise is not None:
                    predicted = float(sum(q[a] * pairwise[(o, f)]
                                          for a, o in enumerate([g for g in weights if g != f])))
                rows.append(meta | {"kind": "group", "group": group_id, "source": "-j", "target": f,
                                    "L_before": before[f], "L_after": loo[j],
                                    "delta_norm": float((self.eta * g_minus).double().norm()),
                                    "pairwise_prediction": predicted})
        return [jsonable(r) for r in rows], g_S

    def finite_proxy(self, meta, g_S, group_id, cpu_full):
        """``A^proxy_S``: proxy loss on clean B' before/after ``-eta g_S``, head held fixed."""
        rows = []
        batch = cpu_full.to(self.device)
        x = self.trainer.normalized(batch).float()
        valid = patch_views(batch.available, self.patch).any(-1)
        for name, probe in (("geo", self.geo), ("txt", self.txt)):
            if probe is None or not probe.valid:
                continue
            values = []
            for delta in (torch.zeros_like(g_S), -self.eta * g_S):
                with torch.no_grad():
                    online, _ = split_params(self.layout.shifted(delta))
                    h = functional_call(self.model.online, online,
                                        (x, batch.available, batch.available, batch.valid))
                    loss = (probe.loss(self.trainer, h, x, cpu_full, batch)[0] if name == "geo"
                            else probe.loss(h, valid, cpu_full.items))
                values.append(float(loss))
            rows.append(jsonable(meta | {"kind": "proxy", "group": group_id, "proxy": name,
                                         "L_before": values[0], "L_after": values[1]}))
        return rows


class MAEMeter(Meter):
    """Method A (07 §10.2): masked-reconstruction gradients on the MAE encoder only.

    Families are ``clean`` plus the mask families; the compressor and decoder are held fixed
    (they are not measured parameters), the target is the pose, not an EMA feature.  Combine
    with ``tracks.mae_group_gradient`` for ``g_total = .2 g_clean + .8 sum p_i g_i``.
    """

    def __init__(self, trainer, codec, families, **kwargs):
        self.codec = codec
        super().__init__(trainer, SimpleNamespace(online=codec.encoder,
                                                  parameters=codec.parameters),
                         ("clean", *families), **kwargs)
        self.model = codec

    def masks(self, cpu, side, batch, draw):
        families, self.families = self.families, self.families[1:]
        try:
            out = super().masks(cpu, side, batch, draw)
        finally:
            self.families = families
        from .families import Draw
        out["clean"] = (cpu.available.clone(), [
            Draw(np.zeros((1, 40), dtype=bool), "clean", "clean", False, 0, 1)
            for _ in cpu.items])
        return {f: out[f] for f in self.families}

    def context(self, cpu, masks):
        rows = self.common_rows(masks)
        if len(rows) < self.min_rows:
            return None, rows
        batch = cpu.to(self.device)
        x = self.trainer.normalized(batch).float()
        sub = take(batch, rows)
        visible = {f: masks[f][0][rows].to(self.device) for f in self.families}
        from ..v2_controlled_native25.optimize import frame_intervals
        dt = frame_intervals(cpu, self.device)[rows]
        return (x[rows], sub, visible, dt), rows

    def family_loss(self, ctx, family, params=None):
        from .tracks import mae_loss
        x, sub, visible, dt = ctx
        args = (x, sub.available, sub.valid, visible[family])
        pose = (self.codec(*args) if params is None else functional_call(
            self.codec, {"encoder." + k: v for k, v in params.items()}, args, strict=False))
        clean = torch.full((len(x),), family == "clean", device=x.device)
        return mae_loss(self.trainer, pose, x, sub, visible[family], clean, dt)[0]
