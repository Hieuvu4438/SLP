"""A train-only retrieval bank and a zero-initialized caption adapter."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .representation import PART_CHANNELS

DONOR_DC_CHANNELS = {
    "arms": tuple(channel for part in PART_CHANNELS[1:3] for channel in part),
    "hands": tuple(channel for part in PART_CHANNELS[3:7] for channel in part),
}


def normalized_caption(text):
    return " ".join(text.casefold().split())


class DonorBank:
    """Compact motion templates keyed by their training captions."""

    def __init__(self, captions, templates, representative="first"):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if len(captions) != len(templates) or templates.ndim != 3:
            raise ValueError("retrieval captions and [clip,time,channel] templates must match")
        if representative not in {"first", "medoid"}:
            raise ValueError("donor representative must be first or medoid")
        self.representative = representative
        self.templates = templates.to("cpu")
        self.captions = [normalized_caption(text) for text in captions]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.index = self.vectorizer.fit_transform(self.captions)
        self.caption_group = {}
        self.groups = np.asarray([self.caption_group.setdefault(text, len(self.caption_group))
                                  for text in self.captions])
        self.representatives = None
        if representative == "medoid":
            members = [[] for _ in self.caption_group]
            for i, group in enumerate(self.groups):
                members[group].append(i)
            self.representatives = np.asarray([self._medoid(indices) for indices in members])
        self.hits = {}

    def _medoid(self, indices):
        # Under squared Euclidean distance the medoid minimizes distance to the
        # arithmetic mean, but the selected template is a real train clip.
        if len(indices) == 1:
            return indices[0]
        clips = self.templates[indices].float().flatten(1)
        energy = (clips - clips.mean(dim=0)).square().sum(dim=1)
        return indices[int(energy.argmin())]

    def _lexical_candidates(self, queries):
        rows = (self.vectorizer.transform(queries) @ self.index.T).tocsr()
        for i, query in enumerate(queries):
            row = rows.getrow(i)
            eligible = (row.data > 0) & (self.groups[row.indices] != self.caption_group.get(query, -1))
            yield row.indices[eligible], row.data[eligible]

    def _representative(self, index):
        return int(index if self.representatives is None else self.representatives[self.groups[index]])

    def select(self, texts):
        queries = [normalized_caption(text) for text in texts]
        novel = list(dict.fromkeys(query for query in queries if query not in self.hits))
        if novel:
            for query, (indices, scores) in zip(novel, self._lexical_candidates(novel), strict=True):
                self.hits[query] = -1
                if len(indices):
                    best_index = indices[scores == scores.max()].min()
                    self.hits[query] = self._representative(best_index)
        return [self.hits[query] for query in queries]

    def rerank(self, texts, *, limit, embed, min_lexical_ratio=0.):
        """Cache cosine-ranked hits among the top lexical caption groups for these queries."""
        if limit < 2:
            raise ValueError("reranking requires at least two lexical candidates")
        if not 0. <= min_lexical_ratio <= 1.:
            raise ValueError("the minimum lexical ratio must be in [0, 1]")
        queries = list(dict.fromkeys(normalized_caption(text) for text in texts))
        shortlist = {}
        for start in range(0, len(queries), 64):
            batch = queries[start:start + 64]
            for query, (indices, scores) in zip(batch, self._lexical_candidates(batch), strict=True):
                if len(scores) and min_lexical_ratio:
                    eligible = scores >= min_lexical_ratio * scores.max()
                    indices, scores = indices[eligible], scores[eligible]
                groups = set()
                candidates = []
                for index in indices[np.lexsort((indices, -scores))]:
                    group = self.groups[index]
                    if group in groups:
                        continue
                    groups.add(group)
                    candidates.append(self._representative(index))
                    if len(candidates) == limit:
                        break
                self.hits[query] = candidates[0] if candidates else -1
                if len(candidates) > 1:
                    shortlist[query] = candidates
        if not shortlist:
            return len(queries), 0, 0
        captions = sorted(set(shortlist) | {self.captions[i] for ids in shortlist.values() for i in ids})
        features = dict(zip(captions, F.normalize(embed(captions).float(), dim=-1), strict=True))
        changed = 0
        for query, candidates in shortlist.items():
            vectors = torch.stack([features[self.captions[i]] for i in candidates])
            hit = candidates[int((vectors @ features[query]).argmax())]
            changed += hit != candidates[0]
            self.hits[query] = hit
        return len(queries), len(shortlist), changed

    def encode(self, texts, device):
        ids = torch.tensor(self.select(texts))
        templates = self.templates[ids.clamp_min(0)].to(device=device, dtype=torch.float32)
        return templates, (ids >= 0).to(device)

    def state(self):
        return {"captions": self.captions, "templates": self.templates,
                "representative": self.representative}


class DonorAdapter(nn.Module):
    """Use donor memory to update caption tokens without imposing donor rotations."""

    def __init__(self, pose_size, width, heads, tokens):
        super().__init__()
        self.memory = nn.Linear(pose_size, width)
        self.position = nn.Parameter(torch.zeros(tokens, width))
        nn.init.normal_(self.position, std=.02)
        self.caption_norm = nn.LayerNorm(width)
        self.context = nn.MultiheadAttention(width, heads, batch_first=True)
        nn.init.zeros_(self.context.out_proj.weight)
        nn.init.zeros_(self.context.out_proj.bias)

    def forward(self, caption, templates, present):
        memory = self.memory(templates) + self.position
        delta = self.context(self.caption_norm(caption), memory, memory, need_weights=False)[0]
        return caption + delta.masked_fill(~present[:, None, None], 0)


@torch.no_grad()
def build_donor_bank(dataset, collate, codec, grid_type, *, tokens, fps, cutoff, device, batch_size,
                     representative="first"):
    captions, templates = [], []
    for first in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(first, min(first + batch_size, len(dataset)))]
        meta, poses, lens = collate(rows)
        captions.extend(row["text"] for row in meta)
        poses, lens = poses.to(device), lens.to(device)
        state = codec.encode(poses)
        grid = grid_type(lens, poses.shape[1], torch.full_like(lens, fps, dtype=torch.float32), cutoff)
        valid = state.masked_fill(~grid.mask[..., None], 0)
        _, high = grid.split(valid)
        blocks = grid_type.interpolate(valid - high, lens, torch.full_like(lens, tokens), tokens)
        templates.append(blocks.to(device="cpu", dtype=torch.float16))
    return DonorBank(captions, torch.cat(templates), representative=representative)


def donor_start(noise, motion, time):
    """Distribution at the donor entrance time in the normalized pose chart."""
    state = (1 - time) * noise
    return state if motion is None else state + time * motion


def lift_templates(templates, present, lengths, frames, fps, cutoff, grid_type, *,
                   proximal_gain=1., dc_gain=1., dynamics_gain=1.):
    """Project the resampled donor at query cadence with scalar or per-channel DC gain."""
    bank_length = torch.full_like(lengths, templates.shape[1])
    motion = grid_type.interpolate(templates, bank_length, lengths, frames)
    grid = grid_type(lengths, frames, fps, cutoff)
    motion = motion.masked_fill(~grid.mask[..., None], 0)
    _, high = grid.split(motion)
    low = (motion - high).masked_fill(~present[:, None, None], 0)
    if isinstance(dc_gain, torch.Tensor) or dc_gain != dynamics_gain:
        dc = (low.sum(1, keepdim=True) / lengths[:, None, None]).expand_as(low)
        dc = dc.masked_fill(~grid.mask[..., None], 0)
        low = dynamics_gain * low + (dc_gain - dynamics_gain) * dc
    elif dynamics_gain != 1.:
        low = dynamics_gain * low
    if proximal_gain != 1.:
        gain = low.new_ones(low.shape[-1])
        for channels in PART_CHANNELS[:3]:
            gain[list(channels)] = proximal_gain
        low = low * gain
    return low
