"""Bounded cache of frozen text encoder states, before the trainable projection."""

from collections import OrderedDict

import torch
from torch.nn.utils.rnn import pad_sequence


class FrozenTextCache:
    def __init__(self, encoder, budget_mib):
        if encoder.trained or budget_mib <= 0:
            raise ValueError("text caching requires a frozen encoder and a positive memory budget")
        self.encoder = encoder
        self.budget = int(budget_mib * 1024 * 1024)
        self.size = 0
        self.rows = OrderedDict()

    @staticmethod
    def _size(row):
        return sum(x.numel() * x.element_size() for x in row)

    def _store(self, key, value):
        size = self._size(value)
        if size > self.budget:
            return
        while self.size + size > self.budget:
            _, removed = self.rows.popitem(last=False)
            self.size -= self._size(removed)
        self.rows[key] = value
        self.size += size

    @torch.no_grad()
    def encode(self, captions, language_ids):
        # Precision is part of the key so FP32 and autocast use their own rows.
        device = language_ids.device
        autocast_dtype = (torch.get_autocast_dtype(device.type)
                          if torch.is_autocast_enabled(device.type) else None)
        keys = list(zip(language_ids.tolist(), captions, [autocast_dtype] * len(captions), strict=True))
        batch, missing = {}, {}
        for index, key in enumerate(keys):
            if key in self.rows:
                batch[key] = self.rows[key]
                self.rows.move_to_end(key)
            else:
                missing.setdefault(key, index)

        if missing:
            indices = list(missing.values())
            tokens, masks = self.encoder([captions[i] for i in indices], language_ids[indices])
            masks = masks.to("cpu")
            tokens = tokens.to("cpu")
            for key, token, mask in zip(missing, tokens, masks, strict=True):
                last = int(torch.nonzero(mask, as_tuple=True)[0][-1]) + 1
                row = token[:last].clone(), mask[:last].clone()
                batch[key] = row
                self._store(key, row)

        tokens = pad_sequence([batch[key][0] for key in keys], batch_first=True)
        masks = pad_sequence([batch[key][1] for key in keys], batch_first=True)
        return tokens.to(device), masks.to(device)
