"""Reduce padding without discarding or oversampling training clips."""

from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class LengthBucketBatches(Sampler[list[int]]):
    def __init__(self, lengths, batch_size, window_batches, generator):
        if batch_size < 1 or window_batches < 1 or not lengths:
            raise ValueError("length bucketing requires clips and positive batch/window sizes")
        self.lengths = tuple(lengths)
        self.batch_size = batch_size
        self.window = batch_size * window_batches
        self.generator = generator

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        samples = torch.randperm(len(self.lengths), generator=self.generator).tolist()
        batches = []
        for start in range(0, len(samples), self.window):
            similar = sorted(samples[start:start + self.window], key=self.lengths.__getitem__)
            batches.extend(similar[i:i + self.batch_size] for i in range(0, len(similar), self.batch_size))
        for i in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[i]
