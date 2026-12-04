"""Part-aware pose encoder shared by back-translation and frozen feature supervision."""

import torch
from torch import nn


class PoseEncoder(nn.Module):
    """Part-aware embedding + temporal conv (x2 down) + transformer encoder."""

    def __init__(self, d_out, d=512, layers=4, max_len=512):
        super().__init__()
        self.body = nn.Linear(43, d // 4)
        self.lh = nn.Linear(45, 3 * d // 8)
        self.rh = nn.Linear(45, 3 * d // 8)
        self.conv = nn.Sequential(nn.Conv1d(d, d, 5, 2, 2), nn.GELU(), nn.Conv1d(d, d, 3, 1, 1))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.proj = nn.Linear(d, d_out)

    def forward(self, x, mask):  # x [B,T,133], mask [B,T] True=valid
        h = torch.cat([self.body(torch.cat([x[..., :30], x[..., 120:]], -1)),
                       self.lh(x[..., 30:75]), self.rh(x[..., 75:120])], -1)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        m = mask[:, ::2][:, : h.shape[1]]
        h = h + self.pos[:, : h.shape[1]]
        h = self.enc(h, src_key_padding_mask=~m)
        return self.proj(h), m
