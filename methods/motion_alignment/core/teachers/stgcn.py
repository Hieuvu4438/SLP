"""Self-contained Uni-Sign ST-GCN layers matching ZechengLi19/Uni-Sign (ICLR 2025).

Matches the exact module hierarchy and parameter names of
``stgcn_layers/{gcn_utils,stgcn_block}.py`` at commit
``eed438bcb49e30405cd6ccdfcccca330c134e830`` so ``csl_stage1_weight.pth`` loads with
``strict=True`` without external repository dependencies.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


def _get_hop_distance(num_node: int, edge: list[tuple[int, int]], max_hop: int = 1) -> np.ndarray:
    adj = np.zeros((num_node, num_node), dtype=np.float64)
    for i, j in edge:
        adj[j, i] = 1.0
        adj[i, j] = 1.0
    hop_dis = np.full((num_node, num_node), np.inf, dtype=np.float64)
    transfer = [np.linalg.matrix_power(adj, d) for d in range(max_hop + 1)]
    arrive = np.stack(transfer) > 0
    for d in range(max_hop, -1, -1):
        hop_dis[arrive[d]] = d
    return hop_dis


def _normalize_digraph(adj: np.ndarray) -> np.ndarray:
    dl = np.sum(adj, axis=0)
    num_node = adj.shape[0]
    dn = np.zeros((num_node, num_node), dtype=np.float64)
    for i in range(num_node):
        if dl[i] > 0:
            dn[i, i] = dl[i] ** (-1.0)
    return np.dot(adj, dn)


class Graph:
    """Skeleton graph adjacency generator for Uni-Sign body (9 nodes) and hands (21 nodes)."""

    def __init__(self, layout: str = "body", strategy: str = "distance", max_hop: int = 1, dilation: int = 1):
        self.max_hop = max_hop
        self.dilation = dilation
        self._build_edges(layout)
        self.hop_dis = _get_hop_distance(self.num_node, self.edge, max_hop=max_hop)
        self._build_adjacency(strategy)

    def _build_edges(self, layout: str) -> None:
        if layout in ("left", "right"):
            self.num_node = 21
            self_link = [(i, i) for i in range(self.num_node)]
            neighbors = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20),
            ]
            self.edge = self_link + neighbors
            self.center = 0
        elif layout == "body":
            self.num_node = 9
            self_link = [(i, i) for i in range(self.num_node)]
            neighbors = [
                (0, 1), (0, 2), (0, 3), (0, 4),
                (3, 5), (5, 7), (4, 6), (6, 8),
            ]
            self.edge = self_link + neighbors
            self.center = 0
        else:
            raise ValueError(f"Unsupported Uni-Sign graph layout: {layout!r}")

    def _build_adjacency(self, strategy: str) -> None:
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node), dtype=np.float64)
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1.0
        norm_adj = _normalize_digraph(adjacency)

        if strategy == "uniform":
            a = np.zeros((1, self.num_node, self.num_node), dtype=np.float64)
            a[0] = norm_adj
            self.A = a
        elif strategy == "distance":
            a = np.zeros((len(valid_hop), self.num_node, self.num_node), dtype=np.float64)
            for i, hop in enumerate(valid_hop):
                a[i][self.hop_dis == hop] = norm_adj[self.hop_dis == hop]
            self.A = a
        else:
            raise ValueError(f"Unsupported graph strategy: {strategy!r}")


class GCNUnit(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        A: Tensor,
        adaptive: bool = True,
        t_kernel_size: int = 1,
        t_stride: int = 1,
        t_padding: int = 0,
        t_dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.kernel_size = int(kernel_size)
        if A.size(0) != self.kernel_size:
            raise ValueError(f"Adjacency first dim {A.size(0)} != kernel_size {self.kernel_size}")
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * self.kernel_size,
            kernel_size=(t_kernel_size, 1),
            padding=(t_padding, 0),
            stride=(t_stride, 1),
            dilation=(t_dilation, 1),
            bias=bias,
        )
        self.adaptive = bool(adaptive)
        if self.adaptive:
            self.A = nn.Parameter(A.clone())
        else:
            self.register_buffer("A", A.clone())
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor, len_x=None) -> Tensor:
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum("nkctv,kvw->nctw", x, self.A).contiguous()
        return self.relu(self.bn(x))


class STGCNBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        A: Tensor,
        adaptive: bool = True,
        stride: int = 1,
        dropout: float = 0.0,
        residual: bool = True,
    ):
        super().__init__()
        if len(kernel_size) != 2 or kernel_size[0] % 2 != 1:
            raise ValueError(f"Expected odd temporal kernel_size (t_k, g_k), got {kernel_size}")
        padding = ((kernel_size[0] - 1) // 2, 0)
        self.gcn = GCNUnit(in_channels, out_channels, kernel_size[1], A, adaptive=adaptive)
        if kernel_size[0] > 1:
            self.tcn: nn.Module = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, (kernel_size[0], 1), (stride, 1), padding),
                nn.BatchNorm2d(out_channels),
                nn.Dropout(dropout, inplace=True),
            )
        else:
            self.tcn = nn.Identity()

        if not residual:
            self._use_zero_res = True
            self.residual: nn.Module | None = None
        elif in_channels == out_channels and stride == 1:
            self._use_zero_res = False
            self.residual = nn.Identity()
        else:
            self._use_zero_res = False
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor, len_x=None) -> Tensor:
        res = 0 if self._use_zero_res else self.residual(x)  # type: ignore[misc]
        x = self.gcn(x, len_x)
        x = self.tcn(x) + res
        return self.relu(x)


class STGCNChain(nn.Sequential):
    def __init__(
        self,
        in_dim: int,
        block_args: list[tuple[int, int]],
        kernel_size: tuple[int, int],
        A: Tensor,
        adaptive: bool,
    ):
        super().__init__()
        last_dim = in_dim
        for i, (channel, depth) in enumerate(block_args):
            for j in range(depth):
                self.add_module(
                    f"layer{i}_{j}",
                    STGCNBlock(last_dim, channel, kernel_size, A.clone(), adaptive),
                )
                last_dim = channel


def get_stgcn_chain(
    in_dim: int,
    level: str,
    kernel_size: tuple[int, int],
    A: Tensor,
    adaptive: bool = True,
) -> tuple[STGCNChain, int]:
    if level == "spatial":
        block_args = [(64, 1), (128, 1), (256, 1)]
    elif level == "temporal":
        block_args = [(256, 3)]
    else:
        raise ValueError(f"Unknown ST-GCN level {level!r}")
    return STGCNChain(in_dim, block_args, kernel_size, A, adaptive), block_args[-1][0]
