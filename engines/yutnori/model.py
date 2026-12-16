"""Lightweight Residual MLP Value Network and 128-dim feature extractor for Yutnori."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FEATURE_DIM = 128
OUTPUT_DIM = 4


def encode_state(t: int, s: int, pa: int, pb: int, ca: int, cb: int) -> np.ndarray:
    """Encode a single canonical (t, s, pa<=pb, ca<=cb) state into a 128-float32 vector."""
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)
    feat[pa] = 1.0
    feat[30 + pb] = 1.0
    feat[60 + ca] = 1.0
    feat[90 + cb] = 1.0
    feat[120] = t / 20.0
    feat[121] = s / 30.0
    feat[122] = (s - 22.0) / 10.0
    feat[123] = (s - 15.0) / 10.0
    feat[124] = 1.0 if (1 <= pa <= 28 and pa == pb) else 0.0
    feat[125] = 1.0 if (1 <= ca <= 28 and ca == cb) else 0.0
    feat[126] = 1.0 if s >= 22 else 0.0
    feat[127] = 1.0 if s >= 15 else 0.0
    return feat


def encode_states_batch(
    t_arr: np.ndarray,
    s_arr: np.ndarray,
    pieces_arr: np.ndarray,
) -> np.ndarray:
    """Vectorized encoding for N states.

    Args:
        t_arr: (N,) int array of throws left (0..20)
        s_arr: (N,) int array of score buckets (0..30)
        pieces_arr: (N, 4) int array of (pa, pb, ca, cb)

    Returns:
        (N, 128) float32 array.
    """
    n = len(t_arr)
    feat = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    rows = np.arange(n)

    pa = pieces_arr[:, 0]
    pb = pieces_arr[:, 1]
    ca = pieces_arr[:, 2]
    cb = pieces_arr[:, 3]

    feat[rows, pa] = 1.0
    feat[rows, 30 + pb] = 1.0
    feat[rows, 60 + ca] = 1.0
    feat[rows, 90 + cb] = 1.0

    t_f = t_arr.astype(np.float32)
    s_f = s_arr.astype(np.float32)

    feat[:, 120] = t_f / 20.0
    feat[:, 121] = s_f / 30.0
    feat[:, 122] = (s_f - 22.0) / 10.0
    feat[:, 123] = (s_f - 15.0) / 10.0
    feat[:, 124] = ((pa >= 1) & (pa <= 28) & (pa == pb)).astype(np.float32)
    feat[:, 125] = ((ca >= 1) & (ca <= 28) & (ca == cb)).astype(np.float32)
    feat[:, 126] = (s_arr >= 22).astype(np.float32)
    feat[:, 127] = (s_arr >= 15).astype(np.float32)
    return feat


class _ResBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class YutnoriValueNet(nn.Module):
    """Residual MLP predicting [V_c_norm_gold, V_p_extra_gold, V_c_norm_silver, V_p_extra_silver]."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden: int = 256, num_blocks: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[_ResBlock(hidden) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden, OUTPUT_DIM)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))
