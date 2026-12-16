from __future__ import annotations

import torch
from torch import nn
from .attention import ChannelWiseLocalAttention


class AttentiveEncoderLayer(nn.Module):
    """Residual attention layer for reference experiments, not the full SSM block."""

    def __init__(self, d_model: int, window: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attention = ChannelWiseLocalAttention(d_model, window=window)
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attention(self.norm(x)))
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x


class BidirectionalAttentiveEncoder(nn.Module):
    """Two directional stacks; reverse the sequence for the backward stack."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 18,
        window: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.forward_layers = nn.ModuleList([
            AttentiveEncoderLayer(d_model, window, dropout)
            for _ in range(num_layers)
        ])
        self.backward_layers = nn.ModuleList([
            AttentiveEncoderLayer(d_model, window, dropout)
            for _ in range(num_layers)
        ])
        self.merge = nn.Linear(2 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = x
        for layer in self.forward_layers:
            f = layer(f)
        b = torch.flip(x, dims=[1])
        for layer in self.backward_layers:
            b = layer(b)
        b = torch.flip(b, dims=[1])
        return self.merge(torch.cat([f, b], dim=-1))
