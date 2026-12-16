from __future__ import annotations

import torch
from torch import nn
from .attention import ChannelWiseLocalAttention


class AttentiveMamba2Adapter(nn.Module):
    """Experimental adapter composing local attention with official Mamba2.

    This is intentionally an outer composition baseline, NOT the exact paper
    modification. It does not replace Mamba2's internal depth-wise conv between
    in_proj and the SSM parameter split. See README for the faithful-fork plan.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        window: int = 4,
        headdim: int = 64,
        **mamba_kwargs,
    ):
        super().__init__()
        try:
            from mamba_ssm import Mamba2
        except ImportError as exc:
            raise ImportError(
                "Install optional dependencies with `pip install -e '.[mamba]'`"
            ) from exc

        self.local_attention = ChannelWiseLocalAttention(d_model, window=window)
        self.mamba2 = Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            **mamba_kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Expected input shape (batch, time, channels)")
        return self.mamba2(self.local_attention(x))
