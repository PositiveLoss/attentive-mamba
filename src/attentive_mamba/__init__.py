"""Attentive Mamba. CUDA-only pieces are imported lazily so the reference works anywhere."""
from .attention import ChannelWiseLocalAttention
from .mamba2_reference import Mamba2Reference

__all__ = ["ChannelWiseLocalAttention", "Mamba2Reference", "AttentiveMamba2"]


def __getattr__(name):
    if name == "AttentiveMamba2":
        from .mamba2 import AttentiveMamba2
        return AttentiveMamba2
    raise AttributeError(name)
