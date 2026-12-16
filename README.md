# Attentive Mamba (research implementation)

A PyTorch reference implementation of the channel-wise causal local attention in
Chien et al., *Attentive Mamba: Channel-wise Local Attention for Speech Recognition*,
Interspeech 2026, DOI: 10.21437/Interspeech.2026-1708.

## Important implementation status

This first milestone implements and tests the paper's Eq. (4)-(5) attention
operator exactly at the mathematical level:

1. independent depth-wise causal convolutions produce Q, K and V;
2. each query attends to the previous `window` keys using the full feature-vector
   dot product divided by `sqrt(channels)`;
3. the resulting weighted value vector is returned as the context representation.

It also provides a bidirectional encoder wrapper and an **experimental composition**
with the official `mamba_ssm.Mamba2` module.

**The Mamba2 composition is not yet a faithful internal replacement of Mamba2's
`conv1d` pathway.** The paper places attention inside the Mamba2 block, after its
input projection and before splitting the SSM input/B/C streams. The public Mamba2
class hardcodes that path (and its fused kernel assumes a convolution weight).
This package deliberately labels the current wrapper as an integration baseline,
rather than claiming paper-exact reproduction. The next engineering step is a
version-pinned Mamba2 block fork that preserves the official SSD scan but swaps
the internal local aggregator.

## Install

```bash
pip install -e ".[test]"
pytest -q
```

For the optional official Mamba2 integration (CUDA/Linux and compatible PyTorch,
CUDA, Triton and causal-conv1d versions are generally required):

```bash
pip install -e ".[mamba,test]"
```

## Quick start

```python
import torch
from attentive_mamba import ChannelWiseLocalAttention

x = torch.randn(2, 100, 256)  # batch, time, channels
layer = ChannelWiseLocalAttention(channels=256, window=4)
y = layer(x)
assert y.shape == x.shape
```

## Paper settings

The small Attentive Mamba configuration reported in Table 1 uses 18 encoder
layers, hidden size 256, expansion 2, SSM state size 64, local attention window
4, and dropout 0.1. The paper uses 80-bin log-Mel features and two stride-2
2-D convolutional subsampling layers. This repository currently implements the
attention and encoder building blocks, not a complete LibriSpeech training recipe.

## Tests

The test suite checks:
- shape and finite outputs;
- causality (future frames cannot affect past outputs);
- exact agreement with a slow explicit reference implementation;
- gradient propagation;
- bidirectional output shape.

No claim of WER reproduction is made.
