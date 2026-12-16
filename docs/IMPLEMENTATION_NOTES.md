# Implementation notes and next milestone

## Paper equations implemented

- Eq. (4): three independent depth-wise causal convolutions, one per channel,
  for q/k/v.
- Eq. (5): full-dimensional q-k dot product for each causal local offset,
  scaled by sqrt(C), softmax over time offsets, weighted sum of full v vectors.

The implementation masks unavailable left context at the beginning of each
sequence. This is the conventional causal interpretation of the summation
limits in Eq. (5).

## Exact Mamba2 integration still required

The paper's Figure 1 and Section 3.1 describe replacing the convolutional
aggregator *inside* the Mamba2 block. In the official implementation, the
relevant code is in `mamba_ssm/modules/mamba2.py`:
- `in_proj` creates z, x, B, C, dt streams;
- the convolution operates on concatenated x/B/C channels;
- activation is applied;
- the result is split into x, B and C;
- the SSD scan consumes those streams.

A faithful fork should preserve the official `in_proj`, dt/A/D handling,
gated RMSNorm, output projection and `mamba_chunk_scan_combined`, while
replacing only the convolution stage. The attentive module's input width
therefore needs to equal `d_ssm + 2 * ngroups * d_state`, not simply d_model.
The paper does not fully specify every low-level implementation choice
(e.g. activation placement and padding convention), so those should be
isolated behind config flags and tested against a reference.

## Known limitations

- No Mamba2 internal fork yet.
- No incremental/streaming cache for the attention.
- Bidirectional encoder is an architectural scaffold, not the paper's complete
  acoustic model.
- No 2-D feature subsampler, CTC head, tokenizer, AED decoder, or data pipeline.
- No CUDA benchmark or WER reproduction.
