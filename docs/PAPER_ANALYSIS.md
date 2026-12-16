# Paper analysis

Chien, Feng, Lee, *Attentive Mamba: Channel-wise Local Attention for Speech Recognition*, Interspeech 2026, pp. 7195-7200, doi 10.21437/Interspeech.2026-1708.

Notation: B batch, T frames, C channels of the attention input, w window, N = `d_state`, H = heads, P = `headdim`.

## Equations

| Eq. | Content | Where implemented |
|---|---|---|
| 1 | Continuous SSM: dh/dt = Ah + Bu, y = Ch + Du | background |
| 2 | Discretised recurrence | background |
| 3 | Selective SSM f_ssm(A, B, C, u): h_t = A(u_t)h_{t-1} + B(u_t)u_t, y_t = C(u_t)h_t | official SSD kernels; `ssd_recurrence` in the reference |
| 4 | s_{t,c} = sum_{i=0}^{w-1} W^s_{c,i} x_{t-i,c}, s in {q,k,v}, W^s in R^{C x w} | `causal_conv.py` |
| 5 | u_t = sum_{j=t-w+1}^{t} softmax_j(q_t . k_j / sqrt(C)) v_j | `attention.py`, `triton_attention.py` |
| 6 | Eq. 3 driven by the attended u | `mamba2.py` |

Objectives: L_ctc for Tables 2-4; 0.3 L_ctc + 0.5 L_aed + 0.2 L_lm for Table 5. Only CTC is implemented here.

## What the attention is

- **Q/K/V**: three *depth-wise causal convolutions* of width w. No cross-channel projection, no bias in Eq. 4.
- **Scores**: "The dot product between full-dimensional q_t and k_j produces a single scalar attention score." So one score per (t, j), single head, despite the name "channel-wise". Channel-wise refers to Q/K/V generation (Fig. 2b).
- **Normalisation**: softmax over the w *time steps*, scale 1/sqrt(C).
- **Window**: causal, current frame included, j in [t-w+1, t]. With the conv, u_t sees x_{t-2(w-1)} ... x_t, which is 7 frames for w = 4 (tested exactly in `test_causality.py`).
- **Start of sequence**: Eq. 5 sums from j = t-w+1, which is negative for t < w-1. Those frames do not exist, so they are masked out of the softmax. The convolution treats them as zeros, as Mamba2's own causal conv does.

## Integration point

Fig. 1 and Sec. 3.1: the attention box replaces Mamba2's convolution box. It sits after the input projection and **before** the branch into u, B and C; the arrow labelled A (the input-dependent Delta) and the gate branch both bypass it. In the official code the conv acts on the concatenation [x, B, C], so

    C = d_inner + 2 * ngroups * d_state = 512 + 128 = 640     (small model)

and the sqrt(C) in Eq. 5 is sqrt(640).

## Verified settings (Table 1, Sec. 4.1)

Small / Large: 18 layers, d_model 256 / 512, expansion 2, N = 64, w = 4, dropout 0.1. 16 kHz audio, 80-dim log-Mel, 25 ms window, 10 ms shift, 2-layer Conv2d with stride 2 per layer, bidirectional. All values in the requested initial configuration agree with the paper.

## Ambiguities

Each is a config option; none is hard-coded.

| # | Not specified | Default here | Why |
|---|---|---|---|
| A1 | Whether the SiLU after Mamba2's conv is kept | kept (`post_activation`) | The paper says only the conv is replaced. Fig. 1 omits SiLU from *both* diagrams, including the one for standard Mamba2, so its absence is not evidence of removal |
| A2 | Head dimension P, dt/A init, chunk size | official Mamba2 defaults, P = 64 | "Attn. heads: N/A"; nothing else is stated |
| A3 | Form of bidirectionality | one mixer shared by both directions, outputs added (`bidirectional_mode`, `bidirectional_merge`) | Table 4 gives 18.7M both before and after "+ Bidirectional". Separate mixers would nearly double the count; `alternate` also preserves it |
| A4 | Feed-forward module | none (`ffn_mult: 0`) | Never mentioned for attMamba. See parameter counts below |
| A5 | Residual and norm around the block | pre-norm RMSNorm, as in the official Mamba2 LM | |
| A6 | FFT size, feature normalisation, subsampling kernel and channels | 512, per-utterance mean/variance, 3x3, d_model | common practice |
| A7 | Optimiser, schedule, batch, epochs, SpecAugment | see `TrainConfig` | **nothing is reported** |
| A8 | Output units | BPE (256) | not reported |
| A9 | CTC decoding method | greedy | "pure CTC decoding" |

`d_conv`: Eq. 4 uses the same w for the convolution and the attention, so `d_conv=None` ties it to `window`. The requested default `d_conv=4` is identical at w = 4; at w = 2 or 8 a fixed 4 would depart from Eq. 4.

## Inconsistencies in the paper

**Parameter counts cannot be reproduced from the described architecture.** Eq. 4 stores 3wC weights; the conv it replaces stores wC + C. For the small model that is 7680 - 3200 = 4480 more per mixer, or 0.08M over 18 layers. Table 4 reports **+2.5M** (18.7M to 21.2M), about 30x more. Something undescribed must account for it.

Counts for our implementation (257 outputs):

| | shared, no FFN (default) | separate, no FFN | shared, 4x FFN | paper |
|---|---|---|---|---|
| Mamba2 S | 9.68 | 17.45 | 19.15 | 18.7 |
| attMamba S | 9.76 | 17.61 | 19.23 | 21.2 |
| attMamba L | 37.39 | 67.30 | 75.20 | 61.3 |

No column fits all three paper values. Default models here are therefore about half the published size, and WER should not be compared as if sizes matched.

Others:
- Table 5 lists 95M for Mamba2 and attMamba; no configuration of that size is described.
- The text says WERs of "Mamba and attMamba are consistently lower than those of conformer", but unidirectional and bidirectional Mamba2 in Table 4 (dev-other 22.37 and 15.92) are worse than conformer (12.38) in Table 2.
- Eq. 6 is written element-wise per channel; Mamba2's SSD shares B, C across channels and Delta within a head. We follow Mamba2, which the text says is the base.
