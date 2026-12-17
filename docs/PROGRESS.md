# Progress

Last updated 2026-12-16.

## Done
- Paper analysis, with ambiguities and inconsistencies (PAPER_ANALYSIS.md).
- Attention operator, pure-PyTorch Mamba2 oracle, native AttentiveMamba2, fused Triton attention.
- Bidirectional encoder, log-Mel frontend, CTC training, evaluation, DDP, checkpoint recovery.
- Block and model benchmarks.
- Six-model ablation and three-seed repeat of the main comparison on train-clean-100.

## Main result: attention against plain Mamba2, three seeds
LibriSpeech train-clean-100, 30 epochs, bidirectional, w = 4. WER in %, greedy CTC, no language model. Recompute with `experiments/seed_stats.py`.

| Set | Attentive seeds 0/1/2 | mean ± sd | Mamba2 seeds 0/1/2 | mean ± sd | Difference | Relative | Welch t (df) |
|---|---|---|---|---|---|---|---|
| dev-clean | 16.67 / 17.16 / 16.02 | 16.62 ± 0.57 | 17.94 / 17.71 / 17.55 | 17.73 ± 0.20 | -1.11 | -6.3% | -3.2 (2.5) |
| dev-other | 38.80 / 39.01 / 37.67 | 38.49 ± 0.72 | 40.16 / 39.68 / 39.64 | 39.83 ± 0.29 | -1.33 | -3.3% | -3.0 (2.6) |
| test-clean | 17.10 / 17.61 / 16.36 | 17.02 ± 0.63 | 18.53 / 18.19 / 18.10 | 18.28 ± 0.23 | -1.25 | -6.9% | -3.3 (2.5) |
| test-other | 39.46 / 39.97 / 39.11 | 39.51 ± 0.43 | 41.46 / 40.88 / 40.98 | 41.11 ± 0.31 | -1.59 | -3.9% | -5.2 (3.6) |

Every attentive run beats every Mamba2 run on all four sets. With three seeds the evidence is still modest: two-sided Welch p is about 0.06-0.07 on dev-clean, dev-other and test-clean, and 0.009 on test-other (uncorrected; the four sets are not independent).

## Ablation: LibriSpeech train-clean-100, 30 epochs, seed 0
WER in %, greedy CTC, no language model, checkpoint with the best dev-clean WER.

| Run | Params (M) | Size fp32 (MB) | dev-clean | dev-other | test-clean | test-other | Train audio-s/s | Train peak GiB | Latency p50 / p95 ms | RTF |
|---|---|---|---|---|---|---|---|---|---|---|
| attentive_w2_bi | 9.69 | 38.8 | 17.26 | 39.24 | 17.85 | 40.51 | 1869 | 3.9 | 29.9 / 30.6 | 0.00385 |
| attentive_w4_bi | 9.76 | 39.0 | 16.67 | 38.80 | 17.10 | 39.46 | 1635 | 3.9 | 29.6 / 30.0 | 0.00379 |
| attentive_w4_uni | 9.76 | 39.0 | 22.44 | 46.18 | 23.00 | 47.25 | 2892 | 2.4 | 26.1 / 27.0 | 0.00337 |
| attentive_w8_bi | 9.90 | 39.6 | 16.91 | 38.48 | 17.27 | 39.38 | 1715 | 3.9 | 29.7 / 30.3 | 0.00382 |
| mamba2_bi | 9.68 | 38.7 | 17.94 | 40.16 | 18.53 | 41.46 | 3024 | 3.1 | 27.2 / 27.7 | 0.00349 |
| mamba2_uni | 9.68 | 38.7 | 23.02 | 46.49 | 23.70 | 47.87 | 3774 | 2.0 | 23.5 / 23.8 | 0.00301 |

- One seed per row, so small differences (w=4 against w=8, the two unidirectional models) are not conclusive.
- Training speeds in this table are not comparable between rows: the runs used two cards that throttled differently. Same card (GPU 1), real data, two alternating runs each: attentive w=4 2296, Mamba2 3195 audio-s/s, i.e. attention is about 28% slower.
- Trained on 100 h, so these numbers are not comparable with the paper's (960 h).

## Not done
- LibriSpeech-960 training. Published WERs are **not reproduced**, and the published model size cannot be matched from the paper.
- Conformer baseline, TED-LIUM, AED, LM rescoring, streaming inference.

## Hardware and software
2 x RTX 3090 (24 GB), driver 595.99.02, 24 CPU threads, 125 GB RAM. Python 3.12, torch 2.7.1+cu126, triton 3.3.1, mamba-ssm 2.3.2.post1, causal-conv1d 1.7.0.

## Tests (2026-12-16, after all training)
- Whole suite in one run, IEEE float32 matmuls: 161 passed (attention, causality, gradients, Mamba2 parity, encoder/CTC/data, two-GPU DDP).
- Mamba2 parity with the default TF32 matmuls: 53 passed.

Training gates:
- Overfit 32 dev-clean utterances: 0 errors in 480 words on the trained ones. (The logged 22% WER includes two clips over 17 s that training filtered out.)
- Resume mid-epoch on 1 and 2 GPUs: loss curves match an uninterrupted run to the 3rd decimal. Not bit-exact, because two fresh identical runs already differ slightly (non-deterministic CUDA kernels).

## Benchmarks (synthetic audio, raw data in `benchmarks/results_*.json`)
Attention operator alone, 64 x 400 x 640, BF16, forward + backward ms / memory retained for backward:
unfold 11.9 / 626 MiB, offset 20.2 / 810, SDPA 13.0 / 290, **Triton 3.1 / 32**.

Training step, 32 x 12 s, one GPU, audio-seconds per second / peak GiB:

| Model | FP32 | FP16 | BF16 |
|---|---|---|---|
| Mamba2 bi | 1673 / 5.0 | 3309 / 2.8 | 3224 / 2.8 |
| Attentive w=4 bi | 1636 / 6.7 | 2594 / 3.7 | 2545 / 3.7 |
| Attentive w=2 / w=8 bi | | | 2530 / 1843 |
| Attentive w=4 bi, checkpointed | | | 1813 / 1.4 |

Two GPUs, 64 x 12 s per GPU: attentive 2247 -> 4334 (1.93x), Mamba2 3249 -> 5661 (1.74x).

## Decisions
- **BF16**: the 3090 supports it natively; speed matches FP16 and no loss scaling is needed.
- **Triton attention** by default. SDPA is exact but quadratic in T, and FlashAttention does not accept a banded mask.
- **One run per GPU** for ablations; DDP for single large runs.

## Deviations from the request
- `d_conv` defaults to `window` instead of 4 (Eq. 4 uses one w). Identical at w = 4.
- The starter's attention had a bias Eq. 4 lacks, and its encoder contained no SSM. Both replaced; the external adapter is in `experiments/legacy/`.

## Attention baselines (train-clean-100, 30 epochs, 3 seeds, same data, recipe, front end and CTC head)

| Encoder | Params (M) | dev-clean | dev-other | test-clean | test-other | Train audio-s/s | Latency p50 ms |
|---|---|---|---|---|---|---|---|
| Attentive Mamba (w=4) | 9.76 | 16.62 ± 0.57 | 38.49 ± 0.72 | 17.02 ± 0.63 | 39.51 ± 0.43 | 1849 | 29.9 |
| Mamba2 | 9.68 | 17.73 ± 0.20 | 39.83 ± 0.29 | 18.28 ± 0.23 | 41.11 ± 0.31 | 3189 | 27.0 |
| Conformer, 5 x 256 | 9.85 | 15.43 ± 0.16 | 35.37 ± 0.03 | 15.78 ± 0.10 | 36.35 ± 0.13 | 3650 | 9.8 |
| Transformer, relative positions | 10.46 | 17.94 ± 0.37 | 38.60 ± 0.46 | 18.55 ± 0.56 | 39.56 ± 0.43 | 2657 | 11.0 |
| Transformer, sinusoidal positions | 9.80 | 38.02 ± 2.67 | 57.28 ± 2.09 | 39.03 ± 2.82 | 58.41 ± 2.00 | 5032 | 8.0 |

Welch p-values against Attentive Mamba (w=4):

| Encoder | dev-clean | dev-other | test-clean | test-other |
|---|---|---|---|---|
| Mamba2 | 0.066 | 0.069 | 0.061 | 0.008 |
| Conformer, 5 x 256 | 0.060 | 0.017 | 0.072 | 0.003 |
| Transformer, relative positions | 0.036 | 0.843 | 0.035 | 0.888 |
| Transformer, sinusoidal positions | 0.004 | 0.002 | 0.004 | 0.003 |

`experiments/compare_models.py` builds these tables; `experiments/run_attention_baselines.sh` trains the runs.
Latency is one utterance at a time, so it measures per-layer launch overhead more than FLOPs: the attention
encoders have 5 or 10 layers, the Mamba encoders 18.

Caveats. The attention baselines got more attention from me than the Mamba models ever did: three
configurations were abandoned before these numbers, while the Mamba recipe was never tuned. In
`runs/ls100_attention_failed/`:

- Conformer with Conformer-S shape (18 layers x 144): all three seeds stayed on the CTC blank plateau (~100% WER).
  Short probes: per-layer output LayerNorm with this depth blocks learning; 5 layers x 256 learns at once.
- Conformer 5 x 256, first version: reached 22.5% dev-clean at epoch 12, then gradient norms rose to hundreds and
  the run collapsed. Attention weights had grown to ~600 while scores were computed in bf16. Relative attention
  now runs in float32, and the bias before BatchNorm (pure rounding noise under bf16, which Adam amplifies) is
  gone; the fixed runs stayed stable (max grad norm after step 3000: 2.1-5.3). Which of the two changes mattered
  was not isolated.
- Transformer with sinusoidal positions is kept in the table as the textbook model; a 2,900-step probe showed
  relative positions as the only change among seven (lr, warmup, layer shape, position scaling) that helped.

## Long-form recognition (concatenated test utterances)

`experiments/long_form.py` joins consecutive test utterances of one speaker (reading order, no inserted
silence) until each piece reaches the target length; each target re-cuts the whole set, so all columns score the
same words. Best checkpoints of the runs above, greedy CTC, bf16, one piece per batch at the longest targets.
All models were trained on utterances of at most 17 s.

test-clean: WER % (mean ± sd over 3 seeds); change relative to the original utterances

| Encoder | utterances | ~30 s | ~60 s | ~120 s | ~240 s | ~480 s | Change at the longest |
|---|---|---|---|---|---|---|---|
| Attentive Mamba (w=4) | 17.02 ± 0.62 | 17.06 ± 0.61 | 17.75 ± 0.61 | 18.43 ± 0.54 | 19.06 ± 0.29 | 19.36 ± 0.20 | +14% |
| Mamba2 | 18.27 ± 0.23 | 18.25 ± 0.20 | 18.95 ± 0.23 | 19.84 ± 0.35 | 20.51 ± 0.37 | 20.88 ± 0.26 | +14% |
| Conformer, 5 x 256 | 15.77 ± 0.10 | 15.38 ± 0.16 | 15.66 ± 0.21 | 16.20 ± 0.18 | 17.13 ± 0.10 | 17.77 ± 0.11 | +13% |
| ConMamba, Attentive Mamba | 15.96 ± 0.08 | 15.91 ± 0.17 | 16.59 ± 0.23 | 17.70 ± 0.39 | 19.00 ± 0.74 | 19.58 ± 1.00 | +23% |
| ConMamba, Mamba2 | 16.25 ± 0.03 | 16.27 ± 0.11 | 17.01 ± 0.34 | 18.14 ± 0.79 | 19.29 ± 1.42 | 19.92 ± 1.78 | +23% |
| ConMamba, Attentive, LayerNorm conv | 15.88 ± 0.11 | 15.78 ± 0.08 | 16.33 ± 0.13 | 17.06 ± 0.24 | 18.00 ± 0.76 | 18.44 ± 0.95 | +16% |
| ConMamba, Attentive, packed 30-120 s | 16.36 ± 0.16 | 15.83 ± 0.19 | 15.76 ± 0.19 | 15.77 ± 0.16 | 15.85 ± 0.21 | 15.87 ± 0.22 | -3% |
| Conformer, packed 30-120 s | 16.53 ± 0.08 | 15.64 ± 0.16 | 15.61 ± 0.05 | 15.64 ± 0.10 | 15.83 ± 0.18 | 15.93 ± 0.12 | -4% |
| Transformer, relative | 18.55 ± 0.57 | 18.49 ± 0.57 | 19.08 ± 0.90 | 20.45 ± 1.31 | 21.99 ± 1.35 | 22.83 ± 1.52 | +23% |
| Transformer, sinusoidal | 39.01 ± 2.82 | 39.98 ± 2.98 | 41.66 ± 3.12 | 45.38 ± 3.16 | 49.96 ± 2.97 | 52.96 ± 2.79 | +36% |

test-clean: segments and mean length (s): 0: 2620 x 7, 30: 535 x 36, 60: 277 x 70, 120: 128 x 152, 240: 65 x 299, 480: 40 x 486

test-other: WER % (mean ± sd over 3 seeds); change relative to the original utterances

| Encoder | utterances | ~30 s | ~60 s | ~120 s | ~240 s | ~480 s | Change at the longest |
|---|---|---|---|---|---|---|---|
| Attentive Mamba (w=4) | 39.50 ± 0.42 | 38.78 ± 0.42 | 39.77 ± 0.37 | 41.32 ± 0.26 | 42.82 ± 0.16 | 43.78 ± 0.32 | +11% |
| Mamba2 | 41.10 ± 0.31 | 40.30 ± 0.27 | 41.31 ± 0.31 | 43.15 ± 0.48 | 44.75 ± 0.57 | 45.78 ± 0.95 | +11% |
| Conformer, 5 x 256 | 36.36 ± 0.13 | 35.32 ± 0.16 | 35.70 ± 0.16 | 36.88 ± 0.06 | 37.99 ± 0.17 | 39.30 ± 0.13 | +8% |
| ConMamba, Attentive Mamba | 37.50 ± 0.02 | 36.73 ± 0.19 | 37.81 ± 0.27 | 40.36 ± 1.52 | 42.95 ± 2.85 | 44.87 ± 3.72 | +20% |
| ConMamba, Mamba2 | 37.85 ± 0.22 | 37.10 ± 0.32 | 38.19 ± 0.62 | 40.79 ± 1.78 | 43.18 ± 2.50 | 45.23 ± 3.43 | +20% |
| ConMamba, Attentive, LayerNorm conv | 37.90 ± 0.22 | 37.05 ± 0.31 | 37.92 ± 0.08 | 40.20 ± 1.41 | 42.15 ± 2.48 | 44.04 ± 3.39 | +16% |
| ConMamba, Attentive, packed 30-120 s | 38.87 ± 0.29 | 36.76 ± 0.25 | 36.56 ± 0.19 | 36.69 ± 0.31 | 36.70 ± 0.12 | 36.88 ± 0.09 | -5% |
| Conformer, packed 30-120 s | 37.67 ± 0.38 | 35.73 ± 0.38 | 35.60 ± 0.27 | 35.82 ± 0.49 | 35.93 ± 0.28 | 36.34 ± 0.24 | -4% |
| Transformer, relative | 39.56 ± 0.44 | 38.78 ± 0.62 | 39.60 ± 0.99 | 41.68 ± 1.46 | 43.62 ± 1.86 | 45.58 ± 1.80 | +15% |
| Transformer, sinusoidal | 58.41 ± 2.00 | 58.54 ± 2.25 | 59.75 ± 2.27 | 62.67 ± 2.43 | 65.94 ± 2.26 | 69.42 ± 2.12 | +19% |

test-other: segments and mean length (s): 0: 2939 x 7, 30: 542 x 35, 60: 283 x 68, 120: 129 x 149, 240: 64 x 300, 480: 33 x 583

Peak GPU memory at the ~480 s target (test-other, ~10 min pieces): Mamba models, both ConMamba variants and the
sinusoidal Transformer 1.5 GiB; Conformer and relative Transformer 14.5 GiB (float32 relative scores, quadratic in length).

Reading: every model loses accuracy on long input, Mamba included. Both Mamba variants degrade about as much as
the Conformer (+11-14% vs +8-13% relative) and less than either Transformer, so the gap to the relative
Transformer widens from ~1.5 to ~3.5 points on test-clean while the Conformer stays ahead throughout.

ConMamba on long input: both variants keep the 1.5 GiB peak (versus 14.5 GiB for the Conformer) and decode a
~10 min piece in ~22 s versus ~41 s, but they lose accuracy faster than either the Conformer or plain Mamba
(+20-23% relative at ~480 s) and the loss differs between seeds: at ~480 s on test-other the attentive-mixer
seeds give 49.0 / 41.8 / 43.8 and the Mamba2-mixer seeds 44.1 / 42.5 / 49.1, against 39.1-39.4 for the three
Conformer seeds. On ~10 min input the hybrid is therefore worse than the Conformer and no better than plain
Attentive Mamba. Why is not established; the mixer sees ~35 s at most in training, and a per-seed failure
to extrapolate the state, interacting with BatchNorm in the conv module, is a hypothesis that has not been tested.

## ConMamba: Conformer block with a bidirectional Mamba-family mixer instead of self-attention

Same data, recipe and seeds as above; `configs/conmamba_*.yaml`, 5 x 256, d_state 64, expand 2, window 4.
Runs in `runs/ls100_conmamba/`.

| Encoder | Params (M) | dev-clean | dev-other | test-clean | test-other | Train audio-s/s | Latency p50 ms |
|---|---|---|---|---|---|---|---|
| Conformer, 5 x 256 | 9.85 | 15.43 ± 0.16 | 35.37 ± 0.03 | 15.78 ± 0.10 | 36.35 ± 0.13 | 3650 | 9.8 |
| ConMamba, Attentive Mamba mixer | 10.38 | 15.44 ± 0.10 | 36.43 ± 0.09 | 15.96 ± 0.08 | 37.49 ± 0.03 | 3553 | 14.3 |
| ConMamba, Mamba2 mixer | 10.36 | 15.82 ± 0.14 | 36.85 ± 0.12 | 16.25 ± 0.02 | 37.85 ± 0.22 | 4691 | 13.5 |
| Attentive Mamba (w=4) | 9.76 | 16.62 ± 0.57 | 38.49 ± 0.72 | 17.02 ± 0.63 | 39.51 ± 0.43 | 1849 | 29.9 |

Welch p-values (dev-clean / dev-other / test-clean / test-other):

- ConMamba-attentive vs Conformer: 0.878 / 0.001 / 0.077 / 0.003
- ConMamba-Mamba2 vs Conformer: 0.036 / 0.001 / 0.011 / 0.001
- ConMamba-attentive vs ConMamba-Mamba2: 0.022 / 0.010 / 0.017 / 0.100
- ConMamba-attentive vs plain Attentive Mamba: 0.067 / 0.036 / 0.096 / 0.014

Reading, three seeds each: on utterance-length input the Conformer macaron/conv block closes most of the gap
between Mamba and the Conformer. With the attentive mixer the hybrid ties the Conformer on dev-clean and is
~0.2 behind on test-clean, but it is ~1.1 points worse on both "other" sets (p <= 0.003). Local channel-wise
attention beats plain conv1d inside the hybrid as well (by ~0.3-0.4 points, p ~0.02 on three of four sets).
Training was stable for all six runs (max grad norm after warm-up <= 5.4).

## Long input: training on packed pieces, and LayerNorm in the conv module

Two attempts to remove the ConMamba long-input loss, Attentive Mamba mixer, three seeds each
(`runs/ls100_conmamba_long/`, `experiments/run_conmamba_long.sh`), plus the same packing for the Conformer as the
reference (`runs/ls100_conformer_concat/`, `experiments/run_conformer_concat.sh`):

- `conv_norm: layernorm` in place of BatchNorm after the depthwise conv;
- `data.concat_prob: 0.15`, `data.concat_max_seconds: 120`: consecutive utterances of one chapter are joined into
  30-120 s pieces (`data.pack_consecutive`), which puts ~51% of the training audio in pieces longer than 17 s; the
  packing is fixed per seed, total audio and BPE model are unchanged, validation stays on single utterances.

Utterance-level WER (best.pt), mean ± sd over 3 seeds:

| Encoder | Params (M) | dev-clean | dev-other | test-clean | test-other | Train audio-s/s | Latency p50 ms |
|---|---|---|---|---|---|---|---|
| Conformer, 5 x 256 | 9.85 | 15.43 ± 0.16 | 35.37 ± 0.03 | 15.78 ± 0.10 | 36.35 ± 0.13 | 3650 | 9.8 |
| ConMamba, Attentive Mamba mixer | 10.38 | 15.44 ± 0.10 | 36.43 ± 0.09 | 15.96 ± 0.08 | 37.49 ± 0.03 | 3553 | 14.3 |
| ConMamba, Attentive, LayerNorm conv | 10.38 | 15.55 ± 0.12 | 36.85 ± 0.16 | 15.87 ± 0.12 | 37.91 ± 0.22 | 3944 | 14.2 |
| ConMamba, Attentive, packed 30-120 s | 10.38 | 16.02 ± 0.12 | 37.94 ± 0.19 | 16.36 ± 0.14 | 38.85 ± 0.27 | 3462 | 14.3 |
| Conformer, packed 30-120 s | 9.85 | 16.22 ± 0.08 | 36.61 ± 0.29 | 16.53 ± 0.08 | 37.68 ± 0.38 | 1932 | 9.6 |
| Conformer, 5 x 256 | 0.060 | 0.017 | 0.072 | 0.003 |
| ConMamba, Attentive Mamba mixer | 0.067 | 0.036 | 0.096 | 0.014 |
| ConMamba, Attentive, LayerNorm conv | 0.079 | 0.052 | 0.081 | 0.011 |
| ConMamba, Attentive, packed 30-120 s | 0.207 | 0.314 | 0.205 | 0.101 |
| Conformer, packed 30-120 s | 0.354 | 0.032 | 0.305 | 0.005 |

Long-input WER: see the tables in the long-form section above (rows "LayerNorm conv" and "packed 30-120 s").
Welch p-values, packed ConMamba (attentive) against packed Conformer, per seed:

| Set | ConMamba, packed | Conformer, packed | p |
|---|---|---|---|
| test-clean, utterances | 16.52 / 16.21 / 16.36 | 16.61 / 16.45 / 16.55 | 0.19 |
| test-other, utterances | 39.20 / 38.68 / 38.71 | 38.09 / 37.57 / 37.35 | 0.015 |
| test-clean, ~480 s | 16.12 / 15.70 / 15.78 | 16.06 / 15.90 / 15.83 | 0.67 |
| test-other, ~480 s | 36.98 / 36.84 / 36.82 | 36.43 / 36.52 / 36.07 | 0.048 |

Reading:

- LayerNorm does not fix it: +16% at ~480 s with the same seed spread as BatchNorm (test-other sd 3.4). This was
  expected, since BatchNorm in eval mode is a fixed per-channel affine map that does not depend on input length.
- Packed training removes the loss for both architectures: WER at ~480 s is 3-5% lower than on single utterances,
  and the seed spread on test-other at ~480 s drops from 3.7 to 0.1. The earlier long-input loss of ConMamba was
  therefore a train/test length mismatch, not a property of the mixer.
- Trained the same way, ConMamba and the Conformer are equal on long input within ~0.5 point (test-clean ~480 s
  15.87 vs 15.93; test-other 36.88 vs 36.34, p = 0.048 in the Conformer's favour). The Conformer stays ~1 point
  better on test-other utterances; both lose ~0.5-1.3 points on single utterances relative to unpacked training.
- What ConMamba keeps is cost: 1.5 GiB peak versus 14.5 GiB on ~10 min pieces, ~22 s versus ~41 s to decode the
  test-other ~480 s set, and ~1.8x the training throughput on packed data (3462 vs 1932 audio-s/s).

