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
