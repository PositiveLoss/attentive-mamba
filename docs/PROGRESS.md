# Progress

Last updated 2026-12-16.

## Done
- Paper analysis, with ambiguities and inconsistencies (PAPER_ANALYSIS.md).
- Attention operator, pure-PyTorch Mamba2 oracle, native AttentiveMamba2, fused Triton attention.
- Bidirectional encoder, log-Mel frontend, CTC training, evaluation, DDP, checkpoint recovery.
- Block and model benchmarks.

## Running
- Seeds 1 and 2 of `attentive_w4_bi` and `mamba2_bi` (`experiments/run_seeds.sh`).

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

## Tests (2026-12-16)
| Files | Result |
|---|---|
| attention, causality, gradients | 90 passed |
| Mamba2 parity, IEEE float32 | 53 passed |
| Mamba2 parity, default TF32 | 53 passed |
| encoder, CTC, data | 17 passed |
| DDP gradient = single-GPU gradient | 1 passed |

These ran in separate sessions; one run of the whole suite is still to do once the GPUs are free.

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
