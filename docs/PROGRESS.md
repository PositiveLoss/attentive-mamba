# Progress

Last updated 2026-12-16.

## Done
- Paper analysis, with ambiguities and inconsistencies (PAPER_ANALYSIS.md).
- Attention operator, pure-PyTorch Mamba2 oracle, native AttentiveMamba2, fused Triton attention.
- Bidirectional encoder, log-Mel frontend, CTC training, evaluation, DDP, checkpoint recovery.
- Block and model benchmarks.

## Running
- Six-model ablation on train-clean-100 (`experiments/run_ablation.sh`, 30 epochs, one seed each). WER, latency and RTF table to be added from `experiments/summarize.py` when it ends.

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
