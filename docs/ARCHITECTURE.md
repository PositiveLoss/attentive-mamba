# Architecture

## Block (`src/attentive_mamba/mamba2.py`)

`AttentiveMamba2` subclasses `mamba_ssm.Mamba2` 2.3.2.post1, deletes its `conv1d`, and adds `local_attn`. Every other parameter is created by the official constructor (checked by `test_only_the_local_mixer_changes`). Small model, d_model = 256:

| Stage | Shape | Code |
|---|---|---|
| input | (B, T, 256) | |
| `in_proj` | (B, T, 1160) = z 512, xBC 640, dt 8 | official |
| Q, K, V: depth-wise causal conv | 3 x (B, T, 640) | `local_attn.qkv`, weight (3, 640, 4) |
| scores, softmax over lags | (B, T, 4) | Eq. 5 |
| attended xBC, then SiLU | (B, T, 640) | |
| split | x (B, T, 8, 64), B (B, T, 1, 64), C (B, T, 1, 64) | |
| SSD scan with dt = softplus(dt + dt_bias), A = -exp(A_log), D skip | (B, T, 8, 64) | official kernel |
| RMSNorm(y * SiLU(z)) | (B, T, 512) | official kernel |
| `out_proj` | (B, T, 256) | official |

Two SSD paths, same result:
- `use_mem_eff_path=True` (default): the official fused conv+scan+gate+norm+projection kernel. That kernel insists on a convolution, so it receives an identity kernel `[0, 1]` and only applies the SiLU.
- `False`: the separate official ops.

## Three implementations

| | Purpose | Device, dtype |
|---|---|---|
| `local_attention_reference` + `Mamba2Reference` | correctness oracle: literal loops over Eq. 5 and the SSM recurrence | any, float64 |
| `unfold`, `offset`, `sdpa` attention backends | portable autograd versions | any |
| `triton` backend + official SSD | training and inference | CUDA |

Verification chain: official Mamba2 = `Mamba2Reference(conv)`, so the oracle's SSM, gating and norm are right; scalar-loop Eqs. 4-5 = `local_attention_reference`, so the oracle's attention is right; `Mamba2Reference(attention)` = `AttentiveMamba2`.

### Triton attention
Forward: conv kernel writes Q/K/V, attention kernel reads them. Autograd keeps only the input view and the (B, T, w) weights; Q/K/V are recomputed in backward. Arithmetic is float32 for any input dtype. Four small kernels handle backward. Gradients are written by hand, hence the float64 comparison tests.

## Tolerances

| Comparison with the float64 oracle | Outputs | Gradients (relative norm) |
|---|---|---|
| Attention op, float32 | 2e-5 | 2e-5 |
| Whole block, IEEE float32 matmuls | 2e-5 | 3e-5 |
| Whole block, default TF32 matmuls | 3e-3 | 5e-3 |

The TF32 row is a property of the official SSD kernels: Triton's `tl.dot` uses TF32 (10-bit mantissa) unless `TRITON_F32_DEFAULT=ieee`. The unmodified official Mamba2 shows the same ~1e-3 error. Training uses the default.

## Encoder (`encoder.py`, `frontend.py`, `ctc.py`)

log-Mel (80) -> SpecAugment -> 2 x Conv2d(3x3, stride 2) + ReLU -> linear -> 18 x [x + dropout(Bi(RMSNorm(x)))] -> RMSNorm -> linear -> CTC.

Bi(x) = f(x) + rev(f(rev(x))), with one shared f by default. `rev` reverses each utterance within its own length, so padding always trails. All blocks are causal in their own direction, so outputs at valid frames do not depend on padding (tested).

## Limitations
- No streaming `step()` for the attentive block.
- The *official* Mamba2 conv kernel needs an `in_proj` width divisible by 8 (heads a multiple of 8). d_model 256 and 512 are fine.
- Only right padding is supported.
