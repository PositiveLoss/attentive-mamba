# Attentive Mamba

Implementation of the block from Chien et al., [*Attentive Mamba: Channel-wise Local Attention for Speech Recognition*](https://www.isca-archive.org/interspeech_2026/chien26_interspeech.pdf) (Interspeech 2026, [doi:10.21437/Interspeech.2026-1708](https://doi.org/10.21437/Interspeech.2026-1708)), with a CTC speech recogniser, baselines and dual-GPU training.

The local attention replaces the causal convolution **inside** the official Mamba2 block. Everything else in the block, including the CUDA SSD scan, is the official `mamba_ssm` code.

**Status:** the architecture is implemented and verified. The published WERs are **not** reproduced; see [docs/PROGRESS.md](docs/PROGRESS.md) for what was run and [docs/PAPER_ANALYSIS.md](docs/PAPER_ANALYSIS.md) for what the paper leaves open, including parameter counts that its description cannot account for.

## Install

Linux, NVIDIA GPU, [uv](https://docs.astral.sh/uv/):

```bash
scripts/setup_environment.sh   # Python 3.12, torch 2.7.1+cu126, mamba-ssm 2.3.2.post1, causal-conv1d 1.7.0
.venv/bin/python -m pytest -q
ATTMAMBA_TEST_TF32=1 .venv/bin/python -m pytest -q tests/test_mamba2_parity.py   # default matmul mode
```

Versions are pinned because the prebuilt Mamba wheels only load with torch 2.7. CUDA and two-GPU tests skip themselves when the hardware is missing.

## Use the block

```python
import torch
from attentive_mamba import AttentiveMamba2, Mamba2Reference

block = AttentiveMamba2(d_model=256, d_state=64, expand=2, window=4).cuda()
y = block(torch.randn(2, 400, 256, device="cuda"))   # (batch, time, d_model), causal

oracle = Mamba2Reference(256, window=4).double()     # pure PyTorch, CPU, same state_dict
oracle.load_state_dict(block.state_dict())
```

The block is causal. `encoder.py` makes it bidirectional.

## Train and evaluate

Download LibriSpeech from https://www.openslr.org/12 and set `data.root` to the `LibriSpeech` directory.

```bash
scripts/train_single_gpu.sh configs/attentive_mamba_small.yaml runs/att data.root=/path/LibriSpeech
scripts/train_ddp.sh        configs/attentive_mamba_small.yaml runs/att2 "data.train=[train-clean-100,train-clean-360,train-other-500]"
scripts/evaluate.sh runs/att          # WER, latency, RTF -> runs/att/eval.json
experiments/run_ablation.sh           # six models on train-clean-100, one per GPU
scripts/benchmark.sh                  # speed and memory tables
tensorboard --logdir runs
```

Any config field can be overridden as `section.key=value`. Rerunning a command with the same output directory resumes it, mid-epoch if needed.

## Layout

| Path | Content |
|---|---|
| `src/attentive_mamba/attention.py`, `causal_conv.py` | Eqs. 4-5, reference and portable backends |
| `src/attentive_mamba/triton_attention.py` | fused CUDA forward and backward |
| `src/attentive_mamba/mamba2.py` / `mamba2_reference.py` | native block / pure-PyTorch oracle |
| `src/attentive_mamba/{frontend,encoder,ctc,data,train,evaluate}.py` | recogniser |
| `docs/` | paper analysis, architecture, plan, progress and results |
| `experiments/legacy/` | the starter's external adapter, kept for reference; not the paper's design |

## License

MIT, see [LICENSE](LICENSE), except as noted here. `src/attentive_mamba/mamba2.py` and `mamba2_reference.py` contain portions adapted from [Mamba](https://github.com/state-spaces/mamba) by Tri Dao and Albert Gu, licensed under Apache 2.0 ([copy](LICENSES/Apache-2.0-mamba.txt)); the changes are stated at the top of each file. The `mamba-ssm` package itself is installed as a dependency.
