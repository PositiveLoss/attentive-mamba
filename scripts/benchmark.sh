#!/usr/bin/env bash
# Regenerates benchmarks/results_*.json. Needs idle GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
.venv/bin/python benchmarks/bench_block.py --out benchmarks/results_block.json
.venv/bin/python benchmarks/bench_model.py --out benchmarks/results_model_1gpu.json
.venv/bin/torchrun --standalone --nproc_per_node=2 benchmarks/bench_model.py --suite ddp --out benchmarks/results_model_2gpu.json
