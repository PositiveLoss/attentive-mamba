"""Latency and memory of attention backends and whole blocks. Writes JSON next to stdout table."""

import argparse
import json
import time
from pathlib import Path

import torch
from mamba_ssm import Mamba2

from attentive_mamba import AttentiveMamba2, ChannelWiseLocalAttention


def measure(mod, x, dtype, n=20):
    scaler = 1024.0

    def step():
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            return mod(x)

    for _ in range(4):
        (step().float().square().mean() * scaler).backward()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    f = b = 0.0
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        y.backward(torch.ones_like(y))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        f += t1 - t0
        b += t2 - t1
        del y
    peak = torch.cuda.max_memory_allocated() - base
    y = step()
    held = torch.cuda.memory_allocated() - base
    del y
    return dict(fwd_ms=1e3 * f / n, bwd_ms=1e3 * b / n, peak_mib=peak / 2**20, held_mib=held / 2**20)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="benchmarks/results_block.json")
    a = p.parse_args()
    rows = []
    for b, t in [(8, 400), (32, 400), (64, 400), (8, 1600), (8, 3200)]:
        mods = {
            f"attn/{k}": (lambda k=k: ChannelWiseLocalAttention(640, 4, backend=k), 640)
            for k in ("unfold", "offset", "sdpa", "triton")
        }
        mods |= {
            "block/official-fused": (lambda: Mamba2(256, d_state=64), 256),
            "block/official-unfused": (lambda: Mamba2(256, d_state=64, use_mem_eff_path=False), 256),
        }
        for k in ("offset", "triton"):
            for fused in (True, False):
                mods[f"block/attentive-{k}-{'fused' if fused else 'unfused'}"] = (
                    lambda k=k, fused=fused: AttentiveMamba2(256, attn_backend=k, use_mem_eff_path=fused),
                    256,
                )
        for name, (mk, d) in mods.items():
            for dt in (None, torch.float16, torch.bfloat16):
                if name.startswith("attn") and dt is not None:  # direct op: feed the dtype itself
                    x = torch.randn(b, t, d, device="cuda", dtype=dt, requires_grad=True)
                else:
                    x = torch.randn(b, t, d, device="cuda", requires_grad=True)
                torch.manual_seed(0)
                try:
                    r = measure(mk().cuda(), x, dt)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    r = dict(error="OOM")
                r = dict(name=name, batch=b, time=t, dtype=str(dt or torch.float32)[6:], **r)
                rows.append(r)
                print(json.dumps(r), flush=True)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, rows=rows)
    Path(a.out).write_text(json.dumps(result, indent=1))


main()
