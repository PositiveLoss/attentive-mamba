"""Full training-step throughput (features -> loss -> AdamW) on synthetic audio.
Run directly for one GPU, or under torchrun for DDP (per-GPU batch is held constant)."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, ctc_loss_sum
from attentive_mamba.train import AMP

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--suite", default="all")
a = ap.parse_args()
world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(rank)
if world > 1:
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))


def run(batch, sec, prec="bf16", n=15, **model):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = CTCModel(Config.from_dict({"model": model}), 257).cuda()
    net = DDP(m, device_ids=[rank], gradient_as_bucket_view=True) if world > 1 else m
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5, fused=True)
    sc = GradScaler("cuda", enabled=prec == "fp16", init_scale=1024)
    wav = torch.randn(batch, int(16000 * sec), device="cuda")
    L = torch.full((batch,), wav.shape[1], device="cuda")
    k = int(sec * 4)
    tgt = torch.randint(1, 257, (batch, k), device="cuda")
    tl = torch.full((batch,), k, device="cuda")

    def step():
        with torch.autocast("cuda", dtype=AMP[prec], enabled=AMP[prec] is not None):
            lp, ln = net(wav, L)
        sc.scale(ctc_loss_sum(lp, ln, tgt, tl) / (batch * k)).backward()
        sc.step(opt)
        sc.update()
        opt.zero_grad()

    r = dict(world=world, batch_per_gpu=batch, seconds=sec, precision=prec, **model)
    try:
        for _ in range(5):
            step()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            step()
        torch.cuda.synchronize()
        t = (time.perf_counter() - t) / n
        r |= dict(
            step_ms=1e3 * t,
            audio_sec_per_sec=world * batch * sec / t,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
    except torch.OutOfMemoryError:
        r["error"] = "OOM"
    if rank == 0:
        print(json.dumps(r), flush=True)
    return r


A: dict[str, Any] = dict(architecture="attentive_mamba")
M: dict[str, Any] = dict(architecture="mamba2")
rows = []
if a.suite == "all":
    for arch in (A, M):
        for p in ("fp32", "fp16", "bf16"):
            rows.append(run(32, 12, p, **arch))
    for w in (2, 8):
        rows.append(run(32, 12, attention_window=w, **A))
    rows.append(run(32, 12, bidirectional=False, **A))
    rows.append(run(32, 12, bidirectional=False, **M))
    rows.append(run(32, 12, grad_checkpoint=True, **A))
for arch in (A, M):
    for b in (8, 16, 64, 96):
        rows.append(run(b, 12, **arch))
    for s in (3, 6, 24):
        rows.append(run(32, s, **arch))
if world > 1 and a.suite == "ddp":
    rows.append(run(32, 12, **A))
    rows.append(run(32, 12, **M))
if rank == 0:
    Path(a.out).write_text(json.dumps(rows, indent=1))
if world > 1:
    dist.destroy_process_group()
