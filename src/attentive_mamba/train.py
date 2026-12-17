"""CTC training. Single GPU: python -m attentive_mamba.train --config C --out DIR
Two GPUs: torchrun --standalone --nproc_per_node=2 -m attentive_mamba.train ...
Re-running with the same --out resumes from DIR/last.pt, mid-epoch if necessary.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import yaml
from torch.amp.grad_scaler import GradScaler
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .config import Config
from .ctc import CTCModel, ctc_loss_sum, greedy_decode, word_errors
from .data import (
    BPETokenizer,
    BucketBatchSampler,
    CharTokenizer,
    SpeechDataset,
    collate,
    load_manifest,
    pack_consecutive,
)

AMP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


def build_tokenizer(cfg: Config, out: Path, train_items, rank=0):
    if cfg.data.tokenizer == "char":
        return CharTokenizer()
    path = out / "bpe.model"
    if rank == 0 and not path.exists():
        BPETokenizer.train((i["text"] for i in train_items), cfg.data.vocab_size, path)
    if dist.is_initialized():
        dist.barrier()
    return BPETokenizer(str(path))


def param_groups(model, weight_decay):
    """No decay for norms, biases, and the parameters Mamba2 flags (_no_weight_decay)."""
    decay, rest = [], []
    for p in model.parameters():
        (rest if p.ndim < 2 or getattr(p, "_no_weight_decay", False) else decay).append(p)
    return [dict(params=decay, weight_decay=weight_decay), dict(params=rest, weight_decay=0.0)]


def lr_at(step, total, t):
    if step < t.warmup_steps:
        return t.lr * (step + 1) / t.warmup_steps
    frac = min(1.0, (step - t.warmup_steps) / max(1, total - t.warmup_steps))
    return t.lr * (t.min_lr_ratio + (1 - t.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


@torch.no_grad()
def evaluate(model, loader, dataset, tokenizer, amp, device, hyp_path=None) -> dict[str, Any]:
    """Greedy CTC WER over this rank's shard, summed across ranks."""
    model.eval()
    refs, hyps, ids, nll, toks = [], [], [], 0.0, 0
    for b in loader:
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            lp, n = model(b["wav"].to(device, non_blocking=True), b["wav_lengths"].to(device))
        nll += ctc_loss_sum(lp, n, b["targets"].to(device), b["target_lengths"].to(device)).item()
        toks += b["target_lengths"].sum().item()
        hyps += [tokenizer.decode(h) for h in greedy_decode(lp, n)]
        refs += [dataset.items[i]["text"] for i in b["index"]]
        ids += [dataset.items[i]["id"] for i in b["index"]]
    model.train()
    stats = torch.tensor([*word_errors(refs, hyps), nll, toks], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(stats)
    if hyp_path:
        Path(hyp_path).write_text(
            "".join(json.dumps(dict(id=i, ref=r, hyp=h)) + "\n" for i, r, h in zip(ids, refs, hyps, strict=True))
        )
    e, w, nll, toks = stats.tolist()
    return dict(
        wer=100 * e / w,
        errors=int(e),
        words=int(w),
        nll_per_token=nll / toks,
        samples=list(zip(refs, hyps, strict=True))[:3],
    )


def save(path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)  # atomic: a kill during saving cannot corrupt the previous checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("overrides", nargs="*", help="section.key=value")
    args = ap.parse_args()
    cfg, out = Config.load(args.config, args.overrides), Path(args.out)
    t = cfg.train

    ddp = "RANK" in os.environ
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    torch.cuda.set_device(local)  # also selects the device Triton launches on
    device = torch.device("cuda", local)
    if ddp:
        dist.init_process_group("nccl", device_id=device)
        probe = torch.tensor([rank + 1.0], device=device)
        dist.all_reduce(probe)
        assert probe.item() == world * (world + 1) / 2, "NCCL all_reduce returned a wrong result"
    main_rank = rank == 0
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    if ddp:
        dist.barrier()
    torch.backends.cudnn.benchmark = False  # input shapes change every batch

    # Rank 0 builds cached manifests first so ranks never race on them.
    if ddp and not main_rank:
        dist.barrier()
    train_items = [
        i
        for s in cfg.data.train
        for i in load_manifest(cfg.data.root, s)
        if cfg.data.min_seconds <= i["seconds"] <= cfg.data.max_seconds
    ][: cfg.data.max_train_utts]
    valid_items = [i for s in cfg.data.valid for i in load_manifest(cfg.data.root, s)][: cfg.data.max_valid_utts]
    if ddp and main_rank:
        dist.barrier()
    tok = build_tokenizer(cfg, out, train_items, rank)
    # Packed after the tokenizer is trained, so the BPE model matches the unpacked runs.
    train_items = pack_consecutive(train_items, cfg.data.concat_prob, cfg.data.concat_max_seconds, t.seed)
    train_set, valid_set = (SpeechDataset(cfg.data.root, i, tok) for i in (train_items, valid_items))
    sampler = BucketBatchSampler([i["seconds"] for i in train_items], t.batch_seconds, t.seed, rank, world)
    kw: dict[str, Any] = dict(collate_fn=collate, num_workers=cfg.data.num_workers, pin_memory=True)
    loader = DataLoader(train_set, batch_sampler=sampler, prefetch_factor=4, **kw)
    valid_loader = DataLoader(
        valid_set,
        batch_sampler=BucketBatchSampler(
            [i["seconds"] for i in valid_items], t.batch_seconds, 0, rank, world, shuffle=False
        ),
        **kw,
    )

    torch.manual_seed(t.seed)
    model = CTCModel(cfg, tok.vocab_size).to(device)
    opt = torch.optim.AdamW(param_groups(model, t.weight_decay), lr=t.lr, betas=(t.betas[0], t.betas[1]), fused=True)
    scaler = GradScaler("cuda", enabled=t.precision == "fp16", init_scale=2.0**12)
    amp = AMP[t.precision]
    start_epoch = start_batch = step = 0
    best = float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, start_batch, step, best = ck["epoch"], ck["batch"], ck["step"], ck["best"]
        if ck["world"] != world and start_batch:
            raise RuntimeError("mid-epoch resume needs the same number of GPUs")
    net = DistributedDataParallel(model, device_ids=[local], gradient_as_bucket_view=True) if ddp else model

    total = t.epochs * (len(sampler) // t.grad_accum)
    tb = SummaryWriter(out / "tb") if main_rank else None
    log_file = open(out / "log.jsonl", "a") if main_rank else None  # noqa: SIM115 - open for the whole run

    def log(kind, **v):
        if log_file is not None and tb is not None:
            log_file.write(json.dumps(dict(kind=kind, step=step, **v)) + "\n")
            log_file.flush()
            print(kind, step, {k: round(x, 5) if isinstance(x, float) else x for k, x in v.items()}, flush=True)
            for k, x in v.items():
                if isinstance(x, (int, float)):
                    tb.add_scalar(f"{kind}/{k}", x, step)

    def checkpoint(epoch, batch):
        if main_rank:
            save(
                out / "last.pt",
                model=model.state_dict(),
                opt=opt.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                batch=batch,
                step=step,
                best=best,
                world=world,
                config=cfg.to_dict(),
            )
        if ddp:
            dist.barrier()

    log(
        "start",
        params=sum(p.numel() for p in model.parameters()),
        total_steps=total,
        utts=len(train_items),
        world=world,
        resumed_batch=start_batch,
    )
    stop = t.max_steps is not None and step >= t.max_steps
    epoch = start_epoch
    while epoch < t.epochs and not stop:
        sampler.set_epoch(epoch, start_batch)
        n_batches = len(sampler) // t.grad_accum * t.grad_accum
        model.train()
        acc = torch.zeros(3, device=device)  # nll, tokens, audio seconds
        tic = time.perf_counter()
        toks_step = 0
        for bi, b in enumerate(loader, start_batch):
            if bi >= n_batches:
                break
            if bi % t.grad_accum == 0:
                toks_step = 0
                torch.manual_seed((t.seed * 1_000_003 + step) * 64 + rank)  # dropout/SpecAugment resume exactly
            last = (bi + 1) % t.grad_accum == 0
            # DDP only needs to synchronise on the micro-batch that completes the step.
            with net.no_sync() if isinstance(net, DistributedDataParallel) and not last else contextlib.nullcontext():
                with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                    lp, n = net(b["wav"].to(device, non_blocking=True), b["wav_lengths"].to(device, non_blocking=True))
                loss = ctc_loss_sum(lp, n, b["targets"].to(device), b["target_lengths"].to(device))
                scaler.scale(loss * 1e-3).backward()  # 1e-3 keeps sums in range; undone below
            nt = b["target_lengths"].sum().item()
            toks_step += nt
            acc += torch.stack(
                [loss.detach(), loss.new_tensor(nt), loss.new_tensor(b["wav_lengths"].sum().item() / 16000)]
            )
            if not last:
                continue
            # Normalise by target tokens over all ranks and micro-batches: the gradient equals that
            # of the per-token mean loss, however tokens are split. DDP averages, hence * world.
            tokens = torch.tensor(float(toks_step), device=device)
            if ddp:
                dist.all_reduce(tokens)
            scaler.unscale_(opt)
            scale = 1e3 * world / tokens.item()
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.clip_norm)
            lr = lr_at(step, total, t)
            for g in opt.param_groups:
                g["lr"] = lr
            if scaler.is_enabled():
                scaler.step(opt)
            elif torch.isfinite(gnorm):
                opt.step()
            else:
                log("nonfinite_grad_skipped")
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % t.log_every == 0:
                if ddp:
                    dist.all_reduce(acc)
                nll, toks, secs = acc.tolist()
                dt = time.perf_counter() - tic
                log(
                    "train",
                    loss=nll / toks,
                    lr=lr,
                    grad_norm=gnorm.item(),
                    epoch=epoch,
                    audio_sec_per_sec=secs / dt,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                acc.zero_()
                tic = time.perf_counter()
            if step % t.save_every == 0:
                checkpoint(epoch, bi + 1)
            if t.max_steps is not None and step >= t.max_steps:
                stop = True
                checkpoint(epoch, bi + 1)
                break
        start_batch = 0
        if not stop:
            epoch += 1
        if stop or epoch % t.valid_every_epochs == 0 or epoch == t.epochs:
            r = evaluate(model, valid_loader, valid_set, tok, amp, device)
            log("valid", epoch=epoch, **r)
            if r["wer"] < best:
                best = r["wer"]
                if main_rank:
                    save(out / "best.pt", model=model.state_dict(), config=cfg.to_dict(), step=step, wer=best)
        if not stop:
            checkpoint(epoch, 0)
    log("done", best_wer=best)
    if log_file is not None and tb is not None:
        log_file.close()
        tb.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
