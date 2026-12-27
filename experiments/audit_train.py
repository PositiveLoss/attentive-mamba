"""Score every training clip with a trained model, to find clips whose transcript does not match the audio.

For each clip (the run's training manifests, same duration filter, no packing or mixing, no augmentation):
greedy hypothesis with language tags, and the CTC loss of the reference transcript per target token (high when the
transcript and the audio disagree). Rows go to OUT/shard<k>.jsonl; finished ids are skipped on restart.

Usage: audit_train.py RUN_DIR OUT_DIR [--ckpt best.pt] [--shard K --shards N] [--batch-seconds 800] [--train M ...]
(one GPU per shard: CUDA_VISIBLE_DEVICES=k)
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from attentive_mamba.config import Config
from attentive_mamba.ctc import BLANK, CTCModel, greedy_decode
from attentive_mamba.data import BucketBatchSampler, SpeechDataset, collate, load_manifest
from attentive_mamba.train import AMP, build_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--batch-seconds", type=float, default=800)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--train", nargs="+", default=None, help="manifests to score instead of the run's training sets")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(ck["config"])
    tok = build_tokenizer(cfg, run, None)
    model = CTCModel(cfg, tok.vocab_size)
    model.load_state_dict(ck["model"])
    model.cuda().eval()
    amp = AMP[cfg.train.precision]

    items = []
    for s in a.train or cfg.data.train:
        for i in load_manifest(cfg.data.root, s):
            if cfg.data.min_seconds <= i["seconds"] <= cfg.data.max_seconds:
                i["set"] = s
                items.append(i)
    items = items[a.shard :: a.shards][: a.limit]
    path = out / f"shard{a.shard}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):  # a line cut by a crash
                done.add(json.loads(line)["id"])
    items = [i for i in items if i["id"] not in done]
    print(f"shard {a.shard}: {len(items)} clips to score ({len(done)} done)", flush=True)
    ds = SpeechDataset(cfg.data.root, items, tok)
    dl = DataLoader(
        ds,
        batch_sampler=BucketBatchSampler([i["seconds"] for i in items], a.batch_seconds, shuffle=False),
        collate_fn=collate,
        num_workers=10,
        prefetch_factor=4,
    )
    t0, audio, n = time.time(), 0.0, 0
    with open(path, "a") as f, torch.no_grad():
        for b in dl:
            wav, wl = b["wav"].cuda(non_blocking=True), b["wav_lengths"].cuda()
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                lp, m = model(wav, wl)
            tg, tl = b["targets"].cuda(), b["target_lengths"].cuda()
            loss = F.ctc_loss(lp.transpose(0, 1), tg, m, tl, blank=BLANK, reduction="none", zero_infinity=False)
            blank = (lp.argmax(-1) == BLANK).float()
            mask = torch.arange(lp.shape[1], device=lp.device)[None] < m[:, None]
            blank_frac = ((blank * mask).sum(1) / m.clamp(min=1)).tolist()
            # Mean max log-probability over non-blank argmax frames: the model's own confidence.
            top = lp.max(-1).values
            nb = (1 - blank) * mask
            conf = ((top * nb).sum(1) / nb.sum(1).clamp(min=1)).tolist()
            hyps = greedy_decode(lp, m)
            for k, (idx, h) in enumerate(zip(b["index"], hyps, strict=True)):
                it = items[idx]
                segs = tok.segments(h)
                row = dict(
                    id=it["id"],
                    set=it["set"],
                    lang=it.get("language"),
                    seconds=round(it["seconds"], 3),
                    ref=it["text"],
                    hyp=" ".join(t for _, t in segs if t),
                    hyp_langs=[x for x, _ in segs],
                    nll=round(loss[k].item() / max(1, tl[k].item()), 4),
                    ntok=tl[k].item(),
                    frames=m[k].item(),
                    blank=round(blank_frac[k], 4),
                    conf=round(conf[k], 4),
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            audio += float(wl.sum()) / 16000
            n += len(hyps)
            if n % 20000 < len(hyps):
                f.flush()
                el = time.time() - t0
                print(f"{n}/{len(items)} clips, {audio / el:.0f} audio-s/s, {el / 60:.1f} min", flush=True)
    print(f"done: {n} clips, {audio / 3600:.1f} h in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
