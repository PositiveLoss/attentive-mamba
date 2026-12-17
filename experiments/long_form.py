"""Long-form recognition: test utterances of one speaker concatenated in reading order.

Every target length re-cuts the whole test set, so all lengths are scored on the same words.
Usage: long_form.py OUT.json RUN_DIR [RUN_DIR ...]      (one GPU; results are appended per run)
"""

import json
import sys
import time
from itertools import groupby
from pathlib import Path

import soundfile as sf
import torch

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel, greedy_decode, word_errors
from attentive_mamba.data import load_manifest
from attentive_mamba.train import AMP, build_tokenizer

ROOT = "/data/librispeech/LibriSpeech"
SPLITS = ("test-clean", "test-other")
TARGETS = (0, 30, 60, 120, 240, 480)  # 0 = the original utterances
BATCH_SECONDS = 400


def segments(items, target):
    """Consecutive utterances of each speaker, packed until each piece reaches ``target`` seconds."""
    out = []
    for _, group in groupby(sorted(items, key=lambda i: i["id"]), key=lambda i: i["id"].split("-")[0]):
        cur = []
        for it in group:
            cur.append(it)
            if sum(i["seconds"] for i in cur) >= target:
                out.append(cur)
                cur = []
        if cur:  # a short remainder joins the previous piece of the same speaker
            if out and out[-1][0]["id"].split("-")[0] == cur[0]["id"].split("-")[0] and target:
                out[-1] += cur
            else:
                out.append(cur)
    return out


@torch.no_grad()
def score(model, amp, tok, audio, segs):
    order = sorted(range(len(segs)), key=lambda k: -sum(i["seconds"] for i in segs[k]))
    hyps, t0 = [""] * len(segs), time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    k = 0
    while k < len(order):
        longest = sum(i["seconds"] for i in segs[order[k]])
        batch = order[k : k + max(1, int(BATCH_SECONDS // longest))]
        wavs = [torch.cat([audio[i["id"]] for i in segs[j]]) for j in batch]
        n = torch.tensor([len(w) for w in wavs], device="cuda")
        x = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True).cuda()
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            lp, m = model(x, n)
        for j, h in zip(batch, greedy_decode(lp, m), strict=True):
            hyps[j] = tok.decode(h)
        k += len(batch)
    torch.cuda.synchronize()
    refs = [" ".join(i["text"] for i in s) for s in segs]
    e, w = word_errors(refs, hyps)
    return dict(
        wer=100 * e / w,
        words=w,
        segments=len(segs),
        mean_seconds=sum(i["seconds"] for s in segs for i in s) / len(segs),
        seconds=time.perf_counter() - t0,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def main():
    out = Path(sys.argv[1])
    results = json.loads(out.read_text()) if out.exists() else {}
    data = {s: load_manifest(ROOT, s) for s in SPLITS}
    audio = {
        i["id"]: torch.from_numpy(sf.read(f"{ROOT}/{i['path']}", dtype="float32")[0]) for s in SPLITS for i in data[s]
    }
    for run in map(Path, sys.argv[2:]):
        if str(run) in results:
            continue
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        cfg = Config.from_dict(ck["config"])
        tok = build_tokenizer(cfg, run, None)
        model = CTCModel(cfg, tok.vocab_size)
        model.load_state_dict(ck["model"])
        model.cuda().eval()
        res = {}
        for s in SPLITS:
            for t in TARGETS:
                try:
                    r = score(model, AMP[cfg.train.precision], tok, audio, segments(data[s], t))
                except torch.OutOfMemoryError:
                    r = dict(error="OOM")
                torch.cuda.empty_cache()
                res[f"{s}@{t}"] = r
                print(run.name, s, t, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        results[str(run)] = res
        out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
