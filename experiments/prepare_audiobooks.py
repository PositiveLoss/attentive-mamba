"""Turn Yehor/audiobooks-xxl-asr (parquet shards, Ogg Opus audio, Parakeet pseudo-labels) into a yodas-xl manifest.

Usage: prepare_audiobooks.py ROOT [--workers 16] [--shards 2145]
Downloads each shard from the Hub, writes ROOT/audiobooks/<shard>/<n>.ogg, deletes the shard, and writes
ROOT/train-audiobooks.jsonl (paths relative to ROOT); prints what each filter dropped. Restartable: a shard whose
rows are in ROOT/audiobooks/<shard>.jsonl is not downloaded again.
Kept: text_language uk/ru; no mixed_script or code_switching flag (Ukrainian and Russian spelling mixed by the
recogniser); [Music]-style tags removed; 1-30 s; 4-25 characters per second. Opus that libsndfile rejects is decoded
with ffmpeg and stored as FLAC. The rows of a shard are shuffled clips (not in book order); recording_id is the
shard, so packing joins clips of one shard.
"""

import argparse
import collections
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO = "Yehor/audiobooks-xxl-asr"
TAG = re.compile(r"\[[^\]]*\]")
COLS = ["audio", "transcription", "text_language", "duration", "mixed_script", "code_switching", "source_shard"]


def shard(args):
    k, root = args
    name = f"{k:05d}"
    done = root / "audiobooks" / f"{name}.jsonl"
    if done.exists():
        try:  # a power cut can leave it empty
            lines = done.read_text().splitlines()
            return [json.loads(x) for x in lines[1:]], collections.Counter(json.loads(lines[0]))
        except (IndexError, ValueError):
            done.unlink()
    out_dir = root / "audiobooks" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, drop = [], collections.Counter()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for attempt in range(5):
            try:
                path = hf_hub_download(REPO, f"data/train-{name}.parquet", repo_type="dataset", local_dir=tmp)
                break
            except Exception:
                if attempt == 4:
                    raise
        table = pq.read_table(path, columns=COLS).to_pylist()
    for n, r in enumerate(table):
        lang = r["text_language"]
        text = " ".join(TAG.sub(" ", r["transcription"] or "").split())
        sec = r["duration"]
        if lang not in ("uk", "ru"):
            drop["language"] += 1
        elif r["mixed_script"] or r["code_switching"]:
            drop["mixed"] += 1
        elif not text:
            drop["empty"] += 1
        elif not 1.0 <= sec <= 30.0:
            drop["duration"] += 1
        elif not 4 <= len(text) / sec <= 25:
            drop["rate"] += 1
        else:
            rel = f"audiobooks/{name}/{n}.ogg"
            (root / rel).write_bytes(r["audio"]["bytes"])
            try:
                sf.read(root / rel, dtype="float32")
            except sf.LibsndfileError:
                pcm = subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", str(root / rel), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                    capture_output=True,
                ).stdout
                (root / rel).unlink()
                if not pcm:
                    drop["undecodable"] += 1
                    continue
                rel = rel[:-4] + ".flac"
                sf.write(root / rel, np.frombuffer(pcm, np.int16), 16000)
                drop["flac (kept)"] += 1
            rows.append(
                dict(
                    id=f"ab_{name}_{n}",
                    path=rel,
                    seconds=round(sec, 3),
                    text=text,
                    language=lang,
                    recording_id=f"ab_{r['source_shard']}",
                )
            )
    with open(str(done) + ".tmp", "w") as f:
        f.write(json.dumps(dict(drop)) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.sync()  # the clips too, before the shard counts as done
    Path(str(done) + ".tmp").rename(done)
    return rows, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shards", type=int, default=2145)
    a = ap.parse_args()
    (a.root / "audiobooks").mkdir(parents=True, exist_ok=True)
    rows, drop, hours = [], collections.Counter(), collections.Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (r, d) in enumerate(ex.map(shard, [(k, a.root) for k in range(a.shards)])):
            rows += r
            drop += d
            if i % 50 == 0:
                print(i + 1, "shards", len(rows), "kept", flush=True)
    with open(a.root / "train-audiobooks.jsonl", "w") as f:
        for r in rows:
            hours[r["language"]] += r["seconds"] / 3600
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(a.shards, "shards", len(rows), "kept, dropped", dict(drop))
    print("hours", {k: round(v) for k, v in hours.items()}, "total", round(sum(hours.values())))


if __name__ == "__main__":
    main()
