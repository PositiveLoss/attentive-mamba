"""Turn Yehor/radiofree-asr (parquet shards, Ogg Opus audio, Parakeet pseudo-labels) into a yodas-xl style manifest.

Usage: prepare_radiofree.py SHARD_DIR ROOT
Writes ROOT/radiofree/<shard>/<n>.ogg and ROOT/train-radiofree.jsonl (paths relative to ROOT), and prints what each
filter dropped. Kept: text_language uk/ru/en; [Music]-style audio-event tags removed from the text; 1-30 s;
4-25 characters per second after the tags are removed. About 3% of the Opus chunks make libsndfile fail ("file is
malformed"); ffmpeg decodes them, and they are stored as FLAC instead.
"""

import collections
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

TAG = re.compile(r"\[[^\]]*\]")
COLS = ["audio", "transcription", "text_language", "duration", "source_file", "chunk_start", "snr_db"]


def shard(args):
    path, root = args
    name = path.stem
    out_dir = root / "radiofree" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, drop = [], collections.Counter()
    for n, r in enumerate(pq.read_table(path, columns=COLS).to_pylist()):
        lang = r["text_language"]
        text = " ".join(TAG.sub(" ", r["transcription"] or "").split())
        sec = r["duration"]
        if lang not in ("uk", "ru", "en"):
            drop["language"] += 1
        elif not text:
            drop["empty"] += 1
        elif not 1.0 <= sec <= 30.0:
            drop["duration"] += 1
        elif not 4 <= len(text) / sec <= 25:
            drop["rate"] += 1
        else:
            rel = f"radiofree/{name}/{n}.ogg"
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
                    id=f"rf_{name}_{n}", path=rel, seconds=round(sec, 3), text=text, language=lang,
                    recording_id=r["source_file"], start=r["chunk_start"], snr_db=r["snr_db"],
                )
            )
    return rows, drop


def main():
    shards, root = sorted(Path(sys.argv[1]).glob("train-*.parquet")), Path(sys.argv[2])
    rows, drop, hours = [], collections.Counter(), collections.Counter()
    with ProcessPoolExecutor(16) as ex:
        for r, d in ex.map(shard, [(s, root) for s in shards]):
            rows += r
            drop += d
    with open(root / "train-radiofree.jsonl", "w") as f:
        for r in rows:
            hours[r["language"]] += r["seconds"] / 3600
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(shards), "shards", len(rows), "kept, dropped", dict(drop))
    print("hours", {k: round(v) for k, v in hours.items()}, "total", round(sum(hours.values())))


if __name__ == "__main__":
    main()
