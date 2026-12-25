"""Add more speech to yodas_xl: human-transcribed English and Russian sets, and more Ukrainian.

Usage: prepare_extra.py SOURCE ROOT {voxpopuli,ruls,cv,cv-en,voa,broadcast,cv-uk}
  voxpopuli  facebook/voxpopuli, en/train-*.parquet: raw_text (cased, punctuated), 16 kHz wav  -> train-voxpopuli.jsonl
  ruls       istupakov/russian_librispeech, data/train-*.parquet: text_no_preprocessing, wav   -> train-ruls.jsonl
  cv         fsicoli/common_voice_22_0 (CV 22), ru train+dev+test: sentence, mp3 -> 16 kHz FLAC -> train-cv-ru.jsonl
  cv-en      fsicoli/common_voice_22_0, en train: a random 700 h, at most 100 clips per speaker -> train-cv-en.jsonl
  voa, broadcast, cv-uk  speech-uk/voa-opus, speech-uk/broadcast-opus (Parakeet TDT 0.6B v3 labels) and
             speech-uk/cv22-opus (Common Voice 22 uk validated): *.parquet with audio (Ogg Opus), transcription.
             Language from the text: mostly Latin letters -> en, Russian-only letters and no Ukrainian-only ones -> ru,
             else uk (cv-uk: always uk); [Music]-style tags removed. Opus that libsndfile rejects is stored as FLAC.
Audio goes to ROOT/<set>/..., paths in the manifest are relative to ROOT. Kept: 1-30 s, 4-25 characters per second.
Common Voice dev/test are used for training: we never evaluate on Common Voice.
"""

import collections
import csv
import io
import json
import re
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

csv.field_size_limit(1 << 24)


def keep(text, sec, drop):
    if not text:
        drop["empty"] += 1
    elif not 1.0 <= sec <= 30.0:
        drop["duration"] += 1
    elif not 4 <= len(text) / sec <= 25:
        drop["rate"] += 1
    else:
        return True
    return False


def stream(path, columns=None):
    """Rows of a parquet file, a few hundred at a time: a whole 3 GB shard per worker exhausts the RAM."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        yield from batch.to_pylist()


def parquet_shard(args):
    path, root, name, lang, text_col, id_col, spk_col = args
    out = root / name / path.stem
    out.mkdir(parents=True, exist_ok=True)
    rows, drop = [], collections.Counter()
    for n, r in enumerate(stream(path)):
        audio = r["audio"]["bytes"]
        info = sf.info(io.BytesIO(audio))
        sec = info.frames / info.samplerate
        text = " ".join((r[text_col] or "").split())
        if info.samplerate != 16000:
            drop["sample_rate"] += 1
        elif keep(text, sec, drop):
            rel = f"{name}/{path.stem}/{n}.wav"
            (root / rel).write_bytes(audio)
            rid = str(r[spk_col]) if spk_col else str(r[id_col]).rsplit("_", 1)[0]
            rows.append(
                dict(
                    id=f"{name}_{path.stem}_{n}",
                    path=rel,
                    seconds=round(sec, 3),
                    text=text,
                    language=lang,
                    recording_id=rid,
                )
            )
    return rows, drop


TAG = re.compile(r"\[[^\]]*\]")


def text_language(text):
    letters = [c for c in text if c.isalpha()]
    if sum(c.isascii() for c in letters) > len(letters) / 2:
        return "en"
    if re.search("[ыэъёЫЭЪЁ]", text) and not re.search("[іїєґІЇЄҐ]", text):
        return "ru"
    return "uk"


def opus_shard(args):
    path, root, name, fixed_lang = args
    out = root / name / path.stem
    out.mkdir(parents=True, exist_ok=True)
    rows, drop = [], collections.Counter()
    for n, r in enumerate(stream(path, ["audio", "duration", "transcription"])):
        text = " ".join(TAG.sub(" ", r["transcription"] or "").split())
        sec = r["duration"]
        if not keep(text, sec, drop):
            continue
        rel = f"{name}/{path.stem}/{n}.ogg"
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
        lang = fixed_lang or text_language(text)
        drop[f"lang {lang} (kept)"] += 1
        rows.append(
            dict(
                id=f"{name}_{path.stem}_{n}",
                path=rel,
                seconds=round(sec, 3),
                text=text,
                language=lang,
                recording_id=f"{name}_{path.stem}",
            )
        )
    return rows, drop


def cv_clip(args):
    root, rel, mp3, text, spk, lang = args
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        input=mp3,
        capture_output=True,
    ).stdout
    drop = collections.Counter()
    sec = len(pcm) / 32000
    if not pcm:
        drop["undecodable"] += 1
    elif keep(text, sec, drop):
        sf.write(root / rel, np.frombuffer(pcm, np.int16), 16000)
        return dict(
            id=Path(rel).stem, path=rel, seconds=round(sec, 3), text=text, language=lang, recording_id=spk
        ), drop
    return None, drop


def cv(src, root, lang, splits, hours=None, per_speaker=100):
    """Common Voice clips of ``splits``; with ``hours``, a random sample of about that much audio (by the clip
    durations Common Voice lists), at most ``per_speaker`` clips per speaker."""
    meta = {}
    for split in splits:
        with open(src / f"transcript/{lang}/{split}.tsv") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                meta[r["path"]] = (" ".join(r["sentence"].split()), r["client_id"][:16])
    if hours:
        with open(src / f"transcript/{lang}/clip_durations.tsv") as f:
            ms = {r["clip"]: int(r["duration[ms]"]) for r in csv.DictReader(f, delimiter="\t")}
        order = sorted(meta)
        np.random.default_rng(0).shuffle(order)
        chosen, per, total = {}, collections.Counter(), 0.0
        for k in order:
            spk = meta[k][1]
            if k in ms and per[spk] < per_speaker:
                chosen[k], per[spk], total = meta[k], per[spk] + 1, total + ms[k] / 3.6e6
                if total >= hours:
                    break
        meta = chosen
    name = f"cv-{lang}"
    (root / name).mkdir(parents=True, exist_ok=True)
    rows, drop, found = [], collections.Counter(), 0
    with ProcessPoolExecutor(16) as ex:
        for split in splits:
            for tar in sorted((src / f"audio/{lang}/{split}").glob("*.tar")):
                jobs = []  # one tar at a time: the MP3s of a whole language do not fit in memory
                with tarfile.open(tar) as t:
                    for m in t:
                        clip = Path(m.name).name
                        if m.isfile() and clip in meta:
                            text, spk = meta[clip]
                            mp3 = t.extractfile(m).read()
                            jobs.append((root, f"{name}/{Path(clip).stem}.flac", mp3, text, spk, lang))
                found += len(jobs)
                for r, d in ex.map(cv_clip, jobs, chunksize=64):
                    drop += d
                    if r:
                        rows.append(r)
    drop["no audio"] = len(meta) - found
    return rows, drop


def main():
    src, root, which = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if which == "cv":  # the ru set of the first run
        rows, drop = cv(src, root, "ru", ("train", "dev", "test"))
        out = "train-cv-ru.jsonl"
    elif which == "cv-en":
        rows, drop = cv(src, root, "en", ("train",), hours=700)
        out = "train-cv-en.jsonl"
    elif which in ("voa", "broadcast", "cv-uk"):
        rows, drop = [], collections.Counter()
        with ProcessPoolExecutor(16) as ex:
            jobs = [(p, root, which, "uk" if which == "cv-uk" else None) for p in sorted(src.glob("*.parquet"))]
            for r, d in ex.map(opus_shard, jobs):
                rows += r
                drop += d
        out = f"train-{which}.jsonl"
    else:
        name, lang, glob, text_col, id_col, spk_col = {
            "voxpopuli": ("voxpopuli", "en", "en/train-*.parquet", "raw_text", "audio_id", "speaker_id"),
            "ruls": ("ruls", "ru", "data/train-*.parquet", "text_no_preprocessing", "audio_filepath", None),
        }[which]
        rows, drop = [], collections.Counter()
        with ProcessPoolExecutor(8) as ex:
            jobs = [(p, root, name, lang, text_col, id_col, spk_col) for p in sorted(src.glob(glob))]
            for r, d in ex.map(parquet_shard, jobs):
                rows += r
                drop += d
        out = f"train-{name}.jsonl"
    with open(root / out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(which, len(rows), "kept,", round(sum(r["seconds"] for r in rows) / 3600, 1), "h; dropped", dict(drop))


if __name__ == "__main__":
    main()
