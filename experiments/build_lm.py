# ruff: noqa: RUF001, RUF002  (Cyrillic letters are deliberate)
"""Build a word KenLM for one language from Wikipedia text and the training transcripts.

Usage: build_lm.py LANG OUT_DIR --wiki DIR [--manifests TRAIN.jsonl ...] [--exclude VALID.jsonl ...]
                   [--kenlm BIN_DIR] [--order 4] [--prune 0 0 1] [--transcript-repeat 2] [--max-words N]

Text is normalised as the scoring rules see it (attentive_mamba.lm.words_of: case folded, no punctuation, ё -> е,
one apostrophe), one sentence per line, sentences deduplicated. Wikipedia: the `text` column of the parquet files
in --wiki, split into sentences; headings, lists and sentences in another script are dropped. Transcripts: the
--manifests items of LANG, repeated --transcript-repeat times (spoken text, a small share of the corpus otherwise).
Any sentence sharing an 8-word sequence with an --exclude manifest (dev and test sets) is dropped.

Writes OUT_DIR/lm.bin (quantized trie), unigrams.txt (words by count, for the beam search), info.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from attentive_mamba.lm import words_of

N_LEAK = 8
SENT = re.compile(r"(?<=[.!?…])\s+")
OTHER = {  # letters that mark another language's text
    "uk": re.compile(r"[ыэъ]|[a-z]"),
    "ru": re.compile(r"[іїєґ]|[a-z]"),
    "en": re.compile(r"[а-яіїєґ]"),
}
_leak: set[int] = set()
_lang = ""


def ngrams(words, n=N_LEAK):
    return {hash(tuple(words[i : i + n])) for i in range(len(words) - n + 1)}


def clean(sentence: str) -> list[str] | None:
    words = words_of(sentence.replace("\u0301", ""))  # stress marks
    if len(words) < 3 or len(words) > 80:
        return None
    if OTHER[_lang].search(" ".join(words)):
        return None
    if sum(any(c.isdigit() for c in w) for w in words) > len(words) / 4:
        return None
    if ngrams(words) & _leak:
        return None
    return words


def wiki_file(path: str) -> tuple[list[str], int]:
    out, seen = [], 0
    for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
        for para in text.split("\n"):
            para = para.strip()
            if not para or para[-1] not in ".!?…" or len(para) < 20:  # headings, list items, tables
                continue
            for s in SENT.split(para):
                seen += 1
                w = clean(s)
                if w:
                    out.append(" ".join(w))
    return out, seen


def main():
    global _leak, _lang
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=sorted(OTHER))
    ap.add_argument("out", type=Path)
    ap.add_argument("--wiki", type=Path, required=True)
    ap.add_argument("--manifests", type=Path, nargs="*", default=[])
    ap.add_argument("--exclude", type=Path, nargs="*", default=[])
    ap.add_argument("--kenlm", type=Path, required=True, help="directory with lmplz and build_binary")
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--prune", default="0 0 1")
    ap.add_argument("--transcript-repeat", type=int, default=2)
    ap.add_argument("--max-words", type=int, default=0, help="stop reading Wikipedia after this many words")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--memory", default="40%")
    a = ap.parse_args()
    _lang = a.lang
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for m in a.exclude:
        for line in m.open(encoding="utf-8"):
            _leak |= ngrams(words_of(json.loads(line)["text"]))
    print(f"{len(_leak)} excluded {N_LEAK}-grams from {len(a.exclude)} manifests", flush=True)

    text = a.out / "text.txt"
    seen_lines: set[int] = set()
    counts: Counter[str] = Counter()
    stats = dict(wiki_sentences=0, wiki_kept=0, wiki_words=0, transcripts=0, transcript_words=0)
    files = sorted(str(p) for p in a.wiki.rglob("*.parquet"))
    with text.open("w", encoding="utf-8") as f:
        with mp.get_context("fork").Pool(a.workers) as pool:
            for k, (lines, seen) in enumerate(pool.imap(wiki_file, files)):
                stats["wiki_sentences"] += seen
                for line in lines:
                    h = hash(line)
                    if h in seen_lines:
                        continue
                    seen_lines.add(h)
                    ws = line.split()
                    counts.update(ws)
                    stats["wiki_kept"] += 1
                    stats["wiki_words"] += len(ws)
                    f.write(line + "\n")
                if k % 20 == 0:
                    print(f"{k + 1}/{len(files)} files, {stats['wiki_words'] / 1e6:.0f}M words", flush=True)
                if a.max_words and stats["wiki_words"] >= a.max_words:
                    pool.terminate()
                    break
        stats["wiki_files"] = k + 1
        transcripts = []
        for m in a.manifests:
            for line in m.open(encoding="utf-8"):
                it = json.loads(line)
                if it.get("language") != a.lang:
                    continue
                w = words_of(it["text"])
                if w and not ngrams(w) & _leak:
                    transcripts.append(" ".join(w))
        transcripts = list(dict.fromkeys(transcripts))
        for line in transcripts:
            counts.update(line.split())
            stats["transcripts"] += 1
            stats["transcript_words"] += len(line.split())
        for _ in range(a.transcript_repeat):
            f.writelines(line + "\n" for line in transcripts)
    print(stats, flush=True)

    arpa = a.out / "lm.arpa"
    bins = a.kenlm
    with text.open("rb") as src, arpa.open("wb") as dst:
        subprocess.run(
            [bins / "lmplz", "-o", str(a.order), "--prune", *a.prune.split(), "-S", a.memory, "-T", str(a.out)],
            stdin=src,
            stdout=dst,
            check=True,
        )
    subprocess.run([bins / "build_binary", "-q", "8", "-b", "8", "trie", arpa, a.out / "lm.bin"], check=True)
    arpa.unlink()
    text.unlink()
    (a.out / "unigrams.txt").write_text("".join(w + "\n" for w, _ in counts.most_common()), encoding="utf-8")
    info = dict(
        language=a.lang,
        wiki=str(a.wiki),
        manifests=[m.name for m in a.manifests],
        excluded=[m.name for m in a.exclude],
        order=a.order,
        prune=a.prune,
        transcript_repeat=a.transcript_repeat,
        vocabulary=len(counts),
        lm_bytes=(a.out / "lm.bin").stat().st_size,
        seconds=round(time.time() - t0, 1),
        normalisation="attentive_mamba.lm.words_of",
        **stats,
    )
    (a.out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    print(info)


if __name__ == "__main__":
    main()
