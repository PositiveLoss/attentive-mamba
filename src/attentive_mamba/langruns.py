# ruff: noqa: RUF002  (Cyrillic letters are deliberate)
"""Language runs of a CTC output with language tags: where each language starts, for decoding every run with its
own language model.

Self-contained (numpy only) so it can be copied next to an inference script.

``language_runs(log_probs, n_pieces)``: a run starts where a language tag is likely. With ``threshold=None`` only
frames whose best label is a tag count (the plain greedy reading); with a threshold, also a frame where another
language's tag has a local maximum of probability above it: the model often marks a switch it is unsure of with
a tag well below the blank. ``split_by_script(runs, ...)`` also cuts a run where the greedy text turns to another
script for ``min_words`` words in a row (Latin: en; ы э ъ ё: ru; і ї є ґ: uk); words with none of these letters
take the language of the run they are in.
"""

from __future__ import annotations

import re

import numpy as np

LANGS = ("uk", "ru", "en")
_SCRIPT = (("en", re.compile(r"[a-z]")), ("ru", re.compile(r"[ыэъё]")), ("uk", re.compile(r"[іїєґ]")))

Run = tuple[str | None, int, int]  # (language, first frame, end frame); None: before the first tag


def language_runs(
    log_probs: np.ndarray, n_pieces: int, threshold: float | None = None, window: int = 2, langs=LANGS
) -> list[Run]:
    """(frames, n_pieces + len(langs)) log-probs -> runs covering all frames."""
    best = log_probs.argmax(-1)
    is_tag = (best >= n_pieces) & (best < n_pieces + len(langs))  # outputs after the tags: extra characters
    marks = [(int(t), int(best[t]) - n_pieces) for t in np.flatnonzero(is_tag)]
    if threshold is not None:
        p = np.exp(log_probs[:, n_pieces : n_pieces + len(langs)])
        for k in range(len(langs)):
            col = p[:, k]
            for t in np.flatnonzero(col > threshold):
                lo, hi = max(0, t - window), t + window + 1
                if col[t] >= col[lo:hi].max():
                    marks.append((int(t), k))
        marks.sort()
    tags: list[tuple[int, str]] = []
    for t, k in marks:
        if not tags or tags[-1][1] != langs[k]:
            tags.append((t, langs[k]))
    if not tags:
        return [(None, 0, len(log_probs))]
    out: list[Run] = [(None, 0, tags[0][0])] if tags[0][0] > 0 else []
    for i, (t, lang) in enumerate(tags):
        out.append((lang, t, tags[i + 1][0] if i + 1 < len(tags) else len(log_probs)))
    return out


def word_script(word: str) -> str | None:
    w = word.lower()
    for lang, rx in _SCRIPT:
        if rx.search(w):
            return lang
    return None


def greedy_words(log_probs: np.ndarray, pieces: list[str], start: int, end: int) -> list[tuple[str, int]]:
    """Greedy words of frames [start, end) with the frame of their first piece (pieces: id -> SentencePiece piece,
    the language tags excluded)."""
    ids = log_probs[start:end].argmax(-1)
    words: list[list] = []
    prev = -1
    for t, i in enumerate(ids):
        i = int(i)
        if i != prev and 0 < i < len(pieces):
            piece = pieces[i]
            if piece.startswith("▁") or not words:
                words.append([piece.lstrip("▁"), start + t])
            else:
                words[-1][0] += piece
        prev = i
    return [(w, t) for w, t in words if w]


def split_by_script(runs: list[Run], log_probs: np.ndarray, pieces: list[str], min_words: int = 2) -> list[Run]:
    """Cut runs where ``min_words`` greedy words in a row are written in another language's script."""
    out: list[Run] = []
    for lang, a, b in runs:
        cur, start = lang, a
        words = greedy_words(log_probs, pieces, a, b)
        scripts = [word_script(w) for w, _ in words]
        i = 0
        while i < len(words):
            s = scripts[i]
            if s is not None and s != cur:
                j = i
                while j < len(words) and scripts[j] in (s, None):
                    j += 1
                if sum(x == s for x in scripts[i:j]) >= min_words:
                    cut = words[i][1]
                    if i > 0:  # between the previous word's start and this word's start
                        cut = max(words[i - 1][1] + 1, cut - 1)
                    if cut > start:
                        out.append((cur, start, cut))
                    cur, start = s, cut
                    i = j
                    continue
            i += 1
        out.append((cur, start, b))
    return out
