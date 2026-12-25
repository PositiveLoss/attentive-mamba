"""Per-clip error measures and suspicious-clip flags from audit_train.py output.

Usage: audit_analyze.py AUDIT_DIR   -> AUDIT_DIR/scored.jsonl (one row per clip with cer, wer, flags) and
AUDIT_DIR/summary.json (rates per training set and per flag). Needs rapidfuzz.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from rapidfuzz.distance import Levenshtein

_AP = str.maketrans({"\u2019": "'", "\u02bc": "'", "\u2018": "'", "`": "'"})


def norm(text: str) -> str:
    """normalize_for_wer of attentive_mamba.data (copied, so this runs without torch)."""
    text = text.replace("\u0451", "\u0435").replace("\u0401", "\u0415")
    text = text.translate(_AP).lower().replace("-", " ").replace("\u2013", " ").replace("\u2014", " ")
    text = re.sub(r"[^\w' ]", " ", text).replace("_", " ")
    return " ".join(w.strip("'") for w in text.split() if w.strip("'"))


def script(text: str) -> str:
    lat = sum("a" <= c <= "z" for c in text)
    cyr = sum("\u0430" <= c <= "\u044f" or c in "іїєґё" for c in text)
    return "lat" if lat > cyr else "cyr" if cyr else "none"


def text_language(text: str) -> str | None:
    """The language a transcript is written in, from its letters; None when the letters do not decide."""
    if script(text) == "lat":
        return "en"
    ru, uk = sum(c in "ыэъё" for c in text.lower()), sum(c in "іїєґ" for c in text.lower())
    return "ru" if ru > uk else "uk" if uk > ru else None


def repeated(words: list[str]) -> bool:
    """An n-gram (1-4 words) repeated 4+ times in a row: typical of looping machine transcripts."""
    for n in (1, 2, 3, 4):
        run = 1
        for k in range(n, len(words) - n + 1, n):
            run = run + 1 if words[k : k + n] == words[k - n : k] else 1
            if run >= 4:
                return True
    return False


def score(line: str) -> dict:
    r = json.loads(line)
    ref, hyp = norm(r["ref"]), norm(r["hyp"])
    rw, hw = ref.split(), hyp.split()
    r["cer"] = round(Levenshtein.distance(ref, hyp) / max(1, len(ref)), 4)
    r["wer"] = round(Levenshtein.distance(rw, hw) / max(1, len(rw)), 4)
    r["ref_words"], r["hyp_words"] = len(rw), len(hw)
    r["len_ratio"] = round((len(hyp) + 1) / (len(ref) + 1), 3)
    first = next((x for x in r["hyp_langs"] if x), None)
    flags = []
    long_ref = len(ref) >= 20 and len(rw) >= 3  # one wrong letter in a one-word clip is not a bad label
    if not hw and rw:
        flags.append("empty_hyp")  # no speech heard: music, noise, silence or a wrong cut
    if long_ref and r["lang"] in ("uk", "ru", "en") and first and first != r["lang"]:
        flags.append("lang_mismatch")
    alphabet = script(r["ref"])
    if (alphabet == "lat" and r["lang"] in ("uk", "ru")) or (alphabet == "cyr" and r["lang"] == "en"):
        flags.append("ref_script")  # transcript in the other alphabet than its language label
    if repeated(rw) and not repeated(hw):
        flags.append("ref_loop")
    if not long_ref and r["len_ratio"] < 3:
        pass
    elif r["cer"] >= 0.5 and r["len_ratio"] >= 1.6:
        flags.append("ref_too_short")  # speech in the audio missing from the transcript
    elif r["cer"] >= 0.5 and r["len_ratio"] <= 0.6:
        flags.append("ref_too_long")  # transcript has words not in the audio (shifted or hallucinated)
    elif r["cer"] >= 0.5:
        flags.append("mismatch")
    r["flags"] = flags
    # What to do with the clip: drop it, fix its language label, or keep it. Repeated words in a transcript
    # (ref_loop) are nearly always real speech that the model shortens, so they are kept.
    written = text_language(r["ref"])
    r["action"], r["new_lang"] = "keep", None
    if {"empty_hyp", "ref_too_short", "ref_too_long", "mismatch"} & set(flags):
        r["action"] = "drop"
    elif {"lang_mismatch", "ref_script"} & set(flags):
        if written and written == first and written != r["lang"] and r["cer"] < 0.35:
            r["action"], r["new_lang"] = "relabel", written  # the text matches the audio, only the label is wrong
        elif "lang_mismatch" in flags and r["cer"] >= 0.35:
            r["action"] = "drop"  # e.g. Ukrainian speech with a garbled Russian caption
    return r


def main():
    d = Path(sys.argv[1])
    lines = [x for p in sorted(d.glob("shard*.jsonl")) for x in p.read_text().splitlines() if x]
    with Pool(22) as pool:
        rows = pool.map(score, lines, chunksize=2000)
    with open(d / "scored.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_set = defaultdict(list)
    for r in rows:
        by_set[r["set"]].append(r)
    summary = {}
    for s, rs in sorted(by_set.items()):
        hours = sum(r["seconds"] for r in rs) / 3600
        fl = Counter(f for r in rs for f in r["flags"])
        bad = [r for r in rs if r["action"] == "drop"]
        e = sum(Levenshtein.distance(norm(r["ref"]).split(), norm(r["hyp"]).split()) for r in rs)
        w = sum(r["ref_words"] for r in rs)
        summary[s] = dict(
            clips=len(rs),
            hours=round(hours, 1),
            wer=round(100 * e / max(1, w), 2),
            nll_median=sorted(r["nll"] for r in rs)[len(rs) // 2],
            drop_clips=len(bad),
            drop_pct=round(100 * len(bad) / len(rs), 2),
            drop_hours=round(sum(r["seconds"] for r in bad) / 3600, 1),
            relabel=sum(r["action"] == "relabel" for r in rs),
            drop_by_flag=dict(Counter(f for r in bad for f in r["flags"]).most_common()),
            flags=dict(fl.most_common()),
        )
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
