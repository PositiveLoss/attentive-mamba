"""Write a training manifest without the clips whose sentence is also in a test manifest.

Usage: drop_test_sentences.py TRAIN.jsonl TEST.jsonl OUT.jsonl
Sentences are compared lowercased, with punctuation removed (Common Voice tests are often stored that way).
Used to keep the Common Voice 10 uk test (Yehor/cv10-uk-testset-clean) out of clean/train-cv-uk: Common Voice 22
contains its recordings, and other speakers reading the same sentences.
"""

import json
import re
import sys


def norm(s):
    return " ".join(re.sub(r"[^\w']+", " ", s.lower().replace("’", "'")).split())


train, test, out = sys.argv[1:4]
drop = {norm(json.loads(line)["text"]) for line in open(test, encoding="utf-8")}
kept = dropped = 0
seconds = 0.0
with open(out, "w", encoding="utf-8") as f:
    for line in open(train, encoding="utf-8"):
        clip = json.loads(line)
        if norm(clip["text"]) in drop:
            dropped += 1
            seconds += clip["seconds"]
        else:
            kept += 1
            f.write(line)
print(f"kept {kept}, dropped {dropped} clips ({seconds / 3600:.2f} h)")
