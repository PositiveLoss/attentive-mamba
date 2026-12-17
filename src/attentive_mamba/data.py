"""LibriSpeech manifests, tokenizers, and deterministic length-bucketed dynamic batching."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece as spm
import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler


def load_manifest(root: str, split: str) -> list[dict]:
    """[{id, path, seconds, text}], cached as <root>/<split>.jsonl."""
    cache = Path(root) / f"{split}.jsonl"
    if not cache.exists():
        items = []
        for trans in sorted((Path(root) / split).rglob("*.trans.txt")):
            for line in trans.read_text().splitlines():
                uid, text = line.split(" ", 1)
                items.append(
                    dict(id=uid, path=str((trans.parent / f"{uid}.flac").relative_to(root)), text=text.strip())
                )
        if not items:
            raise FileNotFoundError(f"no transcripts under {Path(root) / split}")
        with ThreadPoolExecutor(16) as ex:
            for it, info in zip(items, ex.map(lambda i: sf.info(str(Path(root) / i["path"])), items), strict=True):
                assert info.samplerate == 16000
                it["seconds"] = info.frames / 16000
        tmp = cache.with_suffix(f".tmp{random.getrandbits(32)}")
        tmp.write_text("".join(json.dumps(i) + "\n" for i in items))
        tmp.rename(cache)
    return [json.loads(x) for x in cache.read_text().splitlines()]


def pack_consecutive(items: list[dict], prob: float, max_seconds: float, seed: int) -> list[dict]:
    """Join consecutive utterances of one chapter into longer training pieces.

    Walking each chapter in id order, a piece starts with probability ``prob`` and then takes the following
    utterances until it reaches a target drawn uniformly from [max_seconds / 4, max_seconds] (never exceeding
    ``max_seconds``); otherwise the utterance stays alone. The total audio is unchanged, and the packing is fixed
    for the whole run, so it depends only on ``seed``.
    """
    if prob <= 0:
        return items
    rng = random.Random(seed)
    chapters: dict[str, list[dict]] = {}
    for it in sorted(items, key=lambda i: i["id"]):
        chapters.setdefault(it["id"].rsplit("-", 1)[0], []).append(it)
    out = []
    for group in chapters.values():
        i = 0
        while i < len(group):
            piece, i = [group[i]], i + 1
            if rng.random() < prob:
                target = rng.uniform(max_seconds / 4, max_seconds)
                total = piece[0]["seconds"]
                while i < len(group) and total < target and total + group[i]["seconds"] <= max_seconds:
                    piece.append(group[i])
                    total += group[i]["seconds"]
                    i += 1
            if len(piece) == 1:
                out.append(piece[0])
            else:
                out.append(
                    dict(
                        id=piece[0]["id"],
                        paths=[p["path"] for p in piece],
                        seconds=sum(p["seconds"] for p in piece),
                        text=" ".join(p["text"] for p in piece),
                    )
                )
    return out


class CharTokenizer:
    chars = " 'ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    vocab_size = len(chars) + 1  # 0 = CTC blank

    def encode(self, text):
        return [self.chars.index(c) + 1 for c in text]

    def decode(self, ids):
        return "".join(self.chars[i - 1] for i in ids).strip()


class BPETokenizer:
    def __init__(self, model: str):
        self.sp = spm.SentencePieceProcessor(model_file=model)
        self.vocab_size = self.sp.vocab_size() + 1

    @staticmethod
    def train(texts, vocab_size: int, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            spm.SentencePieceTrainer.train(
                sentence_iterator=iter(texts),
                model_writer=f,
                vocab_size=vocab_size,
                model_type="bpe",
                character_coverage=1.0,
                bos_id=-1,
                eos_id=-1,
                minloglevel=2,
            )

    def encode(self, text):
        return [i + 1 for i in self.sp.encode(text)]

    def decode(self, ids):
        return self.sp.decode([i - 1 for i in ids]).strip()


class SpeechDataset(Dataset):
    def __init__(self, root, items, tokenizer):
        self.root, self.items = Path(root), items
        self.tokens = [tokenizer.encode(i["text"]) for i in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        parts = [sf.read(str(self.root / p), dtype="float32")[0] for p in it.get("paths", [it.get("path")])]
        return i, torch.from_numpy(np.concatenate(parts)), torch.tensor(self.tokens[i])


def collate(batch):
    idx, wavs, toks = zip(*batch, strict=True)
    pad = torch.nn.utils.rnn.pad_sequence
    return dict(
        index=list(idx),
        wav=pad(list(wavs), batch_first=True),
        wav_lengths=torch.tensor([len(w) for w in wavs]),
        targets=pad(list(toks), batch_first=True),
        target_lengths=torch.tensor([len(t) for t in toks]),
    )


class BucketBatchSampler(Sampler):
    """Batches of similar duration whose padded size stays under ``batch_seconds``.

    The batch list depends only on (seed, epoch), so training can resume mid-epoch exactly.
    Consecutive groups of ``world`` batches have similar duration and go to different ranks,
    which keeps DDP ranks balanced; every rank sees the same number of batches.
    """

    def __init__(self, seconds, batch_seconds, seed=0, rank=0, world=1, shuffle=True):
        self.seconds, self.batch_seconds = np.asarray(seconds), batch_seconds
        self.seed, self.rank, self.world, self.shuffle = seed, rank, world, shuffle
        self.epoch = self.skip = 0

    def set_epoch(self, epoch, skip=0):
        self.epoch, self.skip = epoch, skip

    def _batches(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        key = self.seconds * rng.uniform(0.95, 1.05, len(self.seconds)) if self.shuffle else self.seconds
        batches, cur, longest = [], [], 0.0
        for i in np.argsort(key, kind="stable"):
            longest_new = max(longest, self.seconds[i])
            if cur and longest_new * (len(cur) + 1) > self.batch_seconds:
                batches.append(cur)
                cur, longest_new = [], self.seconds[i]
            cur.append(int(i))
            longest = longest_new
        batches.append(cur)
        if not self.shuffle:
            return batches[self.rank :: self.world]
        groups = [batches[i : i + self.world] for i in range(0, len(batches) - self.world + 1, self.world)]
        return [groups[g][self.rank] for g in rng.permutation(len(groups))]

    def __iter__(self):
        return iter(self._batches()[self.skip :])

    def __len__(self):
        return len(self._batches())
