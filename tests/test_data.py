import random

from attentive_mamba.data import pack_consecutive


def items():
    rng = random.Random(1)
    out = []
    for spk, ch in [("1", "10"), ("1", "11"), ("2", "20")]:
        for u in range(40):
            out.append(
                dict(id=f"{spk}-{ch}-{u:04d}", path=f"{spk}/{ch}/{u}.flac", seconds=rng.uniform(1, 17), text=f"W{u}")
            )
    return out


def test_packing_keeps_audio_and_order_within_chapters():
    src = items()
    out = pack_consecutive(src, 0.5, 60.0, seed=0)
    assert any("paths" in o for o in out) and any("paths" not in o for o in out)
    flat = [p for o in out for p in o.get("paths", [o.get("path")])]
    assert flat == [i["path"] for i in sorted(src, key=lambda i: i["id"])]  # every utterance once, in order
    by_path = {i["path"]: i for i in src}
    for o in out:
        parts = [by_path[p] for p in o.get("paths", [o.get("path")])]
        assert len({p["id"].rsplit("-", 1)[0] for p in parts}) == 1  # never across chapters
        assert o["text"] == " ".join(p["text"] for p in parts)
        assert abs(o["seconds"] - sum(p["seconds"] for p in parts)) < 1e-9
        assert len(parts) == 1 or o["seconds"] <= 60.0


def test_packing_is_deterministic_and_off_by_default():
    src = items()
    assert pack_consecutive(src, 0.5, 60.0, seed=3) == pack_consecutive(src, 0.5, 60.0, seed=3)
    assert pack_consecutive(src, 0.0, 60.0, seed=3) is src


def test_packing_by_recording_keeps_language_runs():
    """Pieces follow recording_id in natural id order; each language run keeps its own tag segment."""
    items = []
    for rec in ("r1", "r2"):
        for k in (10, 2, 1, 3, 11):  # out of order, and "10" < "2" as strings
            lang = "ru" if k == 3 else "uk"
            items.append(
                dict(
                    id=f"{rec}_{k}",
                    path=f"{rec}/{k}.flac",
                    seconds=5.0,
                    text=f"{rec}w{k}",
                    language=lang,
                    recording_id=rec,
                )
            )
    out = pack_consecutive(items, 1.0, 1000.0, seed=0)
    assert len(out) == 2 and all(
        o["paths"] == [f"{o['id'].split('_')[0]}/{k}.flac" for k in (1, 2, 3, 10, 11)] for o in out
    )
    o = out[0]
    assert o["language"] == "mixed" and o["seconds"] == 25.0
    assert o["segments"] == [
        dict(text="r1w1 r1w2", language="uk"),
        dict(text="r1w3", language="ru"),
        dict(text="r1w10 r1w11", language="uk"),
    ]
    same = pack_consecutive([i for i in items if i["language"] == "uk"], 1.0, 1000.0, seed=0)
    assert same[0]["language"] == "uk" and len(same[0]["segments"]) == 1


def test_mixing_after_packing_keeps_paths_and_segments():
    from attentive_mamba.data import mix_languages

    items = [
        dict(
            id=f"{lang}{r}_{k}",
            path=f"{lang}{r}/{k}.flac",
            seconds=4.0,
            text=f"{lang}{r}w{k}",
            language=lang,
            recording_id=f"{lang}{r}",
        )
        for lang in ("uk", "ru", "en")
        for r in range(20)
        for k in range(3)
    ]
    packed = pack_consecutive(items, 0.5, 12.0, seed=0)
    mixed = mix_languages(packed, 0.5, 30.0, seed=0)
    flat = sorted(p for o in mixed for p in o.get("paths", [o.get("path")]))
    assert flat == sorted(i["path"] for i in items)
    for o in mixed:
        if "segments" in o:
            assert " ".join(s["text"] for s in o["segments"]) == o["text"]
            assert all(a["language"] != b["language"] for a, b in zip(o["segments"], o["segments"][1:], strict=False))


def test_specaugment_reference_length_masks():
    """time_mask_ref_seconds: a long input gets masks per reference length, none wider than for a short one."""
    import torch

    from attentive_mamba.config import AudioConfig
    from attentive_mamba.frontend import SpecAugment

    cfg = AudioConfig(freq_masks=0, time_masks=1, time_ratio=0.05, time_mask_ref_seconds=30.0)
    aug = SpecAugment(cfg).train()
    torch.manual_seed(0)
    t = 30000  # 300 s at 10 ms
    x = torch.ones(4, t, 8)
    masked = aug(x, torch.full((4,), t)) == 0
    runs = []
    for row in masked[:, :, 0]:
        d = torch.diff(torch.cat([torch.tensor([0]), row.int(), torch.tensor([0])]))
        runs += (torch.nonzero(d == -1)[:, 0] - torch.nonzero(d == 1)[:, 0]).tolist()
    assert max(runs) <= 0.05 * 3000 + 1  # no mask longer than 5% of 30 s (default: up to 5% of 300 s)
    assert 4 * 8 <= len(runs) <= 4 * 10  # one mask per 30 s (a few may overlap)
    short = SpecAugment(AudioConfig(freq_masks=0, time_masks=10, time_ratio=0.05)).train()
    torch.manual_seed(0)
    assert (short(x, torch.full((4,), t)) == 0).any()  # the default path still runs


def test_mixing_with_pauses_keeps_pieces_and_adds_gaps(tmp_path):
    import numpy as np
    import soundfile as sf

    from attentive_mamba.data import SpeechDataset, mix_languages

    items = []
    for lang in ("uk", "ru", "en"):
        for k in range(10):
            path = f"{lang}{k}.flac"
            sf.write(tmp_path / path, np.full(16000, 0.5, np.float32), 16000)
            items.append(dict(id=f"{lang}{k}", path=path, seconds=1.0, text=f"{lang}w{k}", language=lang))
    plain = mix_languages(items, 1.0, 30.0, seed=0)
    paused = mix_languages(items, 1.0, 30.0, seed=0, gap_max=2.0)
    assert [p.get("paths", [p.get("path")]) for p in plain] == [p.get("paths", [p.get("path")]) for p in paused]
    mixed = [p for p in paused if p["language"] == "mixed"]
    assert mixed and all(len(p["gaps"]) == len(p["paths"]) and p["gaps"][0] == [0.0, 0.0] for p in mixed)
    assert all(p["seconds"] == len(p["paths"]) + sum(g for g, _ in p["gaps"]) for p in mixed)

    class Tok:
        def encode(self, text, language=None):
            return [1]

    ds = SpeechDataset(tmp_path, mixed, Tok())
    for i, p in enumerate(mixed):
        _, wav, _ = ds[i]
        assert len(wav) == sum(16000 + int(g * 16000) for g, _ in p["gaps"])
        assert float(wav[:16000].min()) == 0.5  # the first clip comes first, untouched


def test_extra_chars_get_their_own_outputs():
    from attentive_mamba.data import PretrainedSPTokenizer

    model = "/data/tokenizers/w2v-bert-v6/tokenizer.model"
    plain = PretrainedSPTokenizer(model, ["uk", "ru", "en"])
    tok = PretrainedSPTokenizer(model, ["uk", "ru", "en"], ["ё", "Ё"])
    assert tok.vocab_size == plain.vocab_size + 2 and tok.tag_id == plain.tag_id
    yo, big = tok.extra_id["ё"], tok.extra_id["Ё"]
    text = "Всё пришёл, Ёлка (дом)"
    ids = tok.encode(text, "ru")
    assert ids.count(yo) == 2 and ids.count(big) == 1 and plain.encode(text, "ru").count(1) == 5
    assert ids.count(1) == 2  # the brackets stay <unk>
    assert tok.encode("дом", "ru") == plain.encode("дом", "ru")
    assert tok.decode(tok.encode("Всё пришёл, Ёлка", "ru")) == "Всё пришёл, Ёлка"
    assert tok.segments(tok.encode("ещё", "ru")) == [("ru", "ещё")]


def test_fold_yo_writes_ye():
    from attentive_mamba.data import PretrainedSPTokenizer

    model = "/data/tokenizers/w2v-bert-v6/tokenizer.model"
    tok = PretrainedSPTokenizer(model, ["uk", "ru", "en"], fold_yo=True)
    plain = PretrainedSPTokenizer(model, ["uk", "ru", "en"])
    assert tok.encode("Всё пришёл, Ёлка", "ru") == plain.encode("Все пришел, Елка", "ru")  # noqa: RUF001
    assert 1 not in tok.encode("Всё пришёл, Ёлка", "ru") and tok.vocab_size == plain.vocab_size


def test_subsample_keeps_a_fraction_in_order():
    from attentive_mamba.data import subsample

    items = [dict(id=str(k)) for k in range(10000)]
    part = subsample(items, 0.3, seed=0)
    assert 2800 < len(part) < 3200
    assert part == subsample(items, 0.3, seed=0) and [int(i["id"]) for i in part] == sorted(int(i["id"]) for i in part)
    assert subsample(items, 1.0, seed=0) is items
