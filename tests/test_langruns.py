import numpy as np

from attentive_mamba.langruns import language_runs, split_by_script, word_script

N = 5  # pieces: 0 blank, 1-4 below; tags 5 uk, 6 ru, 7 en
PIECES = ["<blank>", "▁при", "віт", "▁hello", "▁world"]


def lp_of(labels, extra=None):
    """Log-probs whose argmax follows labels; extra: {frame: (tag index, prob)} below the blank."""
    p = np.full((len(labels), N + 3), 1e-4)
    for t, k in enumerate(labels):
        p[t, k] = 0.9
    for t, (k, q) in (extra or {}).items():
        p[t, N + k] = q
    return np.log(p / p.sum(1, keepdims=True))


def test_argmax_runs():
    lp = lp_of([5, 1, 2, 0, 6, 1, 0])
    assert language_runs(lp, N) == [("uk", 0, 4), ("ru", 4, 7)]


def test_text_before_first_tag():
    lp = lp_of([1, 0, 5, 1])
    assert language_runs(lp, N) == [(None, 0, 2), ("uk", 2, 4)]


def test_weak_tag_found_by_threshold():
    lp = lp_of([5, 1, 0, 0, 3, 4], extra={3: (2, 0.05)})
    assert language_runs(lp, N) == [("uk", 0, 6)]
    assert language_runs(lp, N, threshold=0.01) == [("uk", 0, 3), ("en", 3, 6)]


def test_same_language_peak_is_not_a_switch():
    lp = lp_of([5, 1, 0, 2, 0], extra={2: (0, 0.05)})
    assert language_runs(lp, N, threshold=0.01) == [("uk", 0, 5)]


def test_script_split():
    lp = lp_of([5, 1, 2, 0, 3, 0, 4])
    runs = language_runs(lp, N)
    assert split_by_script(runs, lp, PIECES) == [("uk", 0, 3), ("en", 3, 7)]
    assert split_by_script(runs, lp, PIECES, min_words=3) == runs


def test_word_script():
    assert [word_script(w) for w in ["Hello", "объём", "їжак", "дом"]] == ["en", "ru", "uk", None]
