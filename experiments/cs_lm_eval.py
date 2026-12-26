"""Language runs for per-language LM decoding: argmax tags vs tag peaks above a threshold vs + script splits.

Usage: cs_lm_eval.py RUN [--ckpt best.pt] --lm-dirs uk=DIR ru=DIR en=DIR --weights uk=0.3,0 ru=0.4,1 en=0.5,2
                      [--thresholds 0.5 0.2 0.1 0.05 0.02 0.01] [--workers 16]

Every run of a recording (attentive_mamba.langruns) is decoded by a beam search with its language's KenLM (a run
before the first tag: the next run's language); the texts are joined. Methods are compared on dev splits
(dev-cs: YODAS dev clips spliced into 2-3 language pieces; fleurs-dev; dev) and test splits (test-cs, fleurs-test,
test): WER, the tag sequence accuracy of the runs on spliced pieces, and the share of monolingual clips split into
more than one language (false switches). Writes RUN/cs_lm_eval.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from lm_eval import W2V, log_probs, scored

from attentive_mamba.config import Config
from attentive_mamba.ctc import CTCModel
from attentive_mamba.langruns import language_runs, split_by_script
from attentive_mamba.lm import LmDecoder
from attentive_mamba.train import AMP, build_tokenizer, load_valid

_dec: dict[str, LmDecoder] = {}
_jobs: list[tuple[np.ndarray, str]] = []


def _work(i):
    lp, lang = _jobs[i]
    return _dec[lang].decode(lp)


def segment(lp, n, pieces, threshold, script):
    runs = language_runs(lp, n, threshold)
    if script:
        runs = split_by_script(runs, lp, pieces)
    langs = [x for x, _, _ in runs if x]
    fill = langs[0] if langs else "uk"
    return [(x or fill, a, b) for x, a, b in runs if b > a]


def tag_seq(runs):
    out = []
    for x, _, _ in runs:
        if not out or out[-1] != x:
            out.append(x)
    return out


def main():
    global _jobs
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--lm-dirs", nargs=3, required=True)
    ap.add_argument("--weights", nargs=3, required=True)
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.2, 0.1, 0.05, 0.02, 0.01])
    ap.add_argument("--splits", nargs="+", default=["dev-cs", "fleurs-dev", "dev", "test-cs", "fleurs-test", "test"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    run = Path(a.run)
    dirs = dict(x.split("=", 1) for x in a.lm_dirs)
    weights = {k: tuple(map(float, v.split(","))) for k, v in (x.split("=", 1) for x in a.weights)}
    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(ck["config"])
    tok = build_tokenizer(cfg, run, None)
    for lang, d in dirs.items():
        al, be = weights[lang]
        _dec[lang] = LmDecoder(
            W2V / "tokenizer.model",
            d,
            alpha=al,
            beta=be,
            beam=a.beam,
            n_tags=len(cfg.data.languages),
            extra_chars=cfg.data.extra_chars,
        )
    model = CTCModel(cfg, tok.vocab_size)
    model.load_state_dict(ck["model"])
    model.cuda().eval()
    data = {s: log_probs(model, cfg, tok, load_valid(cfg, s), AMP[cfg.train.precision]) for s in a.splits}
    del model
    torch.cuda.empty_cache()

    n = _dec["uk"].vocab_size
    sp = spm.SentencePieceProcessor(model_file=str(W2V / "tokenizer.model"))
    pieces = [sp.id_to_piece(i) for i in range(n)]
    methods = [("argmax", None, False), ("argmax+script", None, True)]
    methods += [(f"peak{t}", t, False) for t in a.thresholds] + [(f"peak{t}+script", t, True) for t in a.thresholds]
    res: dict = dict(run=run.name, ckpt=a.ckpt, lm_dirs=dirs, weights=weights, splits={})
    ctx = mp.get_context("fork")
    for s, (items, lps, greedy) in data.items():
        res["splits"][s] = {"greedy": scored(items, [tok.decode(h) for h in greedy])}
        for name, thr, script in methods:
            segs = [segment(lp, n, pieces, thr, script) for lp in lps]
            _jobs = [(lp[x:y], lang) for lp, sg in zip(lps, segs, strict=True) for lang, x, y in sg]
            with ctx.Pool(a.workers) as pool:
                texts = pool.map(_work, range(len(_jobs)), chunksize=8)
            hyps, k = [], 0
            for sg in segs:
                hyps.append(" ".join(t for t in texts[k : k + len(sg)] if t.strip()))
                k += len(sg)
            r = scored(items, hyps)
            mixed = [i for i, it in enumerate(items) if it.get("language") == "mixed"]
            mono = [i for i, it in enumerate(items) if it.get("language") != "mixed"]
            if mixed:
                ref = [tag_seq([(g["language"], 0, 0) for g in items[i]["segments"]]) for i in mixed]
                ok = sum(tag_seq(segs[i]) == t for i, t in zip(mixed, ref, strict=True))
                r["tag_seq_acc"] = round(100 * ok / len(mixed), 2)
            if mono:
                r["false_switch"] = round(100 * sum(len(tag_seq(segs[i])) > 1 for i in mono) / len(mono), 2)
            res["splits"][s][name] = r
            print(s, name, r, flush=True)
    (run / "cs_lm_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
