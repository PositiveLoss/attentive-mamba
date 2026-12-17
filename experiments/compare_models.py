"""Mean ± sd over three seeds for every encoder, and Welch's t-test of each against Attentive Mamba."""

import json
import math
import statistics as st
from pathlib import Path

K = ("dev-clean", "dev-other", "test-clean", "test-other")
MODELS = {
    "Attentive Mamba (w=4)": [
        "runs/ls100/attentive_w4_bi",
        "runs/ls100_seeds/attentive_w4_bi_s1",
        "runs/ls100_seeds/attentive_w4_bi_s2",
    ],
    "Mamba2": ["runs/ls100/mamba2_bi", "runs/ls100_seeds/mamba2_bi_s1", "runs/ls100_seeds/mamba2_bi_s2"],
    "Conformer, 5 x 256": [f"runs/ls100_attention/conformer_5L_s{s}" for s in range(3)],
    "ConMamba, Attentive Mamba mixer": [f"runs/ls100_conmamba/attentive_mamba_s{s}" for s in range(3)],
    "ConMamba, Mamba2 mixer": [f"runs/ls100_conmamba/mamba2_s{s}" for s in range(3)],
    "ConMamba, Attentive, LayerNorm conv": [f"runs/ls100_conmamba_long/ln_s{s}" for s in range(3)],
    "ConMamba, Attentive, packed 30-120 s": [f"runs/ls100_conmamba_long/concat_s{s}" for s in range(3)],
    "Conformer, packed 30-120 s": [f"runs/ls100_conformer_concat/conformer_concat_s{s}" for s in range(3)],
    "Transformer, relative positions": [f"runs/ls100_attention/transformer_rel_s{s}" for s in range(3)],
    "Transformer, sinusoidal positions": [f"runs/ls100_attention/transformer_s{s}" for s in range(3)],
}


def t_sf(t, df):
    """Two-sided p-value of Student's t, by Simpson integration of the density."""
    t, n = abs(t), 2000
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    f = [c * (1 + (t * i / n) ** 2 / df) ** (-(df + 1) / 2) for i in range(n + 1)]
    area = t / n / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))
    return 1 - 2 * area


def welch(a, b):
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    t = (st.mean(a) - st.mean(b)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return t_sf(t, df)


runs = {m: [json.loads(Path(d, "eval.json").read_text()) for d in ds] for m, ds in MODELS.items()}
wer = {m: {k: [r["splits"][k]["wer"] for r in rs] for k in K} for m, rs in runs.items()}
print("| Encoder | Params (M) | " + " | ".join(K) + " | Train audio-s/s | Latency p50 ms |")
print("|---|---|" + "---|" * (len(K) + 2))
for m, rs in runs.items():
    speed = st.median(
        st.median(
            x["audio_sec_per_sec"]
            for x in map(json.loads, Path(d, "log.jsonl").read_text().splitlines())
            if x["kind"] == "train"
        )
        for d in MODELS[m]
    )
    cells = [f"{st.mean(wer[m][k]):.2f} ± {st.stdev(wer[m][k]):.2f}" for k in K]
    lat = st.mean(r["single_stream"]["latency_ms_p50"] for r in rs)
    print(f"| {m} | {rs[0]['params'] / 1e6:.2f} | " + " | ".join(cells) + f" | {speed:.0f} | {lat:.1f} |")
ref = next(iter(wer))
print(f"\nWelch p-values against {ref}:\n")
print("| Encoder | " + " | ".join(K) + " |\n|---|" + "---|" * len(K))
for m in list(wer)[1:]:
    print(f"| {m} | " + " | ".join(f"{welch(wer[ref][k], wer[m][k]):.3f}" for k in K) + " |")
