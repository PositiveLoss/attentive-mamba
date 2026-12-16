"""Mean, sample standard deviation and Welch t over seeds for the main comparison."""

import json
import math
import statistics as st
from pathlib import Path

K = ("dev-clean", "dev-other", "test-clean", "test-other")


def load(m):
    fs = [f"runs/ls100/{m}/eval.json", *(f"runs/ls100_seeds/{m}_s{s}/eval.json" for s in (1, 2))]
    return [json.loads(Path(f).read_text()) for f in fs]


def joined(x):
    return " / ".join(f"{v:.2f}" for v in x)


def spread(x):
    return f"{st.mean(x):.2f} ± {st.stdev(x):.2f}"


A, M = load("attentive_w4_bi"), load("mamba2_bi")
print(
    "| Set | Attentive seeds 0/1/2 | mean ± sd | Mamba2 seeds 0/1/2 | mean ± sd "
    "| Difference | Relative | Welch t (df) |\n|---|---|---|---|---|---|---|---|"
)
for k in K:
    a, m = ([r["splits"][k]["wer"] for r in X] for X in (A, M))
    va, vm = st.variance(a) / 3, st.variance(m) / 3
    d = st.mean(a) - st.mean(m)
    t = d / math.sqrt(va + vm)
    df = (va + vm) ** 2 / (va**2 / 2 + vm**2 / 2)
    print(
        f"| {k} | {joined(a)} | {spread(a)} | {joined(m)} | {spread(m)} "
        f"| {d:+.2f} | {100 * d / st.mean(m):+.1f}% | {t:.1f} ({df:.1f}) |"
    )
