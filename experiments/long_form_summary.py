"""Markdown tables from runs/long_form/*.json: WER by input length, mean ± sd over seeds."""

import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from long_form import SPLITS, TARGETS

# Regular expressions over the run path: ConMamba run names alone would collide with the plain Mamba runs.
GROUPS = {
    "Attentive Mamba (w=4)": r"/attentive_w4_bi",
    "Mamba2": r"/mamba2_bi",
    "Conformer, 5 x 256": r"/conformer_5L_s",
    "ConMamba, Attentive Mamba": r"ls100_conmamba/attentive_mamba_s",
    "ConMamba, Mamba2": r"ls100_conmamba/mamba2_s",
    "ConMamba, Attentive, LayerNorm conv": r"ls100_conmamba_long/ln_s",
    "ConMamba, Attentive, packed 30-120 s": r"ls100_conmamba_long/concat_s",
    "Conformer, packed 30-120 s": r"ls100_conformer_concat/conformer_concat_s",
    "Transformer, relative": r"/transformer_rel_s",
    "Transformer, sinusoidal": r"/transformer_s\d",
}
res = {}
for f in sorted(Path("runs/long_form").glob("gpu*.json")):
    res |= json.loads(f.read_text())


def runs_of(pattern):
    return [r for run, r in res.items() if re.search(pattern, run)]


for split in SPLITS:
    print(f"\n{split}: WER % (mean ± sd over 3 seeds); change relative to the original utterances\n")
    print(
        "| Encoder | "
        + " | ".join("utterances" if t == 0 else f"~{t} s" for t in TARGETS)
        + " | Change at the longest |"
    )
    print("|---|" + "---|" * (len(TARGETS) + 1))
    for name, prefix in GROUPS.items():
        rs = runs_of(prefix)
        if len(rs) != 3:
            print(f"| {name} | missing runs: {len(rs)} |")
            continue
        cells, means = [], []
        for t in TARGETS:
            w = [r[f"{split}@{t}"].get("wer") for r in rs]
            if None in w:
                cells.append("OOM")
                means.append(None)
                continue
            means.append(st.mean(w))
            cells.append(f"{st.mean(w):.2f} ± {st.stdev(w):.2f}")
        last = means[-1]
        change = f"{100 * (last / means[0] - 1):+.0f}%" if last is not None else "-"
        print(f"| {name} | " + " | ".join(cells) + f" | {change} |")
    print(
        f"\n{split}: segments and mean length (s): "
        + ", ".join(
            f"{t}: {rs[f'{split}@{t}']['segments']} x {rs[f'{split}@{t}']['mean_seconds']:.0f}"
            for rs in [next(iter(res.values()))]
            for t in TARGETS
        )
    )
