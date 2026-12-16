"""Markdown table from runs/*/eval.json and log.jsonl."""

import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/ls100")
print(
    "| Run | Params (M) | Size fp32 (MB) | dev-clean | dev-other | test-clean | test-other "
    "| Train audio-s/s | Train peak GiB | Latency p50 / p95 ms | RTF |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for f in sorted(root.glob("*/eval.json")):
    e = json.loads(f.read_text())
    tr = [r for r in map(json.loads, (f.parent / "log.jsonl").read_text().splitlines()) if r["kind"] == "train"]
    s, lat = e["splits"], e["single_stream"]
    w = " | ".join(f"{s[k]['wer']:.2f}" for k in ("dev-clean", "dev-other", "test-clean", "test-other"))
    print(
        f"| {e['run']} | {e['params'] / 1e6:.2f} | {e['weights_mb_fp32']:.1f} | {w} "
        f"| {st.median(r['audio_sec_per_sec'] for r in tr):.0f} "
        f"| {max(r['peak_gib'] for r in tr):.1f} | {lat['latency_ms_p50']:.1f} / {lat['latency_ms_p95']:.1f} "
        f"| {lat['rtf']:.5f} |"
    )
