# ruff: noqa: RUF001  (Ukrainian messages)
"""Send the yodas-xl status (download or training progress) to mlbot every INTERVAL seconds until QUEUE_PID ends.

Usage: status_yodas_xl.py QUEUE_PID [INTERVAL] [RUN ...]   (default runs: tags_uk tags)
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

queue = int(sys.argv[1])
interval = int(sys.argv[2]) if len(sys.argv) > 2 else 1800
RUNS = sys.argv[3:] or ["tags_uk", "tags"]
data = Path.home() / "data"
runs = Path("runs/yodas_xl_conmamba")
TOTAL = {"650h": 119, "820h": 100}


def lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def status() -> str:
    free = shutil.disk_usage("/").free / 1e9
    parts = []
    for name, total in TOTAL.items():
        done = len(lines(data / f"yodas-tinyasr-{name}" / "done.txt"))
        if done < total:
            parts.append(f"{name} {done}/{total}")
    msg = f"yodas-xl: {'шарди ' + ', '.join(parts) + '; ' if parts else ''}вільно на / {free:.0f} ГБ"
    for run in RUNS:
        recs = [json.loads(x) for x in lines(runs / run / "log.jsonl")]
        if not recs:
            continue
        start = next((r for r in recs if r["kind"] == "start"), {})
        tr = [r for r in recs if r["kind"] == "train"]
        va = [r for r in recs if r["kind"] == "valid"]
        if any(r["kind"] == "done" for r in recs):
            msg += f"\n{run}: готово"
            continue
        if tr:
            t = tr[-1]
            total = start.get("total_steps", 0)
            if run.endswith("_uk"):
                total = min(total, 2000) if total else 2000
            msg += (
                f"\n{run}: крок {t['step']}/{total}, епоха {t['epoch']}, loss {t['loss']:.3f}, "
                f"{t['audio_sec_per_sec']:.0f} с аудіо/с"
            )
            if total and t["audio_sec_per_sec"]:
                left = (total - t["step"]) * 1200 / t["audio_sec_per_sec"] / 3600
                msg += f", лишилось ~{left:.1f} год"
        if va:
            msg += f"; остання валідація WER {va[-1]['wer']:.2f}"
    return msg


while os.path.exists(f"/proc/{queue}"):
    subprocess.run(["mlbot", "send", status(), "--silent"], timeout=120)
    time.sleep(interval)
