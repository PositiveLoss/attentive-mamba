"""Forward run starts, every validation, and finishes from runs/*/log.jsonl to mlbot.

Usage: mlbot_report.py ROOT QUEUE_PID    Exits once QUEUE_PID is gone and everything is sent.
Progress is kept in ROOT/mlbot_state.json, so a restart neither repeats nor loses events.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

root, queue = Path(sys.argv[1]), int(sys.argv[2])
state_file = root / "mlbot_state.json"
state = json.loads(state_file.read_text()) if state_file.exists() else {}


def mlbot(*args):
    r = subprocess.run(["mlbot", *map(str, args), "--strict"], capture_output=True, text=True, timeout=120)
    print(
        time.strftime("%T"),
        "ok" if r.returncode == 0 else "FAILED",
        *args,
        (r.stdout + r.stderr).strip()[:300],
        flush=True,
    )
    return r.returncode == 0


def train_pid(run):
    """The main training process: matching --out whose parent is not itself a match (skips dataloader workers)."""
    found = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            argv = (p / "cmdline").read_bytes().split(b"\0")
            ppid = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError):
            continue
        if b"attentive_mamba.train" in argv and any(a.decode().endswith(f"/{run}") for a in argv):
            found[int(p.name)] = ppid
    return next((pid for pid, ppid in found.items() if ppid not in found), None)


YODAS = "yodas" in root.name
XL = "yodas_xl" in root.name  # 50h + 650h + 820h
# Validation metrics forwarded besides the selected "wer", as key=value with "/" and "-" turned into "_".
EXTRA = re.compile(r"^(fleurs-dev|dev|dev-cs)/((uk|ru|en)/wer|wer|lid_acc|cs_tag_seq_acc)$")


def handle(run, r, ctx):
    family = next((f for f in ("conmamba", "conformer") if f in root.name), "attmamba")
    if run.startswith("conformer"):
        family = "conformer"
    name = f"{family}-yodas{'-xl' if XL else ''}-{run}" if YODAS else f"{family}-ls100-{run}"
    data = f"yodas-tinyasr-{'50h+650h+820h' if XL else '50h'} uk/ru/en" if YODAS else "LibriSpeech train-clean-100"
    target = "FLEURS-dev uk" if YODAS else "dev-clean"
    if r["kind"] == "start":
        ctx["total"] = r["total_steps"]
        pid = train_pid(run)
        return mlbot(
            "start",
            name,
            "--total-steps",
            r["total_steps"],
            "--primary",
            "wer",
            "--log",
            (root / f"{run}.out").resolve(),
            *(["--pid", pid] if pid else []),
            "--note",
            f"{run}, {data}, {r['params'] / 1e6:.1f}M params, CTC greedy, WER % on {target}",
        )
    if r["kind"] == "valid":
        return mlbot(
            "eval",
            name,
            "--step",
            r["step"],
            "--total-steps",
            ctx["total"],
            "--primary",
            "wer",
            "--note",
            f"epoch {r['epoch']}",
            f"wer={r['wer']:.2f}",
            *(
                [f"nll_per_token={r['nll_per_token']:.4f}"]
                if "nll_per_token" in r
                else [f"{re.sub('[/-]', '_', k)}={v:.2f}" for k, v in r.items() if EXTRA.match(k)]
            ),
        )
    if r["kind"] == "done":
        return mlbot("finish", name, "--status", "ok", "--note", f"best {target} WER {r['best_wer']:.2f}%")
    return True


def poll():
    clean = True
    for log in sorted(root.glob("*/log.jsonl")):
        run = log.parent.name
        ctx = state.setdefault(run, dict(lines=0, total=0, final=False))
        lines = log.read_text().split("\n")[:-1]  # drop a partially written last line
        while ctx["lines"] < len(lines):
            if not handle(run, json.loads(lines[ctx["lines"]]), ctx):
                clean = False
                break
            ctx["lines"] += 1
        ev = log.parent / "eval.json"
        if ev.exists() and not ctx["final"] and ctx["lines"] == len(lines):
            s = json.loads(ev.read_text())["splits"]
            ctx["final"] = mlbot(
                "send",
                f"{run}: final WER % (best checkpoint)  "
                + "  ".join(
                    f"{k} {v['wer']:.2f}"
                    + (f" (uk {v['uk/wer']:.2f})" if "uk/wer" in v and ("ru/wer" in v or "en/wer" in v) else "")
                    for k, v in s.items()
                ),
            )
            clean &= ctx["final"]
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.rename(state_file)
    return clean


while True:
    alive = os.path.exists(f"/proc/{queue}")
    ok = poll()
    if not alive and ok:
        break
    time.sleep(3 if ok else 30)
print("queue ended, all events delivered", flush=True)
