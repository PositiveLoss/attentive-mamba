"""Clean training manifests from audit_analyze.py's decisions: drop the clips marked "drop", give the clips marked
"relabel" their new language, keep everything else as it is (including clips outside the duration filter).

Usage: audit_clean.py AUDIT_DIR DATA_ROOT SPLIT ...   -> DATA_ROOT/clean/<SPLIT>.jsonl and AUDIT_DIR/clean.json
"""

import json
import sys
from pathlib import Path


def main():
    audit, root, splits = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    decision = {}
    for line in (audit / "scored.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["action"] != "keep":
            decision[r["id"]] = (r["action"], r["new_lang"])
    (root / "clean").mkdir(exist_ok=True)
    report = {}
    for s in splits:
        kept, stats = [], dict(clips=0, dropped=0, dropped_hours=0.0, relabelled=0)
        for line in (root / f"{s}.jsonl").read_text().splitlines():
            it = json.loads(line)
            stats["clips"] += 1
            act, lang = decision.get(it["id"], ("keep", None))
            if act == "drop":
                stats["dropped"] += 1
                stats["dropped_hours"] += it["seconds"] / 3600
                continue
            if act == "relabel":
                it["language"] = lang
                stats["relabelled"] += 1
            kept.append(json.dumps(it, ensure_ascii=False) + "\n")
        (root / "clean" / f"{s}.jsonl").write_text("".join(kept))
        stats["dropped_hours"] = round(stats["dropped_hours"], 2)
        report[s] = stats
        print(s, stats, flush=True)
    (audit / "clean.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
