"""
Does a higher review resolution agree better with a person?

    python -m agents.tools.review_calibration labels.csv SRC_DIR [--out report.json]

`labels.csv` (template: outputs/for_sir/Upgrade_Dec2026/review_labels_CutC.csv)
has one row per join or shot. A person fills `human_label`:

    join rows:  continuous | break
    shot rows:  good | average | poor      (is the build step clearly visible?)

Rows without a label are skipped. Every labelled join is sent to the same
join check the pipeline uses at three sizes (the old 144 px shot strip, the
new 270 px join view, the 540 px re-check), and every labelled shot to the
shot preflight at the old and a doubled tile. The report gives agreement with
the person per size, how often the model said "unclear", and tokens and cost.
The model never sees the human labels.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import time
from pathlib import Path

TILES = {"old_144px": 256, "join_270px": 480, "detail_540px": 960}


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if (r.get("human_label") or "").strip()]


def _join_answer(llm, picture, ident):
    from ..creative_hook import JOIN_PROMPT
    from .llm_tools import prefer_for
    raw, reply = llm.complete_json(JOIN_PROMPT + json.dumps({"ids": [ident]}),
                                   images=[base64.b64encode(picture).decode("ascii")],
                                   max_tokens=400, prefer=prefer_for("story"))
    row = (raw or {}).get("joins", [{}])[0] if isinstance(raw, dict) else {}
    if not isinstance(row, dict):
        row = {}
    verdict = ("unclear" if row.get("unclear") is True else
               "continuous" if row.get("continuous") is True else
               "break" if row.get("continuous") is False else "invalid")
    return verdict, reply


def _shot_answer(llm, picture, label):
    from .llm_tools import prefer_for
    from .shot_check import PREFLIGHT
    raw, reply = llm.complete_json(PREFLIGHT + f"1. Label: {label or '(none)'}",
                                   images=[base64.b64encode(picture).decode("ascii")],
                                   max_tokens=900, prefer=prefer_for("shot_check"))
    rows = raw.get("shots") if isinstance(raw, dict) else None
    row = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
    grade = row.get("visibility")
    if type(grade) not in (int, float):
        return "invalid", reply
    return ("good" if grade >= 8 else "average" if grade >= 5 else "poor"), reply


def run(labels, src, out=None):
    from ..creative_hook import _side_by_side
    from .llm_tools import LLMClient
    from .shot_check import strip_jpeg
    llm = LLMClient()
    if not llm.available():
        raise SystemExit("no model configured")
    src = Path(src)
    results = {name: {"agree": 0, "total": 0, "unclear": 0, "invalid": 0,
                      "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "seconds": 0.0}
               for name in TILES}
    detail = []
    for row in _rows(labels):
        human = row["human_label"].strip().lower()
        for name, tile in TILES.items():
            if row["kind"] == "shot" and name == "join_270px":
                continue
            started = time.time()
            if row["kind"] == "join":
                end_a, start_b = float(row["end_a"]), float(row["start_b"])
                left = strip_jpeg(src / row["clip_a"], [end_a - 0.4, end_a - 0.04], tile=tile)
                right = strip_jpeg(src / row["clip_b"], [start_b + 0.04, start_b + 0.4], tile=tile)
                if not left or not right:
                    continue
                verdict, reply = _join_answer(llm, _side_by_side(left, right), row["id"])
            else:
                a, b = float(row["end_a"]), float(row["start_b"])
                times = [a + (b - a) * k for k in (0.07, 0.27, 0.5, 0.73, 0.93)]
                picture = strip_jpeg(src / row["clip_a"], times, tile=tile)
                if not picture:
                    continue
                verdict, reply = _shot_answer(llm, picture, "")
            r = results[name]
            r["total"] += 1
            r["agree"] += verdict == human
            r["unclear"] += verdict == "unclear"
            r["invalid"] += verdict == "invalid"
            r["seconds"] += time.time() - started
            if reply is not None:
                r["tokens_in"] += reply.tokens_in
                r["tokens_out"] += reply.tokens_out
                r["usd"] += reply.usd
            detail.append({"kind": row["kind"], "id": row["id"], "size": name,
                           "human": human, "model": verdict})
    for r in results.values():
        r["agreement"] = round(r["agree"] / r["total"], 3) if r["total"] else None
        r["usd"] = round(r["usd"], 4)
        r["seconds"] = round(r["seconds"], 1)
    report = {"labels": str(labels), "by_size": results, "answers": detail}
    if out:
        Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("labels")
    ap.add_argument("src")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    report = run(args.labels, args.src, args.out)
    json.dump(report["by_size"], sys.stdout, indent=2)


if __name__ == "__main__":
    main()
