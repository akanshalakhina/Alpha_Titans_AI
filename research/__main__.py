"""Command line: python -m research <command> [--db PATH]

  init       create the database (safe to repeat)
  status     rows per table, by layer
  check      run every layer checker and say what holds
  analysts   the eight analysts, what they write and who reads it
  run        collect (analyst 1) and score (analyst 2), with checkers
  score      re-score from what is already collected (no network)
  top        the strongest outliers per channel and format
  playbook   export the rules production agents read

Collection reads public YouTube pages with yt-dlp (run as a separate
program) and needs no API key. Options for `run`:
  --only @Handle [...]   just these channels
  --limit N              videos listed per tab (default 300)
  --newest N --top N     videos read in full per tab (default 5 and 10)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import checks as C
from .db import INSIGHT_TABLES, MEASURED_TABLES, RAW_TABLES, connect
from .orchestrator import ANALYSTS, run

HERE = Path(__file__).resolve().parent
DEFAULT_DB = os.environ.get(
    "AT_RESEARCH_DB", str(HERE.parent / "data" / "research" / "research.db"))


def _config() -> dict:
    return json.loads((HERE / "channels.json").read_text(encoding="utf-8"))


def _print_checks(checks) -> bool:
    ok = True
    for c in checks:
        ok &= c["ok"]
        print(f"   {'pass' if c['ok'] else 'FAIL'}  {c['name']}: "
              f"{c['detail']}")
    return ok


def main(argv=None, *, fetcher=None) -> int:
    p = argparse.ArgumentParser(prog="python -m research")
    p.add_argument("command", choices=("init", "status", "check", "analysts",
                                       "run", "score", "top", "playbook"))
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--only", nargs="*")
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--newest", type=int, default=5)
    p.add_argument("--top", type=int, default=10)
    a = p.parse_args(argv)

    if a.command == "analysts":
        for x in ANALYSTS:
            print(f"{x.number}. {x.name} [{x.layer}]")
            print(f"   writes: {', '.join(x.writes)}")
            print(f"   read by: {', '.join(x.consumers)}")
        return 0

    db = connect(a.db)
    if a.command == "init":
        print(f"research database ready: {a.db}")
        return 0
    if a.command == "status":
        for name, tables in (("raw", RAW_TABLES),
                             ("measured", MEASURED_TABLES),
                             ("insight", INSIGHT_TABLES)):
            print(name)
            for t in tables:
                n = db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                print(f"   {t:<26} {n}")
        return 0
    if a.command == "check":
        ok = True
        for layer, fn in C.LAYER_CHECKS.items():
            print(layer)
            ok &= _print_checks(fn(db))
        return 0 if ok else 1
    if a.command == "score":
        from .performance import score
        return 0 if _print_checks(score(db)) else 1
    if a.command == "playbook":
        from .playbook import export
        print(f"playbook written: {export(db)}")
        return 0
    if a.command == "top":
        from .performance import top
        for r in top(db):
            print(f"{(r['handle'] or r['channel_id']):<20} {r['format']:<5} "
                  f"x{r['outlier_x']:<7} {r['views']:>12,}  "
                  f"{(r['title'] or '')[:60]}  youtu.be/{r['video_id']}")
        return 0

    # run: analysts 1 and 2 through the orchestrator, with checkers
    from .collect import YtDlpFetcher, collect_all
    from .performance import score
    cfg = _config()
    handles = a.only or [c["handle"] for c in cfg["channels"]]
    refs = [] if a.only else [r["video_id"]
                              for r in cfg.get("reference_videos", [])]
    f = fetcher or YtDlpFetcher()
    raw_dir = Path(a.db).parent / "raw"
    steps = {
        1: lambda d: collect_all(d, f, handles, reference_videos=refs,
                                 raw_dir=raw_dir, list_limit=a.limit,
                                 newest=a.newest, top=a.top),
        2: lambda d: score(d),
    }
    out = run(db, steps, stop_after="measured")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
