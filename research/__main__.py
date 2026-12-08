"""Command line: python -m research <init|status|check|analysts> [--db PATH]

  init       create the database (safe to repeat)
  status     rows per table, by layer
  check      run every layer checker and say what holds
  analysts   the eight analysts, what they write and who reads it
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import checks as C
from .db import INSIGHT_TABLES, MEASURED_TABLES, RAW_TABLES, connect
from .orchestrator import ANALYSTS

DEFAULT_DB = os.environ.get(
    "AT_RESEARCH_DB",
    str(Path(__file__).resolve().parents[1] / "data" / "research.db"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m research")
    p.add_argument("command", choices=("init", "status", "check",
                                       "analysts"))
    p.add_argument("--db", default=DEFAULT_DB)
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
    ok = True
    for layer, fn in C.LAYER_CHECKS.items():
        print(layer)
        for c in fn(db):
            ok &= c["ok"]
            print(f"   {'pass' if c['ok'] else 'FAIL'}  {c['name']}: "
                  f"{c['detail']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
