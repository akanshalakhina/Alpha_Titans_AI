"""YouTube Research Intelligence: competitor research, kept apart from
production.

Layers: raw (as fetched, append-only) -> measured (code) -> insight (AI,
cited) -> playbook (what production reads). See db.py for the rules and
orchestrator.py for the eight analysts.

Production code must not import this package. It reads only the playbook
file this package writes.
"""

from .db import connect  # noqa: F401
