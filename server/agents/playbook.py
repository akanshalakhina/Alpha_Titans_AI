"""What the competitor research learned, as defaults for the agents.

The research subsystem (research/ at the repository root) studies the top
LEGO build channels and exports one file, research_playbook.json, next to
this module. This module only READS that file; it never imports the
research package, and the agents work exactly as before when the file is
missing or switched off.

What the playbook may do
------------------------
  * set the length of a vertical video (a Short) when the operator did not
    ask for one - the operator's own choice always wins;
  * add a short, plainly labelled section to the prompts of the agents that
    plan, tell and title the video;
  * give the Critic a length limit for Shorts.

It never names a clip, a timestamp or a word that must appear: it is
guidance from other channels' data, and the footage in front of the agent
outranks it.

Switch: AT_PLAYBOOK=off disables it; AT_PLAYBOOK=<path> reads another file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "research_playbook.json"
OFF = {"off", "0", "false", "no", "none", ""}


@dataclass(frozen=True)
class Playbook:
    version: int
    data_read: str | None
    channels: tuple[str, ...]
    short_target_s: float
    short_max_s: float
    rules: tuple[dict, ...] = field(default_factory=tuple)

    def rules_for(self, role: str) -> list[dict]:
        return [r for r in self.rules if role in (r.get("roles") or [])]

    def guidance(self, role: str, *, vertical: bool | None = None) -> str:
        """A prompt section for one agent. Empty when nothing applies."""
        rules = self.rules_for(role)
        if vertical is True:
            rules = [r for r in rules if r["id"] != "long_form"]
        elif vertical is False:
            rules = [r for r in rules if not r["id"].startswith("short_")]
        if not rules:
            return ""
        rows = ["WHAT WORKS ON TOP LEGO BUILD CHANNELS (research on "
                f"{len(self.channels)} channels, read {self.data_read}) - "
                "DEFAULTS, NOT ORDERS",
                "  The footage and the operator's request come first. Use "
                "these where they fit what is really here; never invent a "
                "moment to satisfy one."]
        for r in rules:
            rows.append(f"  - {r['rule']} [{r.get('confidence', '?')} "
                        f"confidence]")
        return "\n".join(rows) + "\n"


def _path() -> Path | None:
    raw = os.environ.get("AT_PLAYBOOK")
    if raw is None:
        return DEFAULT_PATH
    if raw.strip().lower() in OFF:
        return None
    return Path(raw)


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> Playbook | None:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        short = d.get("short") or {}
        target = float(short["target_s"])
        cap = float(short["max_s"])
        if not (5 <= target <= cap <= 180):
            return None
        rules = tuple(r for r in d.get("rules") or []
                      if isinstance(r, dict) and r.get("id")
                      and isinstance(r.get("rule"), str))
        return Playbook(version=int(d.get("version") or 0),
                        data_read=d.get("data_read"),
                        channels=tuple(d.get("channels") or ()),
                        short_target_s=target, short_max_s=cap, rules=rules)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load() -> Playbook | None:
    """The playbook in force, or None (switched off, missing or broken)."""
    p = _path()
    if p is None or not p.is_file():
        return None
    return _load(str(p), p.stat().st_mtime)


def section(role: str, *, vertical: bool | None = None) -> str:
    """Prompt text for `role`, or "" - safe to append unconditionally.

    Two sources: the competitor research (other channels) and, the brief's
    feedback loop, what OUR channel's own numbers say (`channel_insights`,
    written by `runner channel-report`)."""
    pb = load()
    out = pb.guidance(role, vertical=vertical) if pb else ""
    return out + channel_section(role)


INSIGHTS_PATH = Path(__file__).resolve().parent / "channel_insights.json"


def channel_section(role: str) -> str:
    """Our own channel's lessons for `role`, or "". AT_CHANNEL_INSIGHTS=off
    turns it off; =<path> reads another file."""
    raw = os.environ.get("AT_CHANNEL_INSIGHTS")
    if raw is not None and raw.strip().lower() in OFF:
        return ""
    p = Path(raw) if raw else INSIGHTS_PATH
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    rows = [i for i in d.get("ideas") or []
            if role in (i.get("roles") or []) and i.get("idea")]
    if not rows:
        return ""
    head = (f"WHAT OUR OWN CHANNEL'S NUMBERS SAY ({d.get('count', '?')} "
            f"videos, data to {d.get('last_day', '?')}) - LEADS TO TEST")
    lines = [head, "  Small sample: follow these only where the footage "
             "supports them."]
    lines += [f"  - {i['idea']} ({i.get('evidence', '')})" for i in rows]
    return nl_join(lines)


def nl_join(lines) -> str:
    return "\n".join(lines) + "\n"


__all__ = ["DEFAULT_PATH", "INSIGHTS_PATH", "Playbook", "channel_section", "load",
           "section"]
