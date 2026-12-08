"""Writing AI interpretations: cited, signed, or not at all.

A model may say anything; only what it can point to is kept. Every insight
row carries `evidence` - the video IDs it is based on. IDs that are not in
raw_videos are dropped (that is what an invented citation looks like). A
row left with no evidence is refused, and the caller is told why.

A cross-channel pattern is a stronger claim, so it has a stronger rule: the
channels it applies to are worked out here from its supporting videos -
never taken from the model - and fewer than MIN_PATTERN_CHANNELS refuses it.
"""

from __future__ import annotations

import json
import time
import uuid

from .db import INSIGHT_TABLES

MIN_PATTERN_CHANNELS = 2

# What each per-video insight table accepts besides the shared columns.
FIELDS = {
    "insight_hooks": ("hook_type", "hook_text", "first_frame_desc",
                      "seconds_to_payoff"),
    "insight_visual_patterns": ("beats_json", "reveal_at_s"),
    "insight_audio_patterns": ("music_role", "sfx_style"),
    "insight_titles_thumbs": ("title_pattern", "thumb_traits_json"),
    "insight_audience": ("themes_json", "top_requests_json"),
}


def known_videos(db, ids) -> list[str]:
    """The IDs from `ids` that exist in raw_videos, order kept, no repeats."""
    seen, out = set(), []
    for i in ids or []:
        if not isinstance(i, str) or i in seen:
            continue
        seen.add(i)
        if db.execute("SELECT 1 FROM raw_videos WHERE video_id=? LIMIT 1",
                      (i,)).fetchone():
            out.append(i)
    return out


def _signed(model: str, prompt_version: str) -> None:
    if not model or not prompt_version:
        raise ValueError("an insight must name its model and prompt version")


def write_insight(db, table: str, video_id: str, fields: dict, *,
                  evidence, model: str, prompt_version: str) -> dict:
    """Store one per-video insight. Returns what was kept and dropped."""
    if table not in FIELDS:
        raise ValueError(f"{table} is not a per-video insight table")
    _signed(model, prompt_version)
    unknown = set(fields) - set(FIELDS[table])
    if unknown:
        raise ValueError(f"{table} has no column(s): {sorted(unknown)}")
    kept = known_videos(db, evidence)
    dropped = [e for e in evidence or [] if e not in kept]
    if video_id not in kept and known_videos(db, [video_id]):
        kept.insert(0, video_id)           # a video is evidence about itself
    if not kept:
        return {"written": False, "kept": [], "dropped": dropped,
                "reason": "no evidence that exists in raw_videos"}
    cols = ("video_id", *fields, "model", "prompt_version", "evidence_json",
            "created_at")
    vals = (video_id, *fields.values(), model, prompt_version,
            json.dumps(kept), time.time())
    db.execute(f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) "
               f"VALUES ({','.join('?' * len(cols))})", vals)
    db.commit()
    return {"written": True, "kept": kept, "dropped": dropped}


def write_pattern(db, statement: str, *, applies_to: str, supporting,
                  model: str, prompt_version: str, effect_size=None,
                  confidence=None) -> dict:
    """Store a cross-channel pattern if its evidence spans enough channels."""
    _signed(model, prompt_version)
    if applies_to not in ("short", "long", "both"):
        raise ValueError("applies_to must be short, long or both")
    kept = known_videos(db, supporting)
    dropped = [e for e in supporting or [] if e not in kept]
    channels = sorted({r["channel_id"] for r in db.execute(
        f"SELECT DISTINCT channel_id FROM raw_videos WHERE video_id IN "
        f"({','.join('?' * len(kept))})", kept)}) if kept else []
    if len(channels) < MIN_PATTERN_CHANNELS:
        return {"written": False, "kept": kept, "dropped": dropped,
                "channels": channels,
                "reason": f"evidence spans {len(channels)} channel(s); "
                          f"a pattern needs {MIN_PATTERN_CHANNELS}"}
    pid = uuid.uuid4().hex[:12]
    db.execute("INSERT INTO insight_patterns VALUES (?,?,?,?,?,?,?,?,?,?,?)",
               (pid, statement, applies_to, json.dumps(channels),
                json.dumps(kept), effect_size, confidence, model,
                prompt_version, json.dumps(kept), time.time()))
    db.commit()
    return {"written": True, "pattern_id": pid, "kept": kept,
            "dropped": dropped, "channels": channels}


assert set(FIELDS) | {"insight_patterns"} == set(INSIGHT_TABLES)

__all__ = ["FIELDS", "MIN_PATTERN_CHANNELS", "known_videos",
           "write_insight", "write_pattern"]
