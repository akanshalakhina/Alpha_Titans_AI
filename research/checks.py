"""Checkers, one per layer. When one fails, the layers after it do not run:
a measured table built on broken raw rows would look fine and be wrong.

Each returns a list of {"name", "ok", "detail"} - the same shape as
server/datalayers, so the two read alike on screen and in logs.
"""

from __future__ import annotations

import json

SHORT_MAX_S = 180          # YouTube's own upper limit for a Short


def check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _count(db, sql, args=()) -> int:
    return db.execute(sql, args).fetchone()[0]


def raw(db) -> list[dict]:
    videos = _count(db, "SELECT COUNT(DISTINCT video_id) FROM raw_videos")
    no_id = _count(db, "SELECT COUNT(*) FROM raw_videos WHERE "
                       "video_id IS NULL OR video_id = '' OR "
                       "channel_id IS NULL OR channel_id = ''")
    orphan_videos = _count(db, """
        SELECT COUNT(DISTINCT v.channel_id) FROM raw_videos v
        WHERE NOT EXISTS (SELECT 1 FROM raw_channels c
                          WHERE c.channel_id = v.channel_id)""")
    orphan_metrics = _count(db, """
        SELECT COUNT(*) FROM raw_video_metrics m
        WHERE NOT EXISTS (SELECT 1 FROM raw_videos v
                          WHERE v.video_id = m.video_id)""")
    negative = _count(db, "SELECT COUNT(*) FROM raw_video_metrics WHERE "
                          "views < 0 OR likes < 0 OR comments < 0")
    long_shorts = _count(db, "SELECT COUNT(*) FROM raw_videos WHERE "
                             "is_short = 1 AND duration_s > ?",
                         (SHORT_MAX_S,))
    return [
        check("videos_present", videos > 0, f"{videos} video(s)"),
        check("keys_present", no_id == 0,
              f"{no_id} video row(s) without a video or channel id"),
        check("channels_known", orphan_videos == 0,
              f"{orphan_videos} channel(s) with videos but no channel row"),
        check("metrics_linked", orphan_metrics == 0,
              f"{orphan_metrics} metric row(s) for unknown videos"),
        check("metrics_sane", negative == 0,
              f"{negative} metric row(s) with a negative count"),
        check("shorts_plausible", long_shorts == 0,
              f"{long_shorts} Short(s) longer than {SHORT_MAX_S}s"),
    ]


def measured(db) -> list[dict]:
    rows = _count(db, "SELECT COUNT(*) FROM measured_performance")
    orphan = 0
    for t in ("measured_performance", "measured_visual", "measured_audio",
              "measured_thumbnail"):
        orphan += _count(db, f"""
            SELECT COUNT(*) FROM {t} m WHERE NOT EXISTS
            (SELECT 1 FROM raw_videos v WHERE v.video_id = m.video_id)""")
    mixed = _count(db, """
        SELECT COUNT(*) FROM measured_performance p WHERE EXISTS
        (SELECT 1 FROM raw_videos v WHERE v.video_id = p.video_id AND
         ((v.is_short = 1 AND p.format != 'short') OR
          (v.is_short = 0 AND p.format != 'long')))""")
    bad = _count(db, "SELECT COUNT(*) FROM measured_performance WHERE "
                     "outlier_x < 0 OR views_per_day < 0")
    return [
        check("performance_present", rows > 0, f"{rows} video(s) scored"),
        check("measured_linked", orphan == 0,
              f"{orphan} measured row(s) for videos not in raw"),
        check("formats_kept_apart", mixed == 0,
              f"{mixed} row(s) whose format disagrees with raw"),
        check("scores_sane", bad == 0, f"{bad} row(s) with a negative score"),
    ]


def insight(db) -> list[dict]:
    from .db import INSIGHT_TABLES
    unsigned = uncited = ghost = 0
    for t in INSIGHT_TABLES:
        for r in db.execute(f"SELECT model, prompt_version, evidence_json "
                            f"FROM {t}"):
            if not r["model"] or not r["prompt_version"]:
                unsigned += 1
            try:
                ev = json.loads(r["evidence_json"] or "[]")
            except ValueError:
                ev = []
            if not ev:
                uncited += 1
            for vid in ev:
                if not db.execute("SELECT 1 FROM raw_videos WHERE "
                                  "video_id=? LIMIT 1", (vid,)).fetchone():
                    ghost += 1
    narrow = sum(1 for r in db.execute(
        "SELECT channels_json FROM insight_patterns")
        if len(json.loads(r["channels_json"] or "[]")) < 2)
    return [
        check("signed", unsigned == 0,
              f"{unsigned} insight(s) without a model or prompt version"),
        check("cited", uncited == 0, f"{uncited} insight(s) with no evidence"),
        check("citations_real", ghost == 0,
              f"{ghost} citation(s) to videos not in raw"),
        check("patterns_cross_channel", narrow == 0,
              f"{narrow} pattern(s) seen on fewer than 2 channels"),
    ]


LAYER_CHECKS = {"raw": raw, "measured": measured, "insight": insight}

__all__ = ["LAYER_CHECKS", "SHORT_MAX_S", "check", "insight", "measured",
           "raw"]
