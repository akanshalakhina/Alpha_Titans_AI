"""Analyst 2, Video Performance: which videos did unusually well, by code.

OUTLIER
-------
A video's views divided by the median views of its neighbours: the
WINDOW videos the same channel uploaded around it, in the same format.
Neighbours, not the whole channel, because a channel that grew from 10K to
2M subscribers should not make every recent video look like a hit. The
video itself is left out of its own median. 1.0 is a normal video for that
channel at that time; 3.0 is three times normal.

BREAKOUT
--------
At least BREAKOUT_X times the median of the BREAKOUT_PRIOR videos uploaded
just before it (the rule from ytb-research-skills). Needs at least
MIN_PRIOR earlier videos; otherwise it is left unknown, not false.

SHORTS AND LONG VIDEOS ARE NEVER MIXED
--------------------------------------
A 20-second Short and a 2-hour compilation are different products; every
number here compares a video only with its own format.

Listing view counts are YouTube's rounded figures (718K). An exact figure
from a full video read replaces it when it is at least as recent.
"""

from __future__ import annotations

import datetime as dt
import statistics
import time

from .checks import check

WINDOW = 30
BREAKOUT_X = 3.0
BREAKOUT_PRIOR = 10
MIN_PRIOR = 5


def _latest_views(db) -> dict[str, tuple[int, float]]:
    """video_id -> (views, fetched_at), exact preferred on a tie."""
    out: dict[str, tuple[int, float, int]] = {}
    for r in db.execute("SELECT video_id, views, fetched_at, source FROM "
                        "raw_video_metrics WHERE views IS NOT NULL"):
        rank = (r["fetched_at"], 1 if r["source"] == "video" else 0)
        have = out.get(r["video_id"])
        if have is None or rank >= (have[1], have[2]):
            out[r["video_id"]] = (r["views"], rank[0], rank[1])
    return {k: (v[0], v[1]) for k, v in out.items()}


def _latest_listing(db) -> dict[tuple[str, int], list[str]]:
    """(channel_id, is_short) -> video ids, newest first, from each
    channel's most recent listing run."""
    latest_run: dict[str, str] = {}
    for r in db.execute("""
            SELECT v.channel_id, v.run_id, MAX(v.fetched_at) AS t
            FROM raw_videos v WHERE v.list_position IS NOT NULL
            GROUP BY v.channel_id, v.run_id ORDER BY t"""):
        latest_run[r["channel_id"]] = r["run_id"]
    lists: dict[tuple[str, int], list[str]] = {}
    for ch, run in latest_run.items():
        for r in db.execute("""
                SELECT video_id, is_short FROM raw_videos
                WHERE channel_id=? AND run_id=? AND list_position IS NOT NULL
                ORDER BY list_position""", (ch, run)):
            lists.setdefault((ch, r["is_short"]), []).append(r["video_id"])
    return lists


def _published(db) -> dict[str, str]:
    return {r["video_id"]: r["published_at"] for r in db.execute(
        "SELECT video_id, published_at FROM raw_videos "
        "WHERE published_at IS NOT NULL ORDER BY fetched_at")}


def _neighbours(i: int, n: int, size: int) -> range:
    lo = max(0, min(i - size // 2, n - size - 1))
    return range(lo, min(n, lo + size + 1))


def score(db, *, window: int = WINDOW, now: float | None = None) -> list:
    """Rebuild measured_performance from raw. Returns the step's checks."""
    now = now or time.time()
    views = _latest_views(db)
    published = _published(db)
    db.execute("DELETE FROM measured_performance")
    rows = 0
    breakouts = 0
    for (channel, short), ids in _latest_listing(db).items():
        seq = [(v, views.get(v, (None, None))[0]) for v in ids]
        ranked = sorted((x for x in seq if x[1] is not None),
                        key=lambda x: -x[1])
        rank = {v: i + 1 for i, (v, _) in enumerate(ranked)}
        n = len(seq)
        for i, (vid, v) in enumerate(seq):
            if v is None:
                continue
            around = [seq[j][1] for j in _neighbours(i, n, window)
                      if j != i and seq[j][1] is not None]
            med = statistics.median(around) if around else None
            outlier = round(v / med, 3) if med else None
            prior = [x[1] for x in seq[i + 1:i + 1 + BREAKOUT_PRIOR]
                     if x[1] is not None]
            breakout = None
            if len(prior) >= MIN_PRIOR:
                pm = statistics.median(prior)
                breakout = int(pm > 0 and v >= BREAKOUT_X * pm)
                breakouts += breakout
            vpd = None
            pub = published.get(vid)
            if pub:
                days = (dt.datetime.fromtimestamp(now, dt.timezone.utc).date()
                        - dt.date.fromisoformat(pub)).days
                vpd = round(v / max(1, days), 1)
            db.execute(
                "INSERT INTO measured_performance VALUES (?,?,?,?,?,?,?,?,?,?)",
                (vid, channel, "short" if short else "long", len(around), v,
                 outlier, breakout, vpd, rank.get(vid), now))
            rows += 1
    db.commit()
    return [check("videos_scored", rows > 0, f"{rows} video(s) scored"),
            check("breakouts_found", True, f"{breakouts} breakout(s)")]


def top(db, *, per_group: int = 5, min_window: int = 10) -> list[dict]:
    """The strongest outliers per channel and format, for people."""
    out = []
    groups = db.execute("SELECT DISTINCT channel_id, format FROM "
                        "measured_performance ORDER BY channel_id, format")
    for g in groups.fetchall():
        for r in db.execute("""
                SELECT p.*, c.handle,
                  (SELECT title FROM raw_videos v WHERE v.video_id=p.video_id
                   AND title IS NOT NULL ORDER BY fetched_at DESC LIMIT 1)
                   AS title
                FROM measured_performance p
                LEFT JOIN (SELECT channel_id, MAX(handle) AS handle
                           FROM raw_channels GROUP BY channel_id) c
                  ON c.channel_id = p.channel_id
                WHERE p.channel_id=? AND p.format=? AND p.outlier_x IS NOT NULL
                  AND p.window_videos >= ?
                ORDER BY p.outlier_x DESC LIMIT ?""",
                (g["channel_id"], g["format"], min_window, per_group)):
            out.append(dict(r))
    return out


__all__ = ["BREAKOUT_PRIOR", "BREAKOUT_X", "MIN_PRIOR", "WINDOW", "score",
           "top"]
