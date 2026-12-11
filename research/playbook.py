"""The playbook: what production agents read from the research.

One JSON file, written from the database. Every rule carries the numbers
that support it and the videos those numbers came from, so an agent (or a
person) can always ask "why?". Numbers are computed here from raw and
measured rows at export time; the rule TEXT is ours, and says how strong
its evidence is.

Production never imports this package. It reads the exported file:
server/agents/research_playbook.json (see server/agents/playbook.py).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import statistics
from pathlib import Path

PLAYBOOK_VERSION = 1
EXPORT_PATH = (Path(__file__).resolve().parents[1] / "server" / "agents"
               / "research_playbook.json")

HIT_X = 3.0                 # outlier at or above: a hit
SHORT_MAX_S = 60            # never longer, whatever the data says
SHORT_TARGET_BOUNDS = (15, 30)

DOES = re.compile(r"\b(working|making|how to|machine)\b", re.I)
COMPILATION = re.compile(r"compilation|collection|\ball\b", re.I)


def _caps(t: str) -> bool:
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) > 0.6 * len(
        letters)


def _latest(db, col: str) -> dict[str, object]:
    return {r[0]: r[1] for r in db.execute(
        f"SELECT video_id, {col} FROM raw_videos WHERE {col} IS NOT NULL "
        f"ORDER BY fetched_at")}


def _share(rows, titles, test) -> float:
    rows = [r for r in rows if r["video_id"] in titles]
    if not rows:
        return 0.0
    return round(sum(1 for r in rows if test(titles[r["video_id"]]))
                 / len(rows), 3)


def build(db, *, now: float | None = None) -> dict:
    titles = _latest(db, "title")
    durations = _latest(db, "duration_s")
    perf = [dict(r) for r in db.execute(
        "SELECT * FROM measured_performance WHERE outlier_x IS NOT NULL "
        "AND window_videos >= 10")]
    if not perf:
        raise ValueError("nothing scored yet - run `python -m research run`")

    def split(fmt):
        hits = [r for r in perf if r["format"] == fmt and r["outlier_x"] >= HIT_X]
        below = [r for r in perf if r["format"] == fmt and r["outlier_x"] < 1]
        return hits, below

    sh, sb = split("short")
    lh, lb = split("long")

    def med_len(rows):
        d = [durations[r["video_id"]] for r in rows if r["video_id"] in durations]
        return (round(statistics.median(d), 1), len(d)) if d else (None, 0)

    sh_len, sh_n = med_len(sh)
    sb_len, sb_n = med_len(sb)
    lh_len, lh_n = med_len(lh)
    lb_len, lb_n = med_len(lb)
    lo, hi = SHORT_TARGET_BOUNDS
    target = int(min(hi, max(lo, round(sh_len or hi))))

    def top(rows, n=5, test=None):
        rows = [r for r in rows if test is None
                or test(titles.get(r["video_id"], ""))]
        return [{"video_id": r["video_id"],
                 "title": titles.get(r["video_id"], ""),
                 "views": r["views"], "outlier_x": r["outlier_x"],
                 "seconds": durations.get(r["video_id"])}
                for r in sorted(rows, key=lambda r: -r["views"])[:n]]

    channels = [r[0] for r in db.execute(
        "SELECT DISTINCT handle FROM raw_channels ORDER BY handle")]
    read_on = db.execute("SELECT MAX(ended_at) FROM raw_fetch_runs"
                         ).fetchone()[0]

    rules = [
        {"id": "short_length", "roles": ["content_strategy", "story",
                                         "editing_director", "critic"],
         "rule": f"A Short should run about {target} seconds and never "
                 f"more than {SHORT_MAX_S}.",
         "evidence": {"hit_shorts_median_s": sh_len,
                      "hit_shorts_measured": sh_n,
                      "below_normal_shorts_median_s": sb_len,
                      "below_normal_measured": sb_n},
         "confidence": "high"},
        {"id": "short_payoff", "roles": ["content_strategy", "story",
                                         "editing_director"],
         "rule": "A Short opens on its payoff: the finished model doing "
                 "something - moving, opening, dispensing, driving, "
                 "transforming - or, with no moving part, the finished model "
                 "revealed. Show the payoff within the first 2 seconds, then "
                 "the fast build, then the payoff again at full speed.",
         "evidence": {"examples": top(sh, test=DOES.search)},
         "confidence": "high"},
        {"id": "short_title", "roles": ["title"],
         "rule": "A Short's title says plainly what the model DOES "
                 "('Working LEGO ...', 'Making a LEGO ... that ...'), in "
                 "sentence or title case. Never ALL CAPS. Set numbers do "
                 "not help Shorts.",
         "evidence": {
             "does_share_hits": _share(sh, titles, DOES.search),
             "does_share_below": _share(sb, titles, DOES.search),
             "caps_share_hits": _share(sh, titles, _caps),
             "caps_share_below": _share(sb, titles, _caps),
             "set_number_share_hits": _share(
                 sh, titles, lambda t: bool(re.search(r"\b\d{4,6}\b", t))),
             "set_number_share_below": _share(
                 sb, titles, lambda t: bool(re.search(r"\b\d{4,6}\b", t)))},
         "confidence": "high"},
        {"id": "long_form", "roles": ["content_strategy", "story", "title"],
         "rule": "A long video shows the complete build, sped up, with a "
                 "clear final reveal. Its title gives the scale or stakes: "
                 "the whole set or collection ('All ...'), the piece count, "
                 "or the time it took.",
         "evidence": {"hit_long_median_s": lh_len,
                      "below_long_median_s": lb_len,
                      "compilation_share_hits": _share(lh, titles,
                                                       COMPILATION.search),
                      "compilation_share_below": _share(lb, titles,
                                                        COMPILATION.search),
                      "examples": top(lh)},
         "confidence": "medium"},
        {"id": "no_voice", "roles": ["story"],
         "rule": "No narration is needed: the top build channels are "
                 "wordless, with a music bed and few on-screen words.",
         "evidence": {"note": "from channel descriptions; audio not yet "
                              "measured"},
         "confidence": "medium"},
    ]
    return {
        "version": PLAYBOOK_VERSION,
        "exported": dt.datetime.fromtimestamp(
            now or dt.datetime.now().timestamp(), dt.timezone.utc
        ).strftime("%Y-%m-%d"),
        "data_read": dt.datetime.fromtimestamp(
            read_on, dt.timezone.utc).strftime("%Y-%m-%d") if read_on else None,
        "channels": channels,
        "videos_scored": len(perf),
        "hit_definition": f"outlier >= {HIT_X}x the channel's normal, "
                          f"same format",
        "short": {"target_s": target, "max_s": SHORT_MAX_S},
        "rules": rules,
        "not_yet_measured": ["hooks on screen", "thumbnails", "music and "
                             "sound", "camera and cuts"],
    }


def export(db, path: Path = EXPORT_PATH) -> Path:
    path.write_text(json.dumps(build(db), indent=2, ensure_ascii=False)
                    + "\n", encoding="utf-8")
    return path


__all__ = ["EXPORT_PATH", "PLAYBOOK_VERSION", "build", "export"]
